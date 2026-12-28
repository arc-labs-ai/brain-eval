//! The settings table is the one source of every spelling, precedence is
//! applied the same way for every layer, the plan names each value's origin,
//! and a secret value never reaches a plan or a recorded settings file.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::Path;

use clap::CommandFactory;

use super::{
    resolve_recorded, resolve_run, CliLayer, EnvLayer, Origin, ProfileLayer, Raw, Resolver,
    TomlLayer, SETTINGS,
};
use crate::cli::Cli;
use crate::domain::Provider;

/// A data-plane token long enough that redacting it cannot touch other text.
const DATA_TOKEN: &str = "fixture-data-plane-token-0f8e2d9c4b7a61537e2d";
/// A proxy key long enough that redacting it cannot touch other text.
const PROXY_KEY: &str = "fixture-proxy-provider-key-5c1a9b3e7d2f40686b";
const DATA_TOKEN_ENV: &str = "BRAIN_EVAL_FIXTURE_DATA_TOKEN";
const PROXY_KEY_ENV: &str = "BRAIN_EVAL_FIXTURE_PROXY_KEY";

const CONNECTION: &[(&str, &str)] = &[
    ("brain.endpoint", "127.0.0.1:9"),
    ("brain.namespace", "eval-ns"),
    (
        "brain.service_space",
        "15a99947-619a-4e8d-b116-0a02e1283ab1",
    ),
    ("brain.data_token_env", DATA_TOKEN_ENV),
];

/// Settings given on the command line only through `--provider`.
fn provider_settings() -> BTreeSet<&'static str> {
    [Provider::Proxy, Provider::OpenAi, Provider::Anthropic]
        .into_iter()
        .flat_map(|provider| [provider.base_setting(), provider.key_setting()])
        .collect()
}

fn env(pairs: &[(&str, &str)]) -> EnvLayer {
    let pairs: Vec<(String, OsString)> = pairs
        .iter()
        .map(|(name, value)| ((*name).to_owned(), OsString::from(*value)))
        .collect();
    EnvLayer::new(move |name| {
        pairs
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
    })
    .expect("UTF-8 fixture environment")
}

fn cli(pairs: &[(&'static str, &str)]) -> CliLayer {
    CliLayer::new(pairs.iter().map(|(key, value)| (*key, (*value).to_owned())))
        .expect("declared settings")
}

fn origin_of(resolver: &Resolver<'_>, key: &str) -> Option<(Raw, Origin)> {
    resolver
        .lookup(key)
        .expect("a valid value")
        .map(|resolved| (resolved.value().clone(), resolved.origin().clone()))
}

#[test]
fn every_setting_has_one_key_one_flag_one_toml_path_and_one_variable() {
    let keys: BTreeSet<_> = SETTINGS.iter().map(|setting| setting.key()).collect();
    assert_eq!(keys.len(), SETTINGS.len(), "a key is declared twice");

    let flags: Vec<_> = SETTINGS
        .iter()
        .filter_map(|setting| setting.cli())
        .collect();
    let unique_flags: BTreeSet<_> = flags.iter().collect();
    assert_eq!(unique_flags.len(), flags.len(), "a flag is declared twice");

    let paths: Vec<_> = SETTINGS
        .iter()
        .filter_map(|setting| setting.toml())
        .collect();
    let unique_paths: BTreeSet<_> = paths.iter().collect();
    assert_eq!(
        unique_paths.len(),
        paths.len(),
        "a TOML path is declared twice"
    );

    let variables: BTreeSet<_> = SETTINGS.iter().map(|setting| setting.env()).collect();
    assert_eq!(
        variables.len(),
        SETTINGS.len(),
        "two settings share a variable"
    );
    for setting in SETTINGS {
        let expected = format!(
            "BRAIN_EVAL_{}",
            setting.key().to_ascii_uppercase().replace('.', "_")
        );
        assert_eq!(setting.env(), expected, "{}", setting.key());
    }
}

#[test]
fn the_run_command_line_is_exactly_the_flagged_settings_and_the_provider_spec() {
    let command = Cli::command();
    let run = command.find_subcommand("run").expect("run verb");
    let mut clap_flags: BTreeSet<(String, String)> = run
        .get_arguments()
        .filter_map(|arg| Some((arg.get_id().to_string(), arg.get_long()?.to_owned())))
        .collect();
    clap_flags.remove(&("help".to_owned(), "help".to_owned()));
    assert!(
        clap_flags.remove(&("provider".to_owned(), "provider".to_owned())),
        "run has no --provider"
    );
    let table_flags: BTreeSet<(String, String)> = SETTINGS
        .iter()
        .filter_map(|setting| Some((setting.key().to_owned(), setting.cli()?.to_owned())))
        .collect();
    assert_eq!(clap_flags, table_flags);
    assert!(
        run.get_positionals().any(|arg| arg.get_id() == "bench"),
        "BENCH is the positional argument"
    );

    let without_flag: BTreeSet<_> = SETTINGS
        .iter()
        .filter(|setting| setting.cli().is_none())
        .map(|setting| setting.key())
        .filter(|key| *key != "bench" && !key.starts_with("scheduler."))
        .collect();
    let mut expected = provider_settings();
    expected.insert("read.checked");
    assert_eq!(without_flag, expected);
}

#[test]
fn every_toml_path_and_every_variable_reaches_its_setting() {
    let none = CliLayer::default();
    let empty = env(&[]);
    for setting in SETTINGS {
        if let Some(path) = setting.toml() {
            let layer = toml_with(path, setting.kind());
            let resolver = Resolver::new(&none, &empty, Some(&layer), None);
            let (_, origin) = origin_of(&resolver, setting.key())
                .unwrap_or_else(|| panic!("{path} does not reach {}", setting.key()));
            assert_eq!(origin, Origin::Toml("eval.toml".to_owned()), "{path}");
        }
        let variable = setting.env();
        let value = match setting.kind() {
            super::Kind::Bool => "true",
            super::Kind::Integer => "1",
            super::Kind::Float => "1.5",
            super::Kind::Text | super::Kind::List => "x",
        };
        let layer = env(&[(variable.as_str(), value)]);
        let resolver = Resolver::new(&none, &layer, None, None);
        let (_, origin) = origin_of(&resolver, setting.key())
            .unwrap_or_else(|| panic!("{variable} does not reach {}", setting.key()));
        assert_eq!(origin, Origin::Env(variable.clone()));
    }
}

/// A TOML layer holding only the setting at `path`, with a value of `kind`.
fn toml_with(path: &str, kind: super::Kind) -> TomlLayer {
    let value = match kind {
        super::Kind::List => "[\"x\"]",
        super::Kind::Bool => "true",
        super::Kind::Integer => "1",
        super::Kind::Float => "1.5",
        super::Kind::Text => "\"x\"",
    };
    let text = match path.rsplit_once('.') {
        Some((section, leaf)) => format!("[{section}]\n{leaf} = {value}\n"),
        None => format!("{path} = {value}\n"),
    };
    TomlLayer::parse("eval.toml", &text).unwrap_or_else(|error| panic!("{text}: {error}"))
}

#[test]
fn an_unknown_toml_path_is_refused_naming_it() {
    let error = TomlLayer::parse("eval.toml", "[select]\nlimt = 3\n").unwrap_err();
    assert_eq!(error.setting(), "config");
    assert!(error.to_string().contains("select.limt"), "{error}");
}

/// A profile measures with the prompts it names, so the built-in profile
/// loads only while its pins match the judge and synthesis prompts this
/// build renders.
#[test]
fn the_round11_profile_pins_the_prompts_this_build_renders() {
    use crate::bench::synthesize::prompt::{synthesis_prompt_sha256, SYNTHESIS_PROMPT_VERSION};
    let source = include_str!("round11.toml");
    assert!(
        source.contains(&format!(
            "synthesis_prompt_version = \"{SYNTHESIS_PROMPT_VERSION}\""
        )),
        "round11 pins another synthesis prompt version"
    );
    assert!(
        source.contains(&format!(
            "synthesis_prompt_sha256 = \"{}\"",
            synthesis_prompt_sha256()
        )),
        "round11 pins another synthesis prompt digest"
    );
    ProfileLayer::named("round11").expect("round11 pins the prompts this build renders");
}

#[test]
fn each_layer_outranks_the_ones_below_it() {
    let profile = ProfileLayer::named("round11").expect("built-in profile");
    let toml = TomlLayer::parse("eval.toml", "[read]\ntop_k = 30\n").expect("toml");
    let variables = env(&[("BRAIN_EVAL_READ_TOP_K", "20")]);
    let command_line = cli(&[("read.top_k", "40")]);
    let none = CliLayer::default();
    let empty = env(&[]);

    let ladder: [(Resolver<'_>, &str, Origin); 5] = [
        (
            Resolver::new(&command_line, &variables, Some(&toml), Some(&profile)),
            "40",
            Origin::Cli,
        ),
        (
            Resolver::new(&none, &variables, Some(&toml), Some(&profile)),
            "20",
            Origin::Env("BRAIN_EVAL_READ_TOP_K".to_owned()),
        ),
        (
            Resolver::new(&none, &empty, Some(&toml), Some(&profile)),
            "30",
            Origin::Toml("eval.toml".to_owned()),
        ),
        (
            Resolver::new(&none, &empty, None, Some(&profile)),
            "",
            Origin::Profile("round11".to_owned()),
        ),
        (
            Resolver::new(&none, &empty, None, None),
            "10",
            Origin::Default,
        ),
    ];
    for (resolver, value, origin) in ladder {
        let (raw, got) = origin_of(&resolver, "read.top_k").expect("top_k always resolves");
        assert_eq!(got, origin);
        if !value.is_empty() {
            assert_eq!(raw, Raw::Text(value.to_owned()), "{origin}");
        }
    }
}

#[test]
fn a_profile_supplies_only_the_settings_it_pins() {
    let profile = ProfileLayer::named("round11").expect("built-in profile");
    let none = CliLayer::default();
    let empty = env(&[]);
    let resolver = Resolver::new(&none, &empty, None, Some(&profile));
    for setting in SETTINGS {
        let origin = origin_of(&resolver, setting.key()).map(|(_, origin)| origin);
        let from_profile = origin == Some(Origin::Profile("round11".to_owned()));
        assert!(
            !from_profile || setting.profile(),
            "{} is not profile-pinned",
            setting.key()
        );
    }
    assert!(ProfileLayer::named("round12").is_err());
}

#[test]
fn a_value_of_the_wrong_kind_is_refused_in_every_layer_naming_the_setting() {
    let command_line = cli(&[("read.top_k", "many")]);
    let empty = env(&[]);
    let error = Resolver::new(&command_line, &empty, None, None)
        .lookup("read.top_k")
        .unwrap_err();
    assert_eq!(error.setting(), "read.top_k");

    let variables = env(&[("BRAIN_EVAL_BRAIN_REQUIRE_SCHEMA", "yes")]);
    let none = CliLayer::default();
    let error = Resolver::new(&none, &variables, None, None)
        .lookup("brain.require_schema")
        .unwrap_err();
    assert_eq!(error.setting(), "brain.require_schema");

    let error = TomlLayer::parse("eval.toml", "[read]\ntop_k = \"many\"\n").unwrap_err();
    assert_eq!(error.setting(), "read.top_k");
}

#[test]
fn origins_render_as_the_plan_names_them() {
    assert_eq!(Origin::Cli.to_string(), "cli");
    assert_eq!(
        Origin::Env("BRAIN_EVAL_READ_TOP_K".to_owned()).to_string(),
        "env:BRAIN_EVAL_READ_TOP_K"
    );
    assert_eq!(
        Origin::Toml("eval.toml".to_owned()).to_string(),
        "toml:eval.toml"
    );
    assert_eq!(
        Origin::Profile("round11".to_owned()).to_string(),
        "profile:round11"
    );
    assert_eq!(Origin::Default.to_string(), "default");
}

fn connection_cli(extra: &[(&'static str, &str)]) -> CliLayer {
    let pairs: Vec<(&'static str, &str)> = CONNECTION.iter().chain(extra).copied().collect();
    cli(&pairs)
}

#[test]
fn local_recall_config_records_checked_opt_in_without_changing_default_fingerprints() {
    let command_line = connection_cli(&[]);
    let secrets = env(&[(DATA_TOKEN_ENV, DATA_TOKEN)]);
    let enabled = env(&[
        (DATA_TOKEN_ENV, DATA_TOKEN),
        ("BRAIN_EVAL_READ_CHECKED", "true"),
    ]);
    let disabled = env(&[
        (DATA_TOKEN_ENV, DATA_TOKEN),
        ("BRAIN_EVAL_READ_CHECKED", "false"),
    ]);
    let default = resolve_run(&command_line, &secrets, None).expect("valid baseline");
    let explicitly_disabled = resolve_run(&command_line, &disabled, None).expect("valid opt-out");
    let checked = resolve_run(&command_line, &enabled, None).expect("valid opt-in");

    assert!(!default.checked_recall());
    assert!(!explicitly_disabled.checked_recall());
    assert!(checked.checked_recall());
    assert_eq!(
        default.profile_sha256(),
        explicitly_disabled.profile_sha256()
    );
    assert_ne!(default.profile_sha256(), checked.profile_sha256());
    assert!(serde_json::to_value(default.methodology())
        .unwrap()
        .get("checked_recall")
        .is_none());
    assert_eq!(
        serde_json::to_value(checked.methodology()).unwrap()["checked_recall"],
        true
    );

    let view = checked.view();
    assert!(view
        .text()
        .contains("read.checked = true  # env:BRAIN_EVAL_READ_CHECKED"));
    let resolved = view
        .resolved_toml(Path::new("/work"))
        .expect("recorded settings");
    let recorded = TomlLayer::parse("resolved.toml", &resolved).expect("valid recorded settings");
    let resumed = resolve_recorded(&recorded, &secrets).expect("valid resumed opt-in");
    assert!(resumed.checked_recall());
    assert_eq!(resumed.profile_sha256(), checked.profile_sha256());
    assert_eq!(
        origin_of(
            &Resolver::new(&command_line, &disabled, Some(&recorded), None),
            "read.checked"
        ),
        Some((
            Raw::Text("false".to_owned()),
            Origin::Env("BRAIN_EVAL_READ_CHECKED".to_owned())
        ))
    );
}

#[test]
fn local_recall_config_refuses_invalid_checked_values() {
    let invalid = env(&[
        (DATA_TOKEN_ENV, DATA_TOKEN),
        ("BRAIN_EVAL_READ_CHECKED", "yes"),
    ]);
    let error = resolve_run(&connection_cli(&[]), &invalid, None)
        .err()
        .expect("invalid environment boolean");
    assert_eq!(error.setting(), "read.checked");
    let error = TomlLayer::parse("eval.toml", "[read]\nchecked = \"yes\"\n")
        .expect_err("invalid TOML boolean");
    assert_eq!(error.setting(), "read.checked");
}

#[test]
fn local_recall_config_refuses_the_removed_toml_setting() {
    for value in ["true", "false"] {
        let error = TomlLayer::parse(
            "resolved.toml",
            &format!("[read]\nconversational = {value}\n"),
        )
        .expect_err("recorded config rejects unsupported settings");
        assert_eq!(error.setting(), "config");
        assert!(error.to_string().contains("read.conversational"), "{error}");
    }
}

#[test]
fn local_recall_config_ignores_the_former_environment_input() {
    let cli = connection_cli(&[]);
    let checked = env(&[
        (DATA_TOKEN_ENV, DATA_TOKEN),
        ("BRAIN_EVAL_READ_CHECKED", "true"),
    ]);
    let with_removed_variable = env(&[
        (DATA_TOKEN_ENV, DATA_TOKEN),
        ("BRAIN_EVAL_READ_CHECKED", "true"),
        ("BRAIN_EVAL_READ_CONVERSATIONAL", "true"),
    ]);
    let expected = resolve_run(&cli, &checked, None).expect("checked config");
    let actual = resolve_run(&cli, &with_removed_variable, None).expect("checked config");
    assert!(actual.checked_recall());
    assert_eq!(actual.methodology(), expected.methodology());
    assert_eq!(actual.profile_sha256(), expected.profile_sha256());
}

#[test]
fn benchmark_passage_limit() {
    let secrets = env(&[(DATA_TOKEN_ENV, DATA_TOKEN)]);
    for (value, expected) in [
        ("1", Some(1)),
        ("10", Some(10)),
        ("11", None),
        ("50", None),
        ("0", None),
    ] {
        let command_line = connection_cli(&[("read.top_k", value)]);
        let variables = env(&[
            (DATA_TOKEN_ENV, DATA_TOKEN),
            ("BRAIN_EVAL_READ_TOP_K", value),
        ]);
        let recorded = TomlLayer::parse(
            "resolved.toml",
            &format!(
                "[brain]\nendpoint = \"127.0.0.1:9\"\nnamespace = \"eval-ns\"\n\
                 service_space = \"15a99947-619a-4e8d-b116-0a02e1283ab1\"\n\
                 data_token_env = \"{DATA_TOKEN_ENV}\"\n[read]\ntop_k = {value}\n"
            ),
        )
        .expect("valid TOML");
        for (layer, result) in [
            ("CLI", resolve_run(&command_line, &secrets, None)),
            (
                "environment",
                resolve_run(&connection_cli(&[]), &variables, None),
            ),
            ("TOML", resolve_recorded(&recorded, &secrets)),
        ] {
            if let Some(expected) = expected {
                assert_eq!(result.expect(layer).top_k().get(), expected, "{layer}");
            } else {
                let error = result.err().expect(layer);
                assert_eq!(error.setting(), "read.top_k", "{layer}: {value}");
            }
        }
    }
}

#[test]
fn the_plan_shows_each_value_with_the_layer_that_supplied_it() {
    let command_line = connection_cli(&[("read.top_k", "5")]);
    let variables = env(&[
        (DATA_TOKEN_ENV, DATA_TOKEN),
        ("BRAIN_EVAL_SELECT_LIMIT", "7"),
    ]);
    let config = resolve_run(&command_line, &variables, None).expect("a valid run");
    let text = config.view().text();
    assert!(text.contains("read.top_k = 5  # cli\n"), "{text}");
    assert!(
        text.contains("select.limit = \"7\"  # env:BRAIN_EVAL_SELECT_LIMIT\n"),
        "{text}"
    );
    assert!(text.contains("bench = \"smoke\"  # default\n"), "{text}");
    assert!(
        text.contains(&format!(
            "brain.data_token_env = env:{DATA_TOKEN_ENV} (set)  # cli\n"
        )),
        "{text}"
    );
    assert!(text.ends_with(&format!("profile_sha256 = {}\n", config.profile_sha256())));

    let json = config.view().json();
    let settings = json["settings"].as_array().expect("settings");
    assert_eq!(settings.len(), SETTINGS.len(), "every setting is listed");
    let top_k = settings
        .iter()
        .find(|entry| entry["key"] == "read.top_k")
        .expect("top_k listed");
    assert_eq!(top_k["value"], 5);
    assert_eq!(top_k["origin"], "cli");
}

#[test]
fn secret_values_never_reach_the_plan_or_the_recorded_settings() {
    let command_line = connection_cli(&[
        ("providers.proxy.base_url", "http://127.0.0.1:4000/v1"),
        ("providers.proxy.key_env", PROXY_KEY_ENV),
        ("scoring.mode", "retrieval"),
    ]);
    let variables = env(&[(DATA_TOKEN_ENV, DATA_TOKEN), (PROXY_KEY_ENV, PROXY_KEY)]);
    let config = resolve_run(&command_line, &variables, None).expect("a valid run");
    let view = config.view();
    let text = view.text();
    let json = view.json().to_string();
    let recorded = view
        .resolved_toml(Path::new("/work"))
        .expect("serialisable settings");
    for output in [&text, &json, &recorded] {
        assert!(!output.contains(DATA_TOKEN), "data token printed: {output}");
        assert!(!output.contains(PROXY_KEY), "proxy key printed: {output}");
    }
    assert!(
        text.contains(&format!("env:{DATA_TOKEN_ENV} (set)")),
        "{text}"
    );
    assert!(
        text.contains(&format!("env:{PROXY_KEY_ENV} (unused)")),
        "a retrieval-only run binds no provider key: {text}"
    );
    assert!(recorded.contains(&format!("data_token_env = \"{DATA_TOKEN_ENV}\"")));
}

#[test]
fn an_unset_secret_variable_is_refused_naming_its_setting() {
    let error = resolve_run(&connection_cli(&[]), &env(&[]), None)
        .err()
        .expect("unset data token");
    assert_eq!(error.setting(), "brain.data_token_env");
    assert!(!error.to_string().contains(DATA_TOKEN));
}

#[test]
fn recorded_settings_resolve_the_same_run_without_any_other_layer() {
    let command_line = connection_cli(&[
        ("read.top_k", "5"),
        ("select.limit", "all"),
        ("output.dir", "reports"),
    ]);
    let variables = env(&[(DATA_TOKEN_ENV, DATA_TOKEN)]);
    let config = resolve_run(&command_line, &variables, None).expect("a valid run");
    let recorded = config
        .view()
        .resolved_toml(Path::new("/work"))
        .expect("serialisable settings");
    assert!(recorded.contains("dir = \"/work/reports\""), "{recorded}");
    assert!(
        !recorded.contains("bench"),
        "defaults are derived again: {recorded}"
    );

    let file = TomlLayer::parse("resolved.toml", &recorded).expect("recorded TOML");
    let secrets_only = env(&[(DATA_TOKEN_ENV, DATA_TOKEN)]);
    let resumed = resolve_recorded(&file, &secrets_only).expect("the recorded run");
    assert_eq!(resumed.profile_sha256(), config.profile_sha256());
    assert_eq!(resumed.top_k(), config.top_k());
    assert_eq!(
        resumed.view().text().replace("toml:resolved.toml", "cli"),
        config
            .view()
            .text()
            .replace("dir = \"reports\"", "dir = \"/work/reports\""),
    );
}

/// The profile pins the content of every compiled-in dataset, so a profiled
/// run of one scores exactly the questions and gold answers this build
/// compiles in; editing a compiled-in dataset needs a new pin.
#[test]
fn the_profile_pins_every_compiled_in_dataset_as_compiled() {
    let profile = ProfileLayer::named("round11").expect("built-in profile");
    for (name, _) in crate::cli::BENCHMARKS {
        let (benchmark, _) = crate::config::resolve_benchmark(name).expect("listed benchmark");
        if benchmark.requires_datasets_dir() {
            continue;
        }
        let bundle = crate::engine::compiled_bundle(benchmark.as_ref(), std::path::Path::new("."))
            .expect("compiled-in dataset loads");
        assert_eq!(
            profile.dataset_pin(benchmark.id()),
            Some(bundle.sha256.as_str()),
            "{} is compiled as {}",
            benchmark.id(),
            bundle.sha256
        );
    }
}

/// Every file-backed benchmark this build ships is pinned too, so the same
/// models and `top_k` apply to every benchmark a profiled run can select.
#[test]
fn the_profile_pins_every_file_backed_dataset_it_has_measured() {
    let profile = ProfileLayer::named("round11").expect("built-in profile");
    for id in ["locomo", "longmemeval-s", "beam"] {
        let pin = profile
            .dataset_pin(id)
            .unwrap_or_else(|| panic!("{id} is unpinned"));
        assert_eq!(pin.len(), 64, "{id}");
        assert!(pin.bytes().all(|byte| byte.is_ascii_hexdigit()), "{id}");
    }
}
