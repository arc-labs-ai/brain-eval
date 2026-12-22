//! Contradictory run settings are refused offline with exit 2, naming the setting.
//!
//! `tests/fixtures/plan/refusals.json` names, for each refusal, the exit code
//! and the refused setting in domain terms (`target.record`, `scoring.list_only`).
//! A change to the command-line or configuration spelling edits only the
//! section marked "Spelling" below: the refusal inputs and the settings each
//! domain setting is spelled as in the diagnostics.

use std::fs;
use std::path::Path;

use serde_json::Value;

use super::config_characterisation::{Case, PlanSandbox};

// ---------------------------------------------------------------- Spelling --

/// The settings a diagnostic may name for each refused domain setting. A
/// read target and a replay manifest are both spelled `target`; a read
/// target combined with a manifest record is refused on either setting.
const SETTING_SPELLING: &[(&str, &[&str])] = &[
    ("target.record", &["target.record"]),
    ("target.keep_space", &["target.keep_space"]),
    ("target.replay", &["target"]),
    ("target.read", &["target", "target.record"]),
    ("scoring.list_only", &["scoring.mode"]),
    ("scoring.judge_model", &["scoring.judge"]),
    ("providers.openai.key_env", &["providers.openai.key_env"]),
    ("trace.stages", &["trace"]),
];

const fn refusal(name: &'static str, args: &'static [&'static str]) -> Case {
    Case {
        name,
        args,
        env: &[],
        toml: None,
        own_connection: false,
        scored: false,
    }
}

const REFUSALS: &[Case] = &[
    refusal(
        "record-with-replay",
        &["--target", "replay:b.json", "--record", "a.json"],
    ),
    refusal(
        "read-with-record",
        &["--target", "recorded:eval-ns", "--record", "a.json"],
    ),
    refusal(
        "read-with-replay",
        &["--target", "recorded:eval-ns", "--target", "replay:b.json"],
    ),
    refusal(
        "read-repeated",
        &["--target", "recorded:eval-ns", "--repetitions", "2"],
    ),
    refusal(
        "record-full-scope-repeated",
        &[
            "--record",
            "a.json",
            "--repetitions",
            "2",
            "--repeat-scope",
            "full",
        ],
    ),
    refusal(
        "replay-full-scope-repeated",
        &[
            "--target",
            "replay:b.json",
            "--repetitions",
            "2",
            "--repeat-scope",
            "full",
        ],
    ),
    refusal("list-only-without-record", &["--scoring", "list"]),
    refusal(
        "list-only-with-replay",
        &["--scoring", "list", "--target", "replay:b.json"],
    ),
    refusal(
        "list-only-with-read",
        &["--scoring", "list", "--target", "recorded:eval-ns"],
    ),
    refusal(
        "list-only-repeated",
        &[
            "--scoring",
            "list",
            "--record",
            "a.json",
            "--repetitions",
            "2",
        ],
    ),
    refusal("scored-fresh-without-stages", &["--trace", "write"]),
    refusal(
        "read-space-without-conversation",
        &[
            "--target",
            "existing:eval-ns/s",
            "--space-key-env",
            "BRAIN_EVAL_FIXTURE_DATA_TOKEN",
        ],
    ),
    refusal("read-other-namespace", &["--target", "recorded:other"]),
    refusal(
        "keep-space-with-replay",
        &["--target", "replay:b.json", "--keep-space"],
    ),
    refusal(
        "scoring-without-key",
        &["--provider", "openai=http://127.0.0.1:4000/v1"],
    ),
];

/// The first diagnostic line names the refused setting first.
fn names_setting(stderr: &str, setting: &str) -> bool {
    SETTING_SPELLING
        .iter()
        .find(|(domain, _)| *domain == setting)
        .unwrap_or_else(|| panic!("no spelling for {setting}"))
        .1
        .iter()
        .any(|field| stderr.starts_with(&format!("error: {field} ")))
}

// ------------------------------------------------------------- Harness --

#[test]
fn contradictory_settings_are_refused_naming_the_setting() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/plan/refusals.json");
    let golden: Value =
        serde_json::from_slice(&fs::read(path).expect("read refusals")).expect("parse refusals");
    let golden = golden.as_object().expect("refusals by name");
    let mut names: Vec<_> = REFUSALS.iter().map(|case| case.name).collect();
    names.sort_unstable();
    assert_eq!(
        golden.keys().map(String::as_str).collect::<Vec<_>>(),
        names,
        "refusal goldens name other cases",
    );

    let build = if cfg!(feature = "live-llm") {
        "live-llm"
    } else {
        "default"
    };
    for case in REFUSALS {
        let expected = &golden[case.name];
        let setting = match &expected["setting"] {
            Value::String(setting) => setting.as_str(),
            per_build => per_build[build].as_str().expect("setting for this build"),
        };
        let output = PlanSandbox::new().run(case);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code().map(i64::from),
            expected["exit"].as_i64(),
            "{}: {stderr}",
            case.name,
        );
        assert!(output.stdout.is_empty(), "{} printed a plan", case.name);
        assert!(
            names_setting(&stderr, setting),
            "{} should refuse {setting}: {stderr}",
            case.name,
        );
    }
}
