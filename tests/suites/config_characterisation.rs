//! Offline run plans reduce to the same facts for each input case.
//!
//! Each case resolves a run plan without connecting to Brain or loading a
//! dataset. The plan is reduced to facts: target kind, ingest, selection,
//! scoring per slot, pools, `top_k`, trace and the methodology hash. The facts
//! and hashes in `tests/fixtures/plan/facts.json` are fixed. A change to the
//! command-line or configuration spelling edits only the section marked
//! "Spelling" below: the case inputs, the offline command and the plan reader.
//!
//! Cases whose scoring is active need the `live-llm` build. Without it, each
//! such case is refused with exit 2, and its facts and hash are not checked.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{json, Map, Value};
use uuid::Uuid;

// ---------------------------------------------------------------- Spelling --

/// Arguments that resolve a run plan offline.
pub const PLAN_COMMAND: &[&str] = &["plan", "run", "--json"];

/// Connection settings shared by cases that do not supply their own.
pub const CONNECTION: &[&str] = &[
    "--endpoint",
    "127.0.0.1:9",
    "--namespace",
    "eval-ns",
    "--service-space",
    "15a99947-619a-4e8d-b116-0a02e1283ab1",
    "--data-token-env",
    "BRAIN_EVAL_FIXTURE_DATA_TOKEN",
];

/// Refusal of an active scoring slot in a build without `live-llm`.
pub const SCORING_FEATURE_REFUSAL: &str =
    "error: scoring.judge requires the live-llm build feature";

const ROUND11_TOML: &str = r#"bench = "locomo"
trace = ["write", "stages", "full"]

[brain]
endpoint = "127.0.0.1:9"
namespace = "eval-ns"
service_space = "15a99947-619a-4e8d-b116-0a02e1283ab1"
data_token_env = "BRAIN_EVAL_FIXTURE_DATA_TOKEN"
gateway_url = "http://127.0.0.1:8080"
metrics_url = "http://127.0.0.1:9091/metrics"

[target]
kind = "fresh:dashboard"
namespace_key_env = "BRAIN_EVAL_NAMESPACE_KEY"

[data]
dir = "datasets"

[select]
conversation = "conv-42"
limit = "all"

[output]
runs_dir = "eval-runs"
dir = "reports"

[providers.proxy]
key_env = "BRAIN_EVAL_FIXTURE_PROXY_KEY"
"#;

const SCHEDULER_TOML: &str = r#"[scheduler]
spaces_writing = 2
settle = 3
brain_reads = 4
llm = 5
provider_rpm = 600
provider_tpm = 90000
latency_samples = 11

[ingest]
window = 6
terminal_timeout_secs = 45
bounds_token_env = "BRAIN_EVAL_FIXTURE_BOUNDS_TOKEN"
"#;

/// One way of asking for a run plan.
pub struct Case {
    /// Name of the case in the goldens.
    pub name: &'static str,
    /// Arguments after the offline command.
    pub args: &'static [&'static str],
    /// Environment variables besides the fixture credentials.
    pub env: &'static [(&'static str, &'static str)],
    /// Contents of `eval.toml`, passed with `--config`, when present.
    pub toml: Option<&'static str>,
    /// Whether the case brings its own connection settings.
    pub own_connection: bool,
    /// Whether a scoring slot is active, which needs the `live-llm` build.
    pub scored: bool,
}

const CASES: &[Case] = &[
    Case {
        name: "defaults",
        args: &[],
        env: &[],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "round11-proxy-dashboard",
        args: &[
            "--profile",
            "round11",
            "--provider",
            "proxy=http://127.0.0.1:4000/v1",
        ],
        env: &[("BRAIN_EVAL_NAMESPACE_KEY", FIXTURE_NAMESPACE_KEY)],
        toml: Some(ROUND11_TOML),
        own_connection: true,
        scored: true,
    },
    Case {
        name: "round11-top-k-5",
        args: &[
            "--profile",
            "round11",
            "--top-k",
            "5",
            "--provider",
            "proxy=http://127.0.0.1:4000/v1,key_env=BRAIN_EVAL_FIXTURE_PROXY_KEY",
        ],
        env: &[],
        toml: None,
        own_connection: false,
        scored: true,
    },
    Case {
        name: "retrieval-provider-slots",
        args: &[
            "--scoring",
            "retrieval",
            "--judge",
            "claude-sonnet-4-6",
            "--provider",
            "anthropic=http://127.0.0.1:4000/v1,key_env=BRAIN_EVAL_FIXTURE_ANTHROPIC_KEY",
            "--provider",
            "openai=http://127.0.0.1:4001/v1,key_env=BRAIN_EVAL_FIXTURE_PROXY_KEY",
        ],
        env: &[],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "scored-provider-slots",
        args: &[
            "--judge",
            "claude-sonnet-4-6",
            "--provider",
            "anthropic=http://127.0.0.1:4000/v1,key_env=BRAIN_EVAL_FIXTURE_ANTHROPIC_KEY",
            "--provider",
            "openai=http://127.0.0.1:4001/v1,key_env=BRAIN_EVAL_FIXTURE_PROXY_KEY",
        ],
        env: &[],
        toml: None,
        own_connection: false,
        scored: true,
    },
    Case {
        name: "selection-from-env",
        args: &["dmr", "--top-k", "7"],
        env: &[
            ("BRAIN_EVAL_SELECT_IDS", "q-1,q-2"),
            ("BRAIN_EVAL_SELECT_TYPES", "single_hop,multi_hop"),
            ("BRAIN_EVAL_SELECT_OFFSET", "2"),
            ("BRAIN_EVAL_SELECT_LIMIT", "9"),
            ("BRAIN_EVAL_READ_TOP_K", "3"),
            ("BRAIN_EVAL_DATA_DIR", "datasets"),
        ],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "fresh-recorded-repetitions",
        args: &[
            "--record",
            "spaces.json",
            "--repetitions",
            "3",
            "--repeat-scope",
            "read",
            "--tolerance",
            "0.5",
        ],
        env: &[],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "replay-manifest",
        args: &[
            "--target",
            "replay:spaces.json",
            "--repetitions",
            "2",
            "--scoring",
            "retrieval",
        ],
        env: &[],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "recorded-namespace",
        args: &["--target", "recorded:eval-ns", "--conversation", "conv-1"],
        env: &[],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "existing-space",
        args: &[
            "--target",
            "existing:eval-ns/agent-space",
            "--space-key-env",
            "BRAIN_EVAL_FIXTURE_SPACE_KEY",
            "--ingest",
            "none",
            "--conversation",
            "conv-1",
            "--limit",
            "all",
        ],
        env: &[("BRAIN_EVAL_FIXTURE_SPACE_KEY", FIXTURE_DATA_TOKEN)],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "list-only-ingest",
        args: &["--scoring", "list", "--record", "spaces.json"],
        env: &[],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "pools-trace-ingest",
        args: &[
            "--concurrency",
            "7",
            "--question-error-limit",
            "2",
            "--trace",
            "full",
            "--scoring",
            "retrieval",
            "--require-schema",
            "--metrics-url",
            "http://127.0.0.1:9091/metrics",
            "--runs-dir",
            "eval-runs",
            "--output-dir",
            "reports",
        ],
        env: &[],
        toml: Some(SCHEDULER_TOML),
        own_connection: false,
        scored: false,
    },
];

/// Reduce the offline plan to facts that do not depend on its spelling.
fn plan_facts(plan: &Value) -> Value {
    let settings: Map<String, Value> = plan["settings"]
        .as_array()
        .expect("plan settings")
        .iter()
        .map(|row| {
            let key = row["key"].as_str().expect("setting key").to_owned();
            (key, row.clone())
        })
        .collect();
    let value = |key: &str| settings[key]["value"].clone();
    // A credential variable renders as `env:NAME (set|unused)`.
    let variable = |key: &str| match value(key) {
        Value::String(text) => text
            .strip_prefix("env:")
            .and_then(|rest| rest.split(' ').next())
            .map_or(Value::String(text.clone()), |name| json!(name)),
        other => other,
    };
    let mut target = plan["target"].as_object().expect("plan target").clone();
    target.remove("ingest");
    let mode = match plan["scoring"].as_str() {
        Some("list") => "list_only",
        Some(mode) => mode,
        None => panic!("plan scoring"),
    };
    let fallback = if settings["scheduler.fallback"]["origin"] == "default" {
        json!("machine")
    } else {
        value("scheduler.fallback")
    };
    let limit = match value("select.limit") {
        Value::String(text) => text
            .parse::<u64>()
            .map_or(json!(text), |count| json!(count)),
        other => other,
    };
    json!({
        "connection": {
            "endpoint": value("brain.endpoint"),
            "namespace": value("brain.namespace"),
            "service_space": value("brain.service_space"),
            "data_token_env": variable("brain.data_token_env"),
            "metrics_url": value("brain.metrics_url"),
            "require_schema": value("brain.require_schema"),
        },
        "profile": value("profile"),
        "target": target,
        "ingest": {
            "wait": "ack",
            "window": value("ingest.window"),
            "terminal_timeout_secs": value("ingest.terminal_timeout_secs"),
            "bounds_url": value("ingest.bounds_url"),
            "bounds_token_env": variable("ingest.bounds_token_env"),
        },
        "selection": {
            "benchmark": value("bench"),
            "conversation": value("select.conversation"),
            "ids": value("select.ids"),
            "types": value("select.types"),
            "offset": value("select.offset"),
            "limit": limit,
        },
        "scoring": {
            "mode": mode,
            "judge": plan["scorers"]["judge"],
            "synth": plan["scorers"]["synth"],
        },
        "repetition": {
            "count": value("repeat.count"),
            "scope": value("repeat.scope"),
            "tolerance": value("repeat.tolerance"),
        },
        "pools": {
            "spaces_writing": value("scheduler.spaces_writing"),
            "settle": value("scheduler.settle"),
            "brain_reads": value("scheduler.brain_reads"),
            "llm": value("scheduler.llm"),
            "provider_rpm": value("scheduler.provider_rpm"),
            "provider_tpm": value("scheduler.provider_tpm"),
            "latency_samples": value("scheduler.latency_samples"),
            "fallback": fallback,
            "question_error_limit": value("run.question_error_limit"),
        },
        "top_k": value("read.top_k"),
        "trace": value("trace"),
        "files": {
            "datasets_dir": value("data.dir"),
            "output_dir": value("output.dir"),
            "runs_dir": value("output.runs_dir"),
        },
    })
}

/// The methodology hash in the offline plan.
fn plan_profile_hash(plan: &Value) -> Value {
    plan["profile_sha256"].clone()
}

// ------------------------------------------------------------- Harness --

const FIXTURE_DATA_TOKEN: &str = "fixture-data-token-not-a-secret";
const FIXTURE_PROXY_KEY: &str = "fixture-proxy-key-not-a-secret";
const FIXTURE_ANTHROPIC_KEY: &str = "fixture-anthropic-key-not-a-secret";
const FIXTURE_BOUNDS_TOKEN: &str = "fixture-bounds-token-not-a-secret";
const FIXTURE_NAMESPACE_KEY: &str = "fixture-namespace-key-not-a-secret";

/// Fixture credential variables every invocation receives. The values are fakes.
const FIXTURE_CREDENTIALS: &[(&str, &str)] = &[
    ("BRAIN_EVAL_FIXTURE_DATA_TOKEN", FIXTURE_DATA_TOKEN),
    ("BRAIN_EVAL_FIXTURE_PROXY_KEY", FIXTURE_PROXY_KEY),
    ("BRAIN_EVAL_FIXTURE_ANTHROPIC_KEY", FIXTURE_ANTHROPIC_KEY),
    ("BRAIN_EVAL_FIXTURE_BOUNDS_TOKEN", FIXTURE_BOUNDS_TOKEN),
];

/// A private working directory for one offline invocation.
pub struct PlanSandbox(PathBuf);

impl PlanSandbox {
    pub fn new() -> Self {
        let root = std::env::var_os("SCRATCH")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../.work/scratchpad/eval-redesign")
            });
        let path = root.join(format!("config-plan-{}", Uuid::now_v7()));
        fs::create_dir_all(&path).expect("create plan sandbox");
        Self(path)
    }

    /// Run the offline plan command for `case` with a cleared environment.
    pub fn run(&self, case: &Case) -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_brain-eval"));
        command
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .current_dir(&self.0)
            .args(PLAN_COMMAND);
        if let Some(toml) = case.toml {
            fs::write(self.0.join("eval.toml"), toml).expect("write plan configuration");
            command.args(["--config", "eval.toml"]);
        }
        if !case.own_connection {
            command.args(CONNECTION);
        }
        command.args(case.args);
        for (name, value) in FIXTURE_CREDENTIALS.iter().chain(case.env) {
            command.env(name, value);
        }
        let output = command.output().expect("launch brain-eval");
        assert_no_credential(&output);
        output
    }
}

impl Drop for PlanSandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn assert_no_credential(output: &Output) {
    for stream in [&output.stdout, &output.stderr] {
        let text = String::from_utf8_lossy(stream);
        for value in FIXTURE_CREDENTIALS
            .iter()
            .map(|(_, value)| *value)
            .chain([FIXTURE_NAMESPACE_KEY])
        {
            assert!(!text.contains(value), "plan output exposed a credential");
        }
    }
}

fn goldens() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/plan/facts.json");
    serde_json::from_slice(&fs::read(path).expect("read plan facts")).expect("parse plan facts")
}

/// Resolve every case. Scored cases in a build without `live-llm` are refused.
fn resolved_plans() -> Vec<(&'static Case, Option<Value>)> {
    CASES
        .iter()
        .map(|case| {
            let output = PlanSandbox::new().run(case);
            let stderr = String::from_utf8_lossy(&output.stderr);
            if case.scored && !cfg!(feature = "live-llm") {
                assert_eq!(output.status.code(), Some(2), "{}: {stderr}", case.name);
                assert!(
                    stderr.starts_with(SCORING_FEATURE_REFUSAL),
                    "{}: {stderr}",
                    case.name
                );
                return (case, None);
            }
            assert_eq!(output.status.code(), Some(0), "{}: {stderr}", case.name);
            assert!(output.stderr.is_empty(), "{}: {stderr}", case.name);
            let plan = serde_json::from_slice(&output.stdout).expect("parse offline plan");
            (case, Some(plan))
        })
        .collect()
}

fn checked(golden: &Value, section: &str, actual: Map<String, Value>) {
    let expected = golden[section]
        .as_object()
        .unwrap_or_else(|| panic!("goldens lack {section}"));
    let expected_live: Map<String, Value> = expected
        .iter()
        .filter(|(name, _)| actual.contains_key(name.as_str()))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    assert_eq!(
        expected_live,
        actual,
        "{section} changed; actual:\n{}",
        serde_json::to_string_pretty(&actual).expect("render actual facts"),
    );
    let mut names: Vec<_> = CASES.iter().map(|case| case.name).collect();
    names.sort_unstable();
    assert_eq!(
        expected.keys().map(String::as_str).collect::<Vec<_>>(),
        names,
        "{section} goldens name other cases",
    );
}

#[test]
fn offline_plans_reduce_to_the_recorded_facts() {
    let actual = resolved_plans()
        .into_iter()
        .filter_map(|(case, plan)| Some((case.name.to_owned(), plan_facts(&plan?))))
        .collect();
    checked(&goldens(), "cases", actual);
}

#[test]
fn methodology_hashes_stay_byte_identical() {
    let actual = resolved_plans()
        .into_iter()
        .filter_map(|(case, plan)| Some((case.name.to_owned(), plan_profile_hash(&plan?))))
        .collect();
    checked(&goldens(), "profile_sha256", actual);
}
