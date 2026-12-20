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
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::{json, Map, Value};
use uuid::Uuid;

// ---------------------------------------------------------------- Spelling --

/// Arguments that resolve a run plan offline.
pub const PLAN_COMMAND: &[&str] = &["run", "--dry-run"];

/// Connection settings shared by cases that do not supply their own.
pub const CONNECTION: &[&str] = &[
    "--endpoint",
    "127.0.0.1:9",
    "--namespace",
    "eval-ns",
    "--service-space-id",
    "15a99947-619a-4e8d-b116-0a02e1283ab1",
    "--data-token-env",
    "BRAIN_EVAL_FIXTURE_DATA_TOKEN",
];

/// Refusal of an active scoring slot in a build without `live-llm`.
pub const SCORING_FEATURE_REFUSAL: &str = "error: judge_model requires the live-llm build feature";

const ROUND11_TOML: &str = r#"endpoint = "127.0.0.1:9"
namespace = "eval-ns"
service_space_id = "15a99947-619a-4e8d-b116-0a02e1283ab1"
data_token_env = "BRAIN_EVAL_FIXTURE_DATA_TOKEN"
provisioning = "dashboard"
gateway_url = "http://127.0.0.1:8080"
metrics_url = "http://127.0.0.1:9091/metrics"
dataset = "locomo"
datasets_dir = "datasets"
only_conversation = "conv-42"
all_questions = true
runs_dir = "eval-runs"
output_dir = "reports"
proxy_key_env = "BRAIN_EVAL_FIXTURE_PROXY_KEY"
write_trace = true
stage_subscribe = true
full_trace = true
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
            "--proxy-base-url",
            "http://127.0.0.1:4000/v1",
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
            "--proxy-base-url",
            "http://127.0.0.1:4000/v1",
            "--proxy-key-env",
            "BRAIN_EVAL_FIXTURE_PROXY_KEY",
        ],
        env: &[],
        toml: None,
        own_connection: false,
        scored: true,
    },
    Case {
        name: "retrieval-provider-slots",
        args: &[
            "--retrieval-only",
            "--judge-model",
            "claude-sonnet-4-6",
            "--proxy-base-url",
            "http://127.0.0.1:4000/v1",
            "--proxy-key-env",
            "BRAIN_EVAL_FIXTURE_PROXY_KEY",
            "--openai-base-url",
            "http://127.0.0.1:4001/v1",
            "--anthropic-key-env",
            "BRAIN_EVAL_FIXTURE_ANTHROPIC_KEY",
        ],
        env: &[],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "scored-provider-slots",
        args: &[
            "--judge-model",
            "claude-sonnet-4-6",
            "--proxy-base-url",
            "http://127.0.0.1:4000/v1",
            "--proxy-key-env",
            "BRAIN_EVAL_FIXTURE_PROXY_KEY",
            "--openai-base-url",
            "http://127.0.0.1:4001/v1",
            "--anthropic-key-env",
            "BRAIN_EVAL_FIXTURE_ANTHROPIC_KEY",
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
            ("BRAIN_EVAL_QUESTION_IDS", "q-1,q-2"),
            ("BRAIN_EVAL_QUESTION_TYPE", "single_hop,multi_hop"),
            ("BRAIN_EVAL_OFFSET", "2"),
            ("BRAIN_EVAL_MAX_QUESTIONS", "9"),
            ("BRAIN_EVAL_TOP_K", "3"),
            ("BRAIN_EVAL_DATASETS_DIR", "datasets"),
        ],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "fresh-recorded-repetitions",
        args: &[
            "--persist-spaces",
            "spaces.json",
            "--repetitions",
            "3",
            "--repeat-scope",
            "read",
            "--stability-tolerance",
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
            "--read-only-spaces",
            "spaces.json",
            "--repetitions",
            "2",
            "--retrieval-only",
        ],
        env: &[],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "recorded-namespace",
        args: &[
            "--read",
            "namespace=eval-ns",
            "--only-conversation",
            "conv-1",
        ],
        env: &[],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "existing-space",
        args: &[
            "--read",
            "namespace=eval-ns;space=agent-space",
            "--only-conversation",
            "conv-1",
            "--all-questions",
        ],
        env: &[],
        toml: None,
        own_connection: false,
        scored: false,
    },
    Case {
        name: "list-only-ingest",
        args: &["--verify-memory-list", "--persist-spaces", "spaces.json"],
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
            "--write-trace=false",
            "--stage-subscribe=false",
            "--full-trace",
            "--retrieval-only",
            "--require-namespace-schema",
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

/// Reduce today's offline plan to facts that do not depend on its spelling.
fn plan_facts(plan: &Value) -> Value {
    let text = |key: &str| plan[key].as_str().map(str::to_owned);
    let flag = |key: &str| plan[key].as_bool().expect("boolean plan field");
    let target = if let Some(manifest) = text("read_only_spaces") {
        json!({ "kind": "replay", "manifest": manifest })
    } else if let Some(read) = text("read") {
        let part = |name: &str| {
            read.split(';')
                .find_map(|pair| pair.strip_prefix(name)?.strip_prefix('='))
                .map(str::to_owned)
        };
        let namespace = part("namespace").or_else(|| text("namespace"));
        match part("space") {
            Some(space) => json!({ "kind": "existing", "namespace": namespace, "space": space }),
            None => json!({ "kind": "recorded", "namespace": namespace }),
        }
    } else {
        json!({
            "kind": "fresh",
            "provisioning": plan["provisioning"],
            "gateway_url": plan["gateway_url"],
            "record": plan["persist_spaces"],
        })
    };
    let mode = if flag("verify_memory_list") {
        "list_only"
    } else if flag("retrieval_only") {
        "retrieval"
    } else {
        "full"
    };
    let slot = |slot: &Value| {
        json!({
            "model": slot["model"],
            "provider": slot["provider"],
            "base_url": slot["base_url"],
            "key_env": slot["key_env"],
            "enabled": slot["enabled"],
        })
    };
    let trace: Vec<&str> = [
        ("write", "write_trace"),
        ("stages", "stage_subscribe"),
        ("full", "full_trace"),
    ]
    .into_iter()
    .filter(|(_, key)| flag(key))
    .map(|(name, _)| name)
    .collect();
    let machine = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let fallback = match plan["concurrency"].as_u64() {
        Some(count) if count == machine as u64 => json!("machine"),
        _ => plan["concurrency"].clone(),
    };
    let limit = if flag("all_questions") {
        json!("all")
    } else {
        plan["max_questions"].clone()
    };
    json!({
        "connection": {
            "endpoint": plan["endpoint"],
            "namespace": plan["namespace"],
            "service_space": plan["service_space_id"],
            "data_token_env": plan["data_token_env"],
            "metrics_url": plan["metrics_url"],
            "require_schema": plan["require_namespace_schema"],
        },
        "profile": plan["methodology"]["profile"],
        "target": target,
        "ingest": {
            "wait": plan["ingest_wait"],
            "window": plan["ingest"]["window"],
            "terminal_timeout_secs": plan["ingest"]["terminal_timeout_secs"],
            "bounds_url": plan["ingest"]["bounds_url"],
            "bounds_token_env": plan["ingest"]["bounds_token_env"],
        },
        "selection": {
            "benchmark": plan["dataset"],
            "conversation": plan["only_conversation"],
            "ids": plan["question_ids"],
            "types": plan["question_type"],
            "offset": plan["offset"],
            "limit": limit,
        },
        "scoring": {
            "mode": mode,
            "judge": slot(&plan["judge"]),
            "synth": slot(&plan["synth"]),
        },
        "repetition": {
            "count": plan["repetitions"],
            "scope": plan["repeat_scope"],
            "tolerance": plan["stability_tolerance"],
        },
        "pools": {
            "spaces_writing": plan["scheduler"]["spaces_writing"],
            "settle": plan["scheduler"]["settle"],
            "brain_reads": plan["scheduler"]["brain_reads"],
            "llm": plan["scheduler"]["llm"],
            "provider_rpm": plan["scheduler"]["provider_rpm"],
            "provider_tpm": plan["scheduler"]["provider_tpm"],
            "latency_samples": plan["scheduler"]["latency_samples"],
            "fallback": fallback,
            "question_error_limit": plan["question_error_limit"],
        },
        "top_k": plan["top_k"],
        "trace": trace,
        "files": {
            "datasets_dir": plan["datasets_dir"],
            "output_dir": plan["output_dir"],
            "runs_dir": plan["runs_dir"],
        },
    })
}

/// Today's methodology hash in the offline plan.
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
