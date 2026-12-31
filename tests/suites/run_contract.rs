use std::fs;
use std::io::ErrorKind;
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use brain_db_sdk::wire::{
    types::{SourceContext, WaitMode},
    Opcode,
};
use brain_eval::bench::core::outcome::QuestionResult;
use brain_eval::report::run_report::QuestionRecord;
use brain_eval::report::shape::ProtocolBlockReason;
use serde_json::Value;
use uuid::Uuid;

#[path = "run_contract/gateway.rs"]
mod gateway;
#[path = "run_contract/peer.rs"]
mod peer;

use gateway::{Gateway, Whoami};
use peer::{Event, Peer, Scenario, Q1_ORACLE_CUE, Q1_ORACLE_MEMORY, WRITE_LSN};

const ADMIN_TOKEN: &str = "private-admin-token-fixture";
const TOKEN: &str = "private-data-token-fixture";
const PROXY_KEY: &str = "private-proxy-key-fixture";
const INVALID_DATASET: &str = "private-invalid-dataset-fixture";
const STAGING_TOKEN_ENV: &str = "BRAIN_EVAL_SMOKE_DATA_TOKEN";
const SERVICE_SPACE: &str = "22222222-2222-2222-2222-222222222222";
const SPACE_KEY: &str = "private-space-key-fixture-for-an-existing-space";
const SPACE_KEY_ENV: &str = "BRAIN_EVAL_FIXTURE_SPACE_KEY";
const EXISTING_SPACE_ID: &str = "01a2912d-cc90-7bf0-9df2-94f6f86bc2f8";

struct Sandbox(PathBuf);

impl Sandbox {
    fn new() -> Self {
        let root = std::env::var_os("SCRATCH")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../.work/scratchpad/113-brain-eval-runtime-separation")
            });
        fs::create_dir_all(&root).expect("create scratch root");
        let root = root.canonicalize().expect("resolve scratch root");
        let path = root.join(format!("run-contract-{}", Uuid::now_v7()));
        fs::create_dir(&path).expect("create subprocess fixture directory");
        let sandbox = Self(path);
        let docker = sandbox.0.join("docker");
        fs::write(
            &docker,
            "#!/bin/sh\nprintf '%s\\n' docker >> operations.log\nexit 97\n",
        )
        .expect("write Docker invocation fixture");
        fs::set_permissions(&docker, fs::Permissions::from_mode(0o700))
            .expect("enable Docker invocation fixture");
        sandbox
    }

    fn command(&self) -> Command {
        let mut command = self.base_command();
        command.arg("run");
        command
    }

    fn base_command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_brain-eval"));
        command
            .env_clear()
            .env("PATH", &self.0)
            .current_dir(&self.0);
        command
    }

    fn operation_log(&self, listener: Option<&TcpListener>) -> Vec<String> {
        let mut operations = match fs::read_to_string(self.0.join("operations.log")) {
            Ok(log) => log.lines().map(str::to_owned).collect(),
            Err(error) if error.kind() == ErrorKind::NotFound => Vec::new(),
            Err(error) => panic!("read operation log: {error}"),
        };
        if let Some(listener) = listener {
            loop {
                match listener.accept() {
                    Ok(_) => operations.push("loopback connection".to_owned()),
                    Err(error) if error.kind() == ErrorKind::WouldBlock => break,
                    Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                    Err(error) => panic!("accept loopback connection: {error}"),
                }
            }
        }
        operations
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).expect("remove subprocess fixture directory");
    }
}

fn execute(command: &mut Command, timeout: Duration) -> Output {
    execute_observed(command, timeout, None)
}

type Observer<'a> = Option<&'a mut dyn FnMut() -> Result<(), String>>;

fn execute_observed(
    command: &mut Command,
    timeout: Duration,
    mut observer: Observer<'_>,
) -> Output {
    let capture = command
        .get_current_dir()
        .expect("subprocess sandbox")
        .join(Uuid::now_v7().to_string());
    let stdout = capture.with_extension("stdout");
    let stderr = capture.with_extension("stderr");
    let mut child = command
        .stdin(Stdio::null())
        .stdout(fs::File::create(&stdout).expect("capture subprocess stdout"))
        .stderr(fs::File::create(&stderr).expect("capture subprocess stderr"))
        .spawn()
        .expect("launch brain-eval");
    let deadline = Instant::now() + timeout;
    loop {
        let result = child.try_wait();
        let failure = match result {
            Ok(Some(status)) => {
                return Output {
                    status,
                    stdout: fs::read(stdout).expect("read subprocess stdout"),
                    stderr: fs::read(stderr).expect("read subprocess stderr"),
                };
            }
            Ok(None) if Instant::now() < deadline => {
                match observer.as_mut().map(|observe| observe()) {
                    Some(Err(error)) => error,
                    _ => {
                        thread::sleep(Duration::from_millis(10));
                        continue;
                    }
                }
            }
            result => format!("brain-eval did not exit normally before deadline: {result:?}"),
        };
        if child.kill().is_err() {
            assert!(child
                .try_wait()
                .expect("poll brain-eval after kill")
                .is_some());
        }
        child.wait().expect("reap brain-eval");
        panic!(
            "{failure}\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&fs::read(stdout).expect("read subprocess stdout")),
            String::from_utf8_lossy(&fs::read(stderr).expect("read subprocess stderr")),
        );
    }
}

struct OfflineFixture {
    sandbox: Sandbox,
    listener: TcpListener,
    endpoint: String,
}

impl OfflineFixture {
    fn new() -> Self {
        let sandbox = Sandbox::new();
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback observer");
        listener
            .set_nonblocking(true)
            .expect("observe queued connections without blocking");
        let endpoint = listener
            .local_addr()
            .expect("read loopback address")
            .to_string();
        fs::write(
            sandbox.0.join("eval.toml"),
            format!(
                r#"bench = "dmr"

[brain]
endpoint = "{endpoint}"
namespace = "toml-namespace"
service_space = "15a99947-619a-4e8d-b116-0a02e1283ab1"
data_token_env = "BRAIN_EVAL_FIXTURE_TOKEN"

[providers.proxy]
base_url = "http://{endpoint}/v1"
key_env = "BRAIN_EVAL_FIXTURE_PROXY_KEY"

[data]
dir = "missing-datasets"

[output]
dir = "reports"

[select]
limit = 8

[read]
top_k = 2
"#
            ),
        )
        .expect("write Eval configuration fixture");
        Self {
            sandbox,
            listener,
            endpoint,
        }
    }

    /// `plan run --json` over the fixture configuration.
    fn plan(&self, args: &[&str]) -> Output {
        self.invoke(&["plan", "run", "--json"], args, Some(PROXY_KEY))
    }

    /// `plan run` printing `key = value  # origin` lines.
    fn plan_text(&self, args: &[&str]) -> Output {
        self.invoke(&["plan", "run"], args, Some(PROXY_KEY))
    }

    /// `run` over the fixture configuration.
    fn run(&self, args: &[&str]) -> Output {
        self.invoke(&["run"], args, Some(PROXY_KEY))
    }

    fn invoke(&self, verb: &[&str], args: &[&str], proxy_key: Option<&str>) -> Output {
        let mut command = self.sandbox.base_command();
        command
            .args(verb)
            .args(["--config", "eval.toml"])
            .args(args)
            .env("BRAIN_EVAL_FIXTURE_TOKEN", TOKEN)
            .env("BRAIN_EVAL_BRAIN_NAMESPACE", "env-namespace")
            .env("BRAIN_EVAL_READ_TOP_K", "4");
        if let Some(key) = proxy_key {
            command.env("BRAIN_EVAL_FIXTURE_PROXY_KEY", key);
        }
        let output = execute(&mut command, Duration::from_secs(10));
        assert_eq!(
            self.sandbox.operation_log(Some(&self.listener)),
            Vec::<String>::new()
        );
        for path in ["reports", "eval-reports", "missing-datasets", "runs"] {
            assert!(!self
                .sandbox
                .0
                .join(path)
                .try_exists()
                .expect("check fixture path"));
        }
        assert_redacted(&output.stdout);
        assert_redacted(&output.stderr);
        output
    }
}

/// The resolved value of `key` in a JSON plan.
fn planned<'a>(plan: &'a Value, key: &str) -> &'a Value {
    &plan["settings"]
        .as_array()
        .expect("plan settings")
        .iter()
        .find(|row| row["key"] == key)
        .unwrap_or_else(|| panic!("plan omits {key}"))["value"]
}

#[test]
fn run_help_describes_the_wire_client() {
    let sandbox = Sandbox::new();
    let output = execute(sandbox.command().arg("--help"), Duration::from_secs(10));
    assert_eq!(output.status.code(), Some(0));
    let help = String::from_utf8_lossy(&output.stdout);
    for label in [
        "--config",
        "--endpoint",
        "--service-space",
        "--data-token-env",
        "--target",
        "--provider",
        "Brain data-plane IP:port",
    ] {
        assert!(help.contains(label), "run help omitted {label}");
    }
    for removed in [
        "--image-tag",
        "--model-volume",
        "--admin-secret",
        "--self-boot",
        "--validate-config",
        "--dry-run",
        "--proxy-base-url",
    ] {
        assert!(!help.contains(removed), "run help advertised {removed}");
    }
    let output = execute(
        sandbox.base_command().args(["plan", "run", "--help"]),
        Duration::from_secs(10),
    );
    assert_eq!(output.status.code(), Some(0));
    let help = String::from_utf8_lossy(&output.stdout);
    for label in ["--json", "--config", "--endpoint"] {
        assert!(help.contains(label), "plan run help omitted {label}");
    }
    assert!(sandbox.operation_log(None).is_empty());
}

#[test]
fn offline_modes_print_the_redacted_plan_without_connecting_or_loading_datasets() {
    let fixture = OfflineFixture::new();
    let args = ["--top-k", "6", "--scoring", "retrieval"];
    let output = fixture.plan(&args);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty(), "plan emitted diagnostics");
    let plan: Value = serde_json::from_slice(&output.stdout).expect("read redacted plan");
    assert_eq!(planned(&plan, "brain.endpoint"), fixture.endpoint.as_str());
    assert_eq!(planned(&plan, "brain.namespace"), "env-namespace");
    assert_eq!(planned(&plan, "select.limit"), "8");
    assert_eq!(planned(&plan, "read.top_k"), 6);
    assert_eq!(planned(&plan, "bench"), "dmr");
    assert_eq!(planned(&plan, "data.dir"), "missing-datasets");
    assert_eq!(
        planned(&plan, "brain.data_token_env"),
        "env:BRAIN_EVAL_FIXTURE_TOKEN (set)"
    );
    for slot in ["judge", "synth"] {
        assert_eq!(
            plan["scorers"][slot]["key_env"],
            "BRAIN_EVAL_FIXTURE_PROXY_KEY"
        );
        assert_eq!(plan["scorers"][slot]["enabled"], false);
    }
    assert!(
        plan["selection"]["unavailable"]
            .as_str()
            .expect("unread dataset note")
            .contains("missing-datasets"),
        "the plan claimed a selection from a dataset that does not exist"
    );

    let output = fixture.plan_text(&args);
    assert_eq!(output.status.code(), Some(0));
    assert!(output.stderr.is_empty(), "text plan emitted diagnostics");
    let text = String::from_utf8_lossy(&output.stdout);
    for line in [
        "read.top_k = 6  # cli".to_owned(),
        "brain.namespace = \"env-namespace\"  # env:BRAIN_EVAL_BRAIN_NAMESPACE".to_owned(),
        "brain.data_token_env = env:BRAIN_EVAL_FIXTURE_TOKEN (set)  # toml:eval.toml".to_owned(),
        format!(
            "brain.endpoint = \"{}\"  # toml:eval.toml",
            fixture.endpoint
        ),
    ] {
        assert!(
            text.lines().any(|row| row == line),
            "text plan omitted {line}"
        );
    }
}

#[test]
fn scoring_configuration_matches_binary() {
    let fixture = OfflineFixture::new();
    let path = fixture.sandbox.0.join("eval.toml");
    let config = fs::read_to_string(&path).expect("read synthetic TOML");
    fs::write(
        &path,
        config.replace("[providers.proxy]", "[providers.anthropic]"),
    )
    .expect("configure the Anthropic-compatible scoring slot");

    for (slot, flag, other) in [
        ("judge", "--judge=claude-sonnet-4-6", "synth"),
        ("synth", "--synth=claude-sonnet-4-6", "judge"),
    ] {
        let output = fixture.invoke(
            &["plan", "run", "--json"],
            &[flag, "--scoring", "retrieval"],
            None,
        );
        assert_eq!(output.status.code(), Some(0));
        assert!(output.stderr.is_empty());
        let plan: Value = serde_json::from_slice(&output.stdout).expect("read retrieval plan");
        assert_eq!(plan["scorers"][slot]["enabled"], false);
        assert_eq!(plan["scorers"][other]["enabled"], false);

        if cfg!(feature = "live-llm") {
            let output = fixture.plan(&[flag]);
            assert_eq!(output.status.code(), Some(0));
            assert!(output.stderr.is_empty());
            let plan: Value = serde_json::from_slice(&output.stdout).expect("read scoring plan");
            assert_eq!(plan["scorers"][slot]["provider"], "anthropic");
            assert_eq!(
                plan["scorers"][slot]["base_url"],
                format!("http://{}/v1", fixture.endpoint)
            );
            assert_eq!(plan["scorers"][slot]["enabled"], true);
            assert_eq!(plan["scorers"][other]["enabled"], false);
        } else {
            // Full scoring calls the judge, so it is the first role refused
            // whichever model the flag names.
            for verb in [&["run"][..], &["plan", "run"], &["plan", "run", "--json"]] {
                let output = fixture.invoke(verb, &[flag], None);
                assert_eq!(output.status.code(), Some(2), "{flag} in {verb:?}");
                assert!(output.stdout.is_empty());
                assert_eq!(
                    String::from_utf8_lossy(&output.stderr).trim(),
                    "error: scoring.judge requires the live-llm build feature"
                );
            }
        }
    }
}

#[test]
fn offline_config_file_size_boundary() {
    const LIMIT: usize = 1024 * 1024;

    let fixture = OfflineFixture::new();
    let path = fixture.sandbox.0.join("eval.toml");
    let mut config = fs::read(&path).expect("read synthetic TOML");
    config.extend_from_slice(b"# synthetic padding ");
    config.resize(LIMIT, b' ');

    for (size, status) in [(LIMIT, 0), (LIMIT + 1, 2)] {
        config.resize(size, b' ');
        fs::write(&path, &config).expect("write padded synthetic TOML");
        for json in [true, false] {
            let args = ["--scoring", "retrieval"];
            let output = if json {
                fixture.plan(&args)
            } else {
                fixture.plan_text(&args)
            };
            assert_eq!(
                output.status.code(),
                Some(status),
                "json={json} at {size} bytes"
            );
            if status != 0 {
                assert!(output.stdout.is_empty());
                assert_eq!(
                    String::from_utf8_lossy(&output.stderr).trim(),
                    "error: config exceeds the 1 MiB size limit"
                );
                continue;
            }
            assert!(output.stderr.is_empty());
            if json {
                let plan: Value =
                    serde_json::from_slice(&output.stdout).expect("read redacted plan");
                assert_eq!(planned(&plan, "bench"), "dmr");
            } else {
                assert!(String::from_utf8_lossy(&output.stdout)
                    .lines()
                    .any(|line| line == "bench = \"dmr\"  # toml:eval.toml"));
            }
        }
    }
}

#[test]
fn invalid_preflight_refuses_before_connecting() {
    let fixture = OfflineFixture::new();
    for (args, setting) in [
        (&[INVALID_DATASET][..], "bench"),
        (
            &["--data-token-env", "BRAIN_EVAL_MISSING_TOKEN"][..],
            "brain.data_token_env",
        ),
    ] {
        let args = [args, &["--scoring", "retrieval"]].concat();
        let output = fixture.run(&args);
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
        let diagnostic = String::from_utf8_lossy(&output.stderr);
        assert!(
            diagnostic.contains(&format!("error: {setting} ")),
            "missing {setting} diagnostic"
        );
    }
}

fn assert_redacted(bytes: &[u8]) {
    let text = String::from_utf8_lossy(bytes);
    for marker in [TOKEN, ADMIN_TOKEN, PROXY_KEY, INVALID_DATASET, SPACE_KEY] {
        assert!(
            !text.contains(marker),
            "subprocess exposed a private fixture value"
        );
    }
}

fn write_online_dataset(sandbox: &Sandbox) {
    fs::create_dir_all(sandbox.0.join("datasets/dmr")).expect("create DMR fixture");
    let rows: String = (1..=2)
        .map(|n| {
            let row = serde_json::json!({
                "id": format!("q{n}"),
                "conversation_id": format!("c{n}"),
                "question": format!("Color {n}?"),
                "answer": "blue",
                "sessions": [{"turns": [{"role": "user", "content": format!("Color {n} is blue.")}]}]
            });
            format!("{row}\n")
        })
        .collect();
    fs::write(sandbox.0.join("datasets/dmr/dmr.jsonl"), rows).expect("write DMR fixture");
}

fn online_run(
    sandbox: &Sandbox,
    scenario: Scenario,
    reports: &str,
    extra: &[&str],
) -> (Output, Vec<Event>) {
    online_run_with_peer(sandbox, Peer::start(scenario), reports, false, extra)
}

fn online_run_with_peer(
    sandbox: &Sandbox,
    peer: Peer,
    reports: &str,
    write_trace: bool,
    extra: &[&str],
) -> (Output, Vec<Event>) {
    let mut command = sandbox.command();
    command.arg("dmr");
    let extra = [&["--concurrency", "2"][..], extra].concat();
    online_run_with_command(
        sandbox,
        peer,
        reports,
        write_trace,
        &extra,
        &mut command,
        None,
    )
}

fn online_run_with_command(
    sandbox: &Sandbox,
    peer: Peer,
    reports: &str,
    write_trace: bool,
    extra: &[&str],
    command: &mut Command,
    observer: Observer<'_>,
) -> (Output, Vec<Event>) {
    let metrics =
        (!extra.contains(&"--metrics-url")).then(|| peer.diagnostic_metrics(QUIET_METRICS));
    if let Some(metrics) = &metrics {
        command.env("BRAIN_EVAL_BRAIN_METRICS_URL", metrics.url());
    }
    let admin = TcpListener::bind(("127.0.0.1", 0)).expect("bind admin observer");
    admin
        .set_nonblocking(true)
        .expect("observe admin without blocking");
    command
        .env("BRAIN_EVAL_FIXTURE_TOKEN", TOKEN)
        .env(
            "BRAIN_EVAL_ADMIN_PORT",
            admin
                .local_addr()
                .expect("admin address")
                .port()
                .to_string(),
        )
        .env("BRAIN_EVAL_ADMIN_SECRET", ADMIN_TOKEN)
        .env("BRAIN_EVAL_SCHEDULER_LATENCY_SAMPLES", "0")
        .args([
            "--endpoint",
            &peer.endpoint().to_string(),
            "--namespace",
            "acme",
            "--service-space",
            SERVICE_SPACE,
            "--data-token-env",
            "BRAIN_EVAL_FIXTURE_TOKEN",
            "--datasets-dir",
            "datasets",
            "--output-dir",
            reports,
            "--scoring",
            "retrieval",
        ]);
    if !extra.contains(&"--trace") {
        command.args(["--trace", if write_trace { "write" } else { "none" }]);
    }
    command.args(extra);
    let output = if observer.is_some() {
        execute_observed(command, Duration::from_secs(20), observer)
    } else {
        execute(command, Duration::from_secs(20))
    };
    let events = peer.finish();
    assert_redacted(&output.stdout);
    assert_redacted(&output.stderr);
    assert!(
        sandbox.operation_log(Some(&admin)).is_empty(),
        "Eval invoked Docker or connected to admin"
    );
    (output, events)
}

fn report_files(sandbox: &Sandbox, reports: &str) -> Vec<PathBuf> {
    let entries = match fs::read_dir(sandbox.0.join(reports)) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Vec::new(),
        Err(error) => panic!("read fixture reports: {error}"),
    };
    entries
        .map(|entry| {
            let path = entry.expect("fixture report entry").path();
            assert_redacted(&fs::read(&path).expect("read fixture report artifact"));
            path
        })
        .collect()
}

#[test]
fn online_refusals_stop_at_the_relevant_boundary() {
    use Opcode::{Auth, EncodeReq, GetCapabilitiesReq, Hello, SchemaGetReq, SpaceCreateReq};

    let cases: [(_, _, &[_], &[_], _); 5] = [
        (
            Scenario::IdentityMismatch,
            false,
            &[],
            &[Hello, Auth],
            "Brain service identity mismatch; provision a data token",
        ),
        (
            Scenario::DelegationDenied,
            false,
            &[],
            &[Hello, Auth, GetCapabilitiesReq],
            "Brain delegation probe failed; check ACT_AS",
        ),
        (
            Scenario::SchemaMissing,
            false,
            &["--require-schema"],
            &[Hello, Auth, GetCapabilitiesReq, SchemaGetReq],
            "Brain namespace has no active schema; provision one",
        ),
        (
            Scenario::Normal,
            true,
            &["--ids", "q-missing"],
            &[Hello, Auth, GetCapabilitiesReq],
            "question ID \"q-missing\" was not found",
        ),
        (
            Scenario::CredentialMissing,
            true,
            &["--limit", "1"],
            &[
                Hello,
                Auth,
                GetCapabilitiesReq,
                Hello,
                Auth,
                SpaceCreateReq,
                EncodeReq,
            ],
            "Ask the Brain operator to provision the namespace LLM credential",
        ),
    ];

    for (scenario, dataset, extra, expected, diagnostic) in cases {
        let sandbox = Sandbox::new();
        if dataset {
            write_online_dataset(&sandbox);
        }
        let args = ["--record", "spaces.json"]
            .into_iter()
            .chain(extra.iter().copied())
            .collect::<Vec<_>>();
        let (output, events) = online_run(&sandbox, scenario, "reports", &args);
        assert_eq!(output.status.code(), Some(1), "{diagnostic}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(diagnostic),
            "expected {diagnostic}: {stderr}"
        );
        assert_eq!(
            events.iter().map(Event::opcode).collect::<Vec<_>>(),
            expected
        );
        assert!(!events.iter().any(Event::accepted_write));
        if matches!(scenario, Scenario::SchemaMissing) {
            assert_eq!(events[2].identity().space, events[3].identity().space);
        }
        assert!(!sandbox
            .0
            .join("spaces.json")
            .try_exists()
            .expect("check refused manifest"));
        let artifacts = report_files(&sandbox, "reports");
        if matches!(scenario, Scenario::CredentialMissing) {
            assert_eq!(
                artifacts.len(),
                2,
                "credential refusal artifacts: {artifacts:?}"
            );
            let partial = artifacts
                .iter()
                .find(|path| path.to_string_lossy().ends_with(".partial.jsonl"))
                .expect("credential refusal partial file");
            assert!(fs::read(partial)
                .expect("read refused partial file")
                .is_empty());
            let progress = artifacts
                .iter()
                .find(|path| path.to_string_lossy().ends_with(".progress.jsonl"))
                .expect("credential refusal progress file");
            let progress = fs::read_to_string(progress).expect("read refused progress file");
            assert!(
                progress.ends_with('\n'),
                "progress must end on a complete row"
            );
            let rows = progress
                .lines()
                .map(serde_json::from_str)
                .collect::<Result<Vec<Value>, _>>()
                .expect("parse refused progress rows");
            assert_eq!(rows.len(), 2);
            let selected = &rows[0];
            assert_eq!(selected["event"], "selected");
            assert_eq!(selected["question_ids"], serde_json::json!(["q1"]));
            assert_eq!(selected["counts"]["pending"], 1);
            let run_id: Uuid =
                serde_json::from_value(selected["run_id"].clone()).expect("progress UUID");
            for (seq, row) in rows.iter().enumerate() {
                assert_eq!(row["version"], 1);
                assert_eq!(row["seq"], seq);
                assert_eq!(row["run_id"], serde_json::json!(run_id));
                assert_eq!(row["counts"]["selected"], 1);
                assert_eq!(row["counts"]["done"], 0);
            }
            let unresolved = &rows[1];
            assert_eq!(unresolved["event"], "state");
            assert_eq!(unresolved["index"], 0);
            assert_eq!(unresolved["state"], "ingesting");
            assert_eq!(unresolved["counts"]["active"], 1);
            assert_eq!(unresolved["counts"]["pending"], 0);
        } else {
            assert!(artifacts.is_empty(), "early refusal published artifacts");
        }
    }
}

fn assert_online_report(sandbox: &Sandbox, reports: &str) -> (Value, Value) {
    let files = report_files(sandbox, reports);
    let sidecars: Vec<_> = files
        .iter()
        .filter(|path| {
            path.file_name()
                .expect("report name")
                .to_string_lossy()
                .ends_with(".run.json")
        })
        .collect();
    assert_eq!(sidecars.len(), 1, "expected one published run sidecar");
    let sidecar = sidecars[0];
    let stem = sidecar
        .file_name()
        .expect("run sidecar name")
        .to_string_lossy();
    let stem = stem.strip_suffix(".run.json").expect("run sidecar suffix");
    for suffix in ["json", "html", "txt", "partial.jsonl"] {
        assert!(
            files.contains(&sandbox.0.join(reports).join(format!("{stem}.{suffix}"))),
            "missing {suffix} artifact"
        );
    }
    let report = read_json(sidecar);
    let questions = report["read"]["per_question"]
        .as_array()
        .expect("reported questions");
    assert_eq!(questions.len(), 2);
    let context_sum: u64 = questions
        .iter()
        .map(|row| {
            row["reader_context_tokens"]
                .as_u64()
                .expect("question reader context")
        })
        .sum();
    assert_eq!(report["read"]["reader_context_tokens_sum"], context_sum);
    assert_eq!(
        report["read"]["reader_context_tokens_mean"].as_f64(),
        Some(context_sum as f64 / questions.len() as f64),
    );
    for id in ["q1", "q2"] {
        assert!(questions
            .iter()
            .any(|row| row["question_id"] == id && row["retrieval_failed"] == false));
    }
    (
        read_json(&sidecar.with_file_name(format!("{stem}.json"))),
        report,
    )
}

fn read_json(path: &Path) -> Value {
    let bytes = fs::read(path).expect("read fixture JSON artifact");
    assert_redacted(&bytes);
    serde_json::from_slice(&bytes).expect("decode fixture JSON artifact")
}

#[tokio::test]
async fn delegated_space_create_is_idempotent_and_ack_waits_for_stages() {
    assert_ingest_lifecycle(Scenario::StageAck, false, 1).await;
}

#[tokio::test]
async fn ingest_encodes_session_turns_in_input_order() {
    use brain_db_sdk::wire::{cbor::from_cbor_bytes, types::AuthOkPayload};
    use brain_eval::client::{
        harness::{CheckedService, HarnessOptions},
        turn::TurnRecord,
        Secret,
    };

    let peer = Peer::start(Scenario::Normal);
    let principal: AuthOkPayload = from_cbor_bytes(include_bytes!(
        "../../../brain-sdk/conformance/corpus/resp_auth_ok_act_as.bin"
    ))
    .expect("decode fixture principal");
    let service = CheckedService::connect(
        peer.endpoint(),
        "acme".into(),
        principal.space_id,
        Secret::new(TOKEN),
        false,
    )
    .await
    .expect("connect fixture service")
    .with_harness_options(HarnessOptions::new(false, false));
    let harness = service
        .connect_conversation("fixture:session-order".into())
        .await
        .expect("connect fixture space");
    harness.create_space().await.expect("create fixture space");

    let expected = [
        (2, "zebra", Some("Alice")),
        (2, "apple", Some("Bob")),
        (10, "lemon", None),
    ];
    let turns = expected.map(|(session_id, content, creator)| TurnRecord {
        source_context: creator.map(|creator| SourceContext {
            creator: Some(creator.into()),
            ..SourceContext::default()
        }),
        session_id,
        content: content.into(),
        role: "user".into(),
    });
    harness.ingest(&turns).await.expect("ingest fixture turns");
    harness.close().await.expect("close fixture space");

    let events = peer.finish();
    let observed: Vec<_> = events
        .iter()
        .filter_map(Event::encode)
        .map(|request| {
            (
                request.session_id,
                request.text.as_str(),
                request
                    .source_context
                    .as_ref()
                    .and_then(|context| context.creator.as_deref()),
            )
        })
        .collect();
    assert_eq!(observed, expected);
}

#[tokio::test]
async fn lifecycle_ingest_retains_failed_terminal() {
    assert_ingest_lifecycle(Scenario::StageAckFailed, true, 1).await;
}

#[tokio::test]
async fn lifecycle_ingest_resumes_lagged_subscription() {
    assert_ingest_lifecycle(Scenario::StageAckLagged, false, 2).await;
}

/// Lost live business events are no settlement evidence and no journal gap:
/// the write settles only on its lifecycle terminal, on the one subscription,
/// without a resume or a reopen.
#[tokio::test]
async fn lifecycle_ingest_neither_settles_nor_resubscribes_on_a_live_feed_loss_notice() {
    tokio::time::timeout(
        Duration::from_secs(10),
        assert_ingest_lifecycle(Scenario::StageAckLiveLagged, false, 1),
    )
    .await
    .expect("the live feed loss notice must leave the lifecycle wait on its original subscription");
}

#[tokio::test]
async fn lifecycle_ingest_reopens_an_ended_subscription_and_still_observes_the_terminal() {
    assert_ingest_lifecycle(Scenario::StageAckClosed, false, 2).await;
}

#[tokio::test]
async fn ingest_stops_waiting_and_names_the_stall_when_brain_settles_nothing() {
    use brain_db_sdk::wire::cbor::from_cbor_bytes;
    use brain_db_sdk::wire::types::AuthOkPayload;
    use brain_eval::client::{
        harness::{CheckedService, HarnessOptions, IngestPolicy, IngestWindow},
        turn::TurnRecord,
        Secret,
    };

    let peer = Peer::start(Scenario::StageAckStalled);
    let principal: AuthOkPayload = from_cbor_bytes(include_bytes!(
        "../../../brain-sdk/conformance/corpus/resp_auth_ok_act_as.bin"
    ))
    .unwrap();
    let stall_window = Duration::from_millis(400);
    let service = CheckedService::connect(
        peer.endpoint(),
        "acme".into(),
        principal.space_id,
        Secret::new(TOKEN),
        false,
    )
    .await
    .unwrap()
    .with_harness_options(
        HarnessOptions::new(false, true).with_ingest_policy(IngestPolicy::new(
            IngestWindow::configured(std::num::NonZeroUsize::MIN),
            stall_window,
        )),
    );
    let harness = service
        .connect_conversation("fixture:stalled".into())
        .await
        .unwrap();
    assert!(harness.create_space().await.unwrap());
    let started = std::time::Instant::now();
    let ingest = harness
        .ingest(&[TurnRecord {
            session_id: 0,
            role: "user".into(),
            content: "Brain acknowledges this write and never settles it.".into(),
            source_context: None,
        }])
        .await
        .unwrap();
    let waited = started.elapsed();
    assert!(waited >= stall_window, "{waited:?}");
    assert!(waited < stall_window * 10, "{waited:?}");
    assert!(ingest.completion_incomplete);
    let stall = ingest.stall.expect("named stall").to_string();
    assert!(
        stall.contains("1 writes of this space unsettled, oldest lsn"),
        "{stall}"
    );
    assert!(stall.contains("space settled through lsn 0 of"), "{stall}");
    assert!(stall.ends_with("lifecycle stream open"), "{stall}");
    harness.close().await.unwrap();
    let events = peer.finish();
    assert!(events
        .iter()
        .any(|event| event.opcode() == Opcode::SpaceStatusReq));
}

/// Ingest `turns` writes against a peer that settles nothing until it is
/// asked for the space status, and return the most writes sent between two
/// status reads: the writes the space held unsettled at once.
async fn most_unsettled_writes_admitted(
    lag_budget: u64,
    window: brain_eval::client::harness::IngestWindow,
    turns: usize,
) -> usize {
    use brain_db_sdk::wire::cbor::from_cbor_bytes;
    use brain_db_sdk::wire::types::AuthOkPayload;
    use brain_eval::client::{
        harness::{CheckedService, HarnessOptions, IngestPolicy},
        turn::TurnRecord,
        Secret,
    };

    let peer = Peer::start(Scenario::Backlog { lag_budget });
    let principal: AuthOkPayload = from_cbor_bytes(include_bytes!(
        "../../../brain-sdk/conformance/corpus/resp_auth_ok_act_as.bin"
    ))
    .unwrap();
    let service = CheckedService::connect(
        peer.endpoint(),
        "acme".into(),
        principal.space_id,
        Secret::new(TOKEN),
        false,
    )
    .await
    .unwrap()
    .with_harness_options(
        HarnessOptions::new(false, true)
            .with_ingest_policy(IngestPolicy::new(window, Duration::from_millis(400))),
    );
    let harness = service
        .connect_conversation("fixture:backlog".into())
        .await
        .unwrap();
    assert!(harness.create_space().await.unwrap());
    let records: Vec<_> = (0..turns)
        .map(|turn| TurnRecord {
            session_id: 0,
            role: "user".into(),
            content: format!("Backlogged write number {turn}."),
            source_context: None,
        })
        .collect();
    let ingest = harness.ingest(&records).await.unwrap();
    assert_eq!(ingest.stored_ids.len(), turns);
    assert!(ingest.stall.is_none());
    harness.close().await.unwrap();
    let mut most = 0;
    let mut since_status = 0;
    for event in peer.finish() {
        match event.opcode() {
            Opcode::EncodeReq => {
                since_status += 1;
                most = most.max(since_status);
            }
            Opcode::SpaceStatusReq => since_status = 0,
            _ => {}
        }
    }
    most
}

fn more_than_the_host_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get) + 1
}

#[tokio::test]
async fn a_space_holds_more_unsettled_writes_than_host_cpus_when_its_lag_budget_allows() {
    use brain_eval::client::harness::IngestWindow;
    let turns = more_than_the_host_cpus();
    let budget = u64::try_from(turns).unwrap();
    assert_eq!(
        most_unsettled_writes_admitted(budget, IngestWindow::lag_budget(), turns).await,
        turns
    );
}

#[tokio::test]
async fn a_space_holds_more_unsettled_writes_than_host_cpus_when_brain_keeps_more_resident() {
    use brain_eval::client::harness::IngestWindow;
    let turns = more_than_the_host_cpus();
    let resident = std::num::NonZeroUsize::new(turns).unwrap();
    assert_eq!(
        most_unsettled_writes_admitted(1, IngestWindow::resident(resident), turns).await,
        turns
    );
}

#[tokio::test]
async fn a_space_stops_admitting_writes_at_its_lag_budget_until_brain_settles_them() {
    use brain_eval::client::harness::IngestWindow;
    assert_eq!(
        most_unsettled_writes_admitted(2, IngestWindow::lag_budget(), 5).await,
        2
    );
}

#[tokio::test]
async fn a_space_stops_admitting_writes_at_its_share_of_the_resident_bound() {
    use brain_eval::client::harness::IngestWindow;
    let resident = std::num::NonZeroUsize::new(2).unwrap();
    assert_eq!(
        most_unsettled_writes_admitted(1024, IngestWindow::resident(resident), 5).await,
        2
    );
}

async fn assert_ingest_lifecycle(scenario: Scenario, failed: bool, subscriptions: usize) {
    use brain_db_sdk::wire::cbor::from_cbor_bytes;
    use brain_db_sdk::wire::types::{
        AuthOkPayload, LifecycleFailureCause, LifecycleStage, LifecycleState,
    };
    use brain_eval::client::{harness::CheckedService, turn::TurnRecord, Secret};

    let peer = Peer::start(scenario);
    let principal: AuthOkPayload = from_cbor_bytes(include_bytes!(
        "../../../brain-sdk/conformance/corpus/resp_auth_ok_act_as.bin"
    ))
    .unwrap();
    let service = CheckedService::connect(
        peer.endpoint(),
        "acme".into(),
        principal.space_id,
        Secret::new(TOKEN),
        false,
    )
    .await
    .unwrap();
    let harness = service
        .connect_conversation("fixture:repeat".into())
        .await
        .unwrap();
    assert!(harness.create_space().await.unwrap());
    assert!(!harness.create_space().await.unwrap());
    let ingest = harness
        .ingest(&[TurnRecord {
            session_id: 0,
            role: "user".into(),
            content: "The fixture sends a durable acknowledgement first.".into(),
            source_context: None,
        }])
        .await
        .unwrap();
    assert_eq!(ingest.attempted, 1);
    assert_eq!(ingest.completion_incomplete, failed);
    assert_eq!(ingest.declared_stage_ledger().proves_completion(), !failed);
    let write = &ingest.memory_lifecycles[0];
    assert_eq!(write.observed_completions.len(), 1);
    let expected = if failed {
        LifecycleState::Failed {
            stage: LifecycleStage::Extraction,
            cause: LifecycleFailureCause::RetryExhausted,
        }
    } else {
        LifecycleState::Settled
    };
    assert_eq!(write.terminal().unwrap().event.state, expected);
    harness.close().await.unwrap();
    let events = peer.finish();
    assert_eq!(
        events
            .iter()
            .filter(|event| event.opcode() == Opcode::SubscribeReq)
            .count(),
        subscriptions
    );
    assert!(events
        .iter()
        .any(|event| event.opcode() == Opcode::SpaceStatusReq));
    let creates: Vec<_> = events
        .iter()
        .filter(|event| event.opcode() == Opcode::SpaceCreateReq)
        .collect();
    assert_eq!(creates.len(), 2);
    assert_eq!(creates[0].identity(), creates[1].identity());
}

fn run_sliding_ingest(stuck: bool) -> (Output, Vec<Event>, Vec<Value>) {
    let sandbox = Sandbox::new();
    fs::create_dir_all(sandbox.0.join("datasets/dmr")).unwrap();
    let row = serde_json::json!({
        "id": "q1",
        "conversation_id": "c1",
        "question": "Color?",
        "answer": "blue",
        "sessions": [
            {"turns": [{"role": "user", "content": "first"}]},
            {"turns": [
                {"role": "assistant", "content": "ignored"},
                {"role": "user", "content": "second"},
                {"role": "user", "content": "third"}
            ]},
            {"turns": [{"role": "user", "content": "fourth"}]}
        ]
    });
    fs::write(sandbox.0.join("datasets/dmr/dmr.jsonl"), format!("{row}\n")).unwrap();
    let (output, events) = online_run(
        &sandbox,
        Scenario::SlidingWindow { stuck },
        "reports",
        &[
            "--trace",
            "stages",
            if stuck {
                "--ingest-window=1"
            } else {
                "--ingest-window=2"
            },
            if stuck {
                "--ingest-stall-secs=1"
            } else {
                "--ingest-stall-secs=4"
            },
        ],
    );
    let directory = fs::read_dir(sandbox.0.join("runs/dmr"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let records = fs::read_to_string(directory.join("events.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    (output, events, records)
}

#[test]
fn sliding_ingest_refills_in_order_across_sessions_and_settles_before_reads() {
    let (output, ops, records) = run_sliding_ingest(false);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let writes: Vec<_> = ops
        .iter()
        .filter_map(Event::encode)
        .map(|encode| encode.text.as_str())
        .collect();
    assert_eq!(writes, ["first", "second", "third", "fourth"]);
    assert_eq!(
        ops.iter()
            .filter(|op| op.opcode() == Opcode::SubscribeReq)
            .count(),
        1
    );
    let evidence: Vec<_> = records
        .iter()
        .filter_map(|record| {
            let event = record["event"].as_str()?;
            matches!(event, "write_acked" | "memory_settled").then(|| {
                (
                    event,
                    record["session"].as_u64().unwrap(),
                    record["turn"].as_u64().unwrap(),
                )
            })
        })
        .collect();
    assert_eq!(
        evidence,
        [
            ("write_acked", 0, 0),
            ("write_acked", 1, 1),
            ("memory_settled", 1, 1),
            ("write_acked", 1, 2),
            ("memory_settled", 1, 2),
            ("write_acked", 2, 0),
            ("memory_settled", 0, 0),
            ("memory_settled", 2, 0),
        ]
    );
    let settled = records
        .iter()
        .position(|record| record["event"] == "space_settled")
        .unwrap();
    let last_terminal = records
        .iter()
        .rposition(|record| record["event"] == "memory_settled")
        .unwrap();
    let recall = records
        .iter()
        .position(|record| record["event"] == "recall_done")
        .unwrap();
    assert!(last_terminal < settled && settled < recall);
    let first_recall = ops
        .iter()
        .position(|op| op.opcode() == Opcode::RecallReq)
        .unwrap();
    assert_eq!(
        ops[..first_recall]
            .iter()
            .filter_map(Event::settled_through_lsn)
            .collect::<Vec<_>>(),
        [0, 0, 4]
    );
}

#[test]
fn a_write_may_wait_longer_than_the_stall_window_while_the_run_keeps_settling() {
    let sandbox = Sandbox::new();
    fs::create_dir_all(sandbox.0.join("datasets/dmr")).unwrap();
    let turns: Vec<_> = (0..6)
        .map(|turn| serde_json::json!({"role": "user", "content": format!("turn {turn}")}))
        .collect();
    let row = serde_json::json!({
        "id": "q1",
        "conversation_id": "c1",
        "question": "Color?",
        "answer": "blue",
        "sessions": [{"turns": turns}]
    });
    fs::write(sandbox.0.join("datasets/dmr/dmr.jsonl"), format!("{row}\n")).unwrap();
    let (output, ops) = online_run(
        &sandbox,
        Scenario::SlowSettlement,
        "reports",
        &[
            "--trace",
            "stages",
            "--ingest-window=6",
            "--ingest-stall-secs=1",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let directory = fs::read_dir(sandbox.0.join("runs/dmr"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let records: Vec<Value> = fs::read_to_string(directory.join("events.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let lags: Vec<u64> = records
        .iter()
        .filter(|record| record["event"] == "memory_settled")
        .map(|record| record["lag_ms"].as_u64().unwrap())
        .collect();
    assert_eq!(lags.len(), 6);
    assert!(lags.iter().any(|&lag| lag > 2_000), "{lags:?}");
    assert!(!records
        .iter()
        .any(|record| record["event"] == "write_settled_unobserved"));
    assert!(records
        .iter()
        .any(|record| record["event"] == "space_settled"));
    assert!(ops.iter().any(|op| op.opcode() == Opcode::RecallReq));
}

#[test]
fn a_write_whose_terminal_never_arrives_frees_its_slot_once_the_space_settles_through_it() {
    let (output, ops, records) = run_sliding_ingest(true);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(ops.iter().filter(|op| op.accepted_write()).count(), 4);
    let released = records
        .iter()
        .position(|record| record["event"] == "write_settled_unobserved")
        .expect("status-settled write");
    let second_ack = records
        .iter()
        .position(|record| record["event"] == "write_acked" && record["lsn"] == 2)
        .unwrap();
    assert!(released < second_ack);
    assert_eq!(
        records[released]["memory_id"],
        "00000000000000000000000000000001"
    );
    assert_eq!(
        records
            .iter()
            .filter(|record| record["event"] == "memory_settled")
            .count(),
        3
    );
    assert!(records
        .iter()
        .any(|record| record["event"] == "space_settled"));
    assert!(ops.iter().any(|op| op.opcode() == Opcode::RecallReq));
    // The space settled, but one write's declared stage never reported, so
    // the run reads every question and then refuses to publish.
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("the write pipeline did not settle; see the report"),
        "{stderr}"
    );
}

fn benchmark_events(events: &[Event]) -> Vec<&Event> {
    assert_eq!(
        events.iter().take(3).map(Event::opcode).collect::<Vec<_>>(),
        [Opcode::Hello, Opcode::Auth, Opcode::GetCapabilitiesReq]
    );
    assert!(events[2].identity().space.starts_with("eval-preflight:"));
    events[3..]
        .iter()
        .filter(|event| {
            !matches!(
                event.opcode(),
                Opcode::Hello | Opcode::Auth | Opcode::SpaceCreateReq | Opcode::SpaceStatusReq
            )
        })
        .collect()
}

fn assert_selector_pair(events: &[&Event], selectors: [&str; 2]) {
    let mut actual: Vec<_> = events
        .iter()
        .map(|event| event.identity().space.as_str())
        .collect();
    actual.sort_unstable();
    let mut expected = selectors;
    expected.sort_unstable();
    assert_eq!(actual, expected);
}

#[test]
fn online_ingest_and_external_replay_reuse_conversation_selectors() {
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let (output, events) = online_run(
        &sandbox,
        Scenario::Normal,
        "fresh",
        &["--record", "spaces.json"],
    );
    assert_eq!(
        output.status.code(),
        Some(0),
        "fresh: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_online_report(&sandbox, "fresh");
    let bytes = fs::read(sandbox.0.join("spaces.json")).expect("persisted space manifest");
    assert_redacted(&bytes);
    let manifest: Value = serde_json::from_slice(&bytes).expect("space manifest JSON");
    assert_eq!(manifest["delegated_identity"]["namespace"], "acme");
    let selectors = ["c1", "c2"].map(|conversation| {
        assert_eq!(manifest["ingest"][conversation]["stored"], 1);
        manifest["delegated_identity"]["selectors"][conversation]
            .as_str()
            .expect("persisted selector")
    });
    assert_ne!(selectors[0], selectors[1]);

    let creates: Vec<_> = events
        .iter()
        .filter(|event| event.opcode() == Opcode::SpaceCreateReq)
        .collect();
    assert_selector_pair(&creates, selectors);

    let data_ops = benchmark_events(&events);
    assert_eq!(data_ops.len(), 4);
    for selector in selectors {
        let calls = data_ops
            .iter()
            .filter(|event| event.identity().space == selector)
            .collect::<Vec<_>>();
        assert_eq!(
            calls.iter().map(|event| event.opcode()).collect::<Vec<_>>(),
            [Opcode::EncodeReq, Opcode::RecallReq]
        );
        assert!(calls[0].accepted_write());
    }

    for (reports, repetitions) in [("replay", "1"), ("repeat", "2")] {
        let (output, events) = online_run(
            &sandbox,
            Scenario::Normal,
            reports,
            &[
                "--target",
                "replay:spaces.json",
                "--repetitions",
                repetitions,
            ],
        );
        assert_eq!(
            output.status.code(),
            Some(0),
            "{reports}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let (summary, detailed) = assert_online_report(&sandbox, reports);
        assert_eq!(summary["meta"]["ingest_wait"], "ack");
        assert_eq!(detailed["run"]["ingest_wait"], "ack");
        let reads = benchmark_events(&events);
        assert_eq!(
            reads.len(),
            2 * repetitions
                .parse::<usize>()
                .expect("fixture repetition count")
        );
        assert!(reads
            .iter()
            .all(|event| event.opcode() == Opcode::RecallReq));
        for pass in reads.as_chunks::<2>().0 {
            assert_selector_pair(pass, selectors);
        }
        assert!(
            fs::read(sandbox.0.join("spaces.json")).expect("replayed manifest") == bytes,
            "replay changed the persisted manifest"
        );
    }
}

/// The spaces a fresh run created are deleted once its reports are written,
/// each through the delegation under FORGET; `--keep-space` leaves them.
#[test]
fn a_fresh_run_deletes_the_spaces_it_created_unless_kept() {
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    for (reports, extra, deletes) in [
        ("scratch", &[][..], true),
        ("kept", &["--keep-space"][..], false),
    ] {
        let (output, events) = online_run(&sandbox, Scenario::Normal, reports, extra);
        assert_success(&output);
        assert_online_report(&sandbox, reports);
        let spaces = |opcode: Opcode| {
            let mut spaces: Vec<_> = events
                .iter()
                .filter(|event| event.opcode() == opcode)
                .map(|event| event.identity().space.clone())
                .collect();
            spaces.sort_unstable();
            spaces.dedup();
            spaces
        };
        let created = spaces(Opcode::SpaceCreateReq);
        assert_eq!(created.len(), 2, "{reports}");
        let deleted = spaces(Opcode::SpaceDeleteReq);
        if deletes {
            assert_eq!(deleted, created, "{reports}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(
                stderr.matches("eval: deleted space ").count(),
                2,
                "{stderr}"
            );
            assert!(!stderr.contains("could not delete"), "{stderr}");
        } else {
            assert!(deleted.is_empty(), "{reports}: {deleted:?}");
        }
    }
}

fn assert_dataset_contributors(bench: &str, dataset: &str, file: &str, rows: Vec<Value>) {
    use std::collections::{BTreeMap, BTreeSet};

    let sandbox = Sandbox::new();
    let folder = sandbox.0.join("datasets").join(dataset);
    fs::create_dir_all(&folder).expect("create dataset fixture directory");
    fs::write(folder.join(file), serde_json::to_vec(&rows).unwrap())
        .expect("write dataset fixture");
    let (output, events) = online_run_with_command(
        &sandbox,
        Peer::start(Scenario::Normal),
        "reports",
        false,
        &["--concurrency", "2"],
        sandbox.command().arg(bench),
        None,
    );
    assert_success(&output);

    let mut subjects = BTreeMap::<&str, Vec<&str>>::new();
    for event in events
        .iter()
        .filter(|event| event.opcode() == Opcode::EncodeReq)
    {
        assert!(event.accepted_write());
        let actor = event.identity();
        assert!(
            !actor.subject.is_empty(),
            "ENCODE subject for {}",
            actor.space
        );
        subjects
            .entry(&actor.space)
            .or_default()
            .push(&actor.subject);
    }
    assert_eq!(subjects.len(), 2);
    let distinct: BTreeSet<_> = subjects
        .values()
        .map(|writes| {
            assert_eq!(writes.len(), 2, "one write from each session");
            assert_eq!(writes[0], writes[1], "one subject across sessions");
            writes[0]
        })
        .collect();
    assert_eq!(
        distinct.len(),
        2,
        "distinct conversations have distinct subjects"
    );
}

#[test]
fn locomo_caption_is_an_attachment_and_forensics_match_the_utterance() {
    assert_locomo_turn_text(
        serde_json::json!({
            "dia_id": "D1:1",
            "speaker": "Alice",
            "text": "Look at this.",
            "blip_caption": "A blue bicycle.",
            "img_url": ["https://example.invalid/bicycle.jpg"]
        }),
        Some("A blue bicycle."),
    );
}

#[test]
fn locomo_missing_caption_keeps_the_utterance_and_no_attachment() {
    assert_locomo_turn_text(
        serde_json::json!({
            "dia_id": "D1:1",
            "speaker": "Alice",
            "text": "Look at this.",
            "img_url": ["https://example.invalid/bicycle.jpg"]
        }),
        None,
    );
}

fn assert_locomo_turn_text(turn: Value, expected_caption: Option<&str>) {
    use brain_db_sdk::wire::types::{CivilDateTime, TimePoint, TimePrecision};
    use brain_eval::bench::core::benchmark::Benchmark;
    use brain_eval::bench::datasets::locomo::LocomoBenchmark;
    use brain_eval::bench::lanes::load_conversations;

    let sandbox = Sandbox::new();
    let datasets = sandbox.0.join("datasets");
    let locomo = datasets.join("locomo");
    fs::create_dir_all(&locomo).expect("create LoCoMo fixture directory");
    let path = locomo.join("locomo10.json");
    let rows = serde_json::json!([{
        "sample_id": "caption-fixture",
        "conversation": {
            "session_1": [turn],
            "session_1_date_time": "1:56 pm on 8 May, 2023"
        },
        "qa": [{"question": "What did Alice say?", "answer": "Look at this.", "category": 1}]
    }]);
    fs::write(&path, serde_json::to_vec(&rows).unwrap()).expect("write LoCoMo fixture");

    let instances = LocomoBenchmark.load(&datasets).expect("load ingest turns");
    let turn = &instances[0].sessions[0].turns[0];
    assert_eq!(turn.content, "Look at this.");
    let context = turn.source_context.as_ref().expect("source context");
    assert_eq!(context.creator.as_deref(), Some("Alice"));
    let created = context.created_at.as_ref().expect("source time");
    assert_eq!(created.precision, TimePrecision::Minute);
    assert_eq!(
        created.value,
        TimePoint::Civil(CivilDateTime {
            year: 2023,
            month: 5,
            day: 8,
            hour: 13,
            minute: 56,
            second: 0,
            nanosecond: 0,
        })
    );
    assert_eq!(
        context
            .attachments
            .iter()
            .map(|attachment| attachment.text.as_ref() as &str)
            .collect::<Vec<_>>(),
        expected_caption.into_iter().collect::<Vec<_>>(),
    );

    let conversations = load_conversations(&path).expect("load forensic turns");
    assert_eq!(
        conversations[0]
            .turns
            .values()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        [turn.content.as_str()]
    );
}

#[test]
fn locomo_delegated_encode_uses_a_stable_contributor() {
    let rows = (1..=2)
        .map(|n| {
            serde_json::json!({
                "sample_id": format!("c{n}"),
                "conversation": {
                    "speaker_a": "Alice",
                    "speaker_b": "Bob",
                    "session_1": [{"speaker": "Alice", "text": format!("Color {n} is blue.")}],
                    "session_2": [{"speaker": "Bob", "text": format!("Color {n} is still blue.")}]
                },
                "qa": [{"question": format!("Color {n}?"), "answer": "blue", "category": 1}]
            })
        })
        .collect();
    assert_dataset_contributors("locomo", "locomo", "locomo10.json", rows);
}

#[test]
fn longmemeval_delegated_encode_uses_a_stable_contributor() {
    let rows = (1..=2)
        .map(|n| {
            serde_json::json!({
                "question_id": format!("q{n}"),
                "question_type": "multi-session",
                "question": format!("Color {n}?"),
                "question_date": "2023/05/30 (Tue) 23:40",
                "answer": "blue",
                "answer_session_ids": ["s1", "s2"],
                "haystack_session_ids": ["s1", "s2"],
                "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/21 (Sun) 09:27"],
                "haystack_sessions": [
                    [{"role": "user", "content": format!("Color {n} is blue.")}],
                    [{"role": "user", "content": format!("Color {n} is still blue.")}]
                ]
            })
        })
        .collect();
    assert_dataset_contributors("longmemeval-s", "longmemeval", "longmemeval_s.json", rows);
}

fn progress_rows(sandbox: &Sandbox, reports: &str) -> Result<Vec<Vec<Value>>, String> {
    let entries = match fs::read_dir(sandbox.0.join(reports)) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("read progress directory: {error}")),
    };
    let mut streams = Vec::new();
    for entry in entries {
        let path = entry.map_err(|error| error.to_string())?.path();
        if !path.to_string_lossy().ends_with(".progress.jsonl") {
            continue;
        }
        let bytes = fs::read(&path).map_err(|error| format!("read {}: {error}", path.display()))?;
        let complete = bytes.iter().rposition(|byte| *byte == b'\n');
        let rows = match complete {
            Some(end) => bytes[..end]
                .split(|byte| *byte == b'\n')
                .map(serde_json::from_slice)
                .collect::<Result<Vec<Value>, _>>()
                .map_err(|error| format!("parse {}: {error}", path.display()))?,
            None => Vec::new(),
        };
        streams.push(rows);
    }
    Ok(streams)
}

fn assert_inventory(rows: &[Value], repetition: usize, repetitions: usize) -> Uuid {
    let selected = &rows[0];
    assert_eq!(selected["event"], "selected");
    assert_eq!(selected["question_ids"], serde_json::json!(["q1", "q2"]));
    assert_eq!(selected["counts"]["selected"], 2);
    assert_eq!(selected["counts"]["pending"], 2);
    assert_eq!(selected["repetition"], repetition);
    assert_eq!(selected["repetitions"], repetitions);
    let run_id: Uuid = serde_json::from_value(selected["run_id"].clone()).expect("progress UUID");
    for (seq, row) in rows.iter().enumerate() {
        assert_eq!(row["version"], 1);
        assert_eq!(row["seq"], seq);
        assert_eq!(row["run_id"], selected["run_id"]);
        if seq > 0 {
            assert_ne!(row["event"], "selected");
        }
    }
    run_id
}

#[test]
fn live_progress_isolates_event_file_open_failure() {
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let reports = "reports";
    fs::create_dir(sandbox.0.join(reports)).expect("create report destination");
    let limit = Command::new("getconf")
        .args(["PATH_MAX", "."])
        .current_dir(&sandbox.0)
        .output()
        .expect("query host pathname limit");
    assert_success(&limit);
    let limit: usize = std::str::from_utf8(&limit.stdout)
        .expect("PATH_MAX output")
        .trim()
        .parse()
        .expect("numeric PATH_MAX");
    let stem = format!(
        "dmr-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("current report timestamp")
            .as_nanos()
    );
    let padding = limit
        .checked_sub(reports.len() + 1 + stem.len() + ".partial.jsonl".len() + 1)
        .expect("PATH_MAX accommodates the longest report artifact and terminator");
    let padded = format!("{reports}/{}", "./".repeat(padding / 2));
    let event_suffix = format!("-{}.progress.jsonl", Uuid::nil());
    assert!(padded.len() + stem.len() + event_suffix.len() > limit);
    for suffix in [".partial.jsonl", ".run.json", ".json", ".html", ".txt"] {
        assert!(
            padded.len() + stem.len() + suffix.len() < limit,
            "{suffix} must fit within PATH_MAX={limit}"
        );
    }

    let (output, _) = online_run_with_command(
        &sandbox,
        Peer::start(Scenario::Normal),
        &padded,
        false,
        &["--concurrency", "2"],
        sandbox.command().arg("dmr").env("RUST_LOG", "info"),
        None,
    );
    assert_success(&output);

    let rows: Vec<Value> = std::str::from_utf8(&output.stdout)
        .expect("CLI stdout")
        .lines()
        .filter_map(|line| line.strip_prefix("eval progress "))
        .map(|line| serde_json::from_str(line).expect("console progress JSON"))
        .collect();
    let run_id = assert_inventory(&rows, 1, 1);
    let event_path = rows[0]["events_path"].as_str().expect("event path");
    assert!(event_path.starts_with(&padded));
    assert!(event_path.ends_with(&format!("-{run_id}.progress.jsonl")));
    assert!(event_path.len() > limit);

    let stderr = std::str::from_utf8(&output.stderr).expect("CLI stderr");
    let warnings: Vec<_> = stderr
        .lines()
        .filter(|line| line.contains("evaluation progress publication failed"))
        .collect();
    let [warning] = warnings.as_slice() else {
        panic!("expected one progress publication warning: {stderr}");
    };
    assert!(warning.contains("WARN"), "{warning}");
    assert!(warning.contains(event_path), "{warning}");
    assert!(warning.contains("File name too long"), "{warning}");
    assert!(progress_rows(&sandbox, reports)
        .expect("list event files")
        .is_empty());

    let terminals: Vec<_> = rows
        .iter()
        .filter(|row| row["event"] == "terminal")
        .collect();
    assert_eq!(terminals.len(), 2);
    for index in 0..2 {
        assert_eq!(
            terminals
                .iter()
                .filter(|row| row["index"] == index && row["state"] == "completed")
                .count(),
            1
        );
    }
    assert_eq!(
        rows.last().expect("final progress row")["counts"],
        serde_json::json!({
            "selected": 2, "pending": 0, "active": 0, "done": 2,
            "completed": 2, "failed": 0, "ingest_failed": 0, "retrieval_failed": 0,
            "graded": 0, "ungraded": 2, "accuracy": null
        })
    );

    let (_, detailed) = assert_online_report(&sandbox, reports);
    let records: Vec<QuestionRecord> =
        serde_json::from_value(detailed["read"]["per_question"].clone())
            .expect("full final question records");
    let partial_path = rows[0]["partial_path"].as_str().expect("partial path");
    let partial_name = Path::new(partial_path)
        .file_name()
        .expect("partial filename");
    let partial = fs::read_to_string(sandbox.0.join(reports).join(partial_name))
        .expect("read unaffected partial results");
    assert_eq!(partial.lines().count(), terminals.len());
    for (line, terminal) in partial.lines().zip(terminals) {
        let actual: QuestionResult = serde_json::from_str(line).expect("partial question result");
        let index = terminal["index"].as_u64().expect("question index") as usize;
        let expected = &records[index].result;
        assert_eq!(
            actual.question_id,
            rows[0]["question_ids"][index].as_str().unwrap()
        );
        assert_eq!(
            serde_json::to_value(actual).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
    }
}

#[test]
fn live_progress_local_cli() {
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let (peer, gate) = Peer::start_with_recall_gate(Scenario::Normal, "Color 1?");
    let mut observed_seq = None;
    let (output, _) = online_run_with_command(
        &sandbox,
        peer,
        "live",
        false,
        &["--concurrency", "2", "--record", "spaces.json"],
        sandbox.command().arg("dmr"),
        Some(&mut || {
            if observed_seq.is_some() {
                return Ok(());
            }
            let streams = progress_rows(&sandbox, "live")?;
            let rows = match streams.as_slice() {
                [] => return Ok(()),
                [rows] => rows,
                _ => return Err("expected one live progress stream".to_owned()),
            };
            let mut q1_reading = false;
            let mut q2_terminal = None;
            for row in rows {
                match (row["event"].as_str(), row["index"].as_u64()) {
                    (Some("terminal"), Some(0)) => {
                        return Err("q1 became terminal before recall gate release".to_owned());
                    }
                    (Some("state"), Some(0)) => q1_reading = row["state"] == "reading",
                    (Some("terminal"), Some(1)) if row["state"] == "completed" => {
                        q2_terminal = row["seq"].as_u64();
                    }
                    _ => {}
                }
            }
            if q1_reading && q2_terminal.is_some() && gate.release_if_entered(|| Ok(()))? {
                observed_seq = q2_terminal;
            }
            Ok(())
        }),
    );
    let observed_seq = observed_seq.unwrap_or_else(|| {
        panic!(
            "child exited before q2 completed with q1 gated: {}\nstdout:\n{}\nstderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )
    });
    assert_success(&output);

    let streams = progress_rows(&sandbox, "live").expect("published progress");
    let [rows] = streams.as_slice() else {
        panic!("expected one progress stream");
    };
    assert_inventory(rows, 1, 1);
    assert_progress_console(&output, rows);
    let (_, detailed) = assert_online_report(&sandbox, "live");
    let records = detailed["read"]["per_question"].as_array().unwrap();
    assert_eq!(records[0]["question_id"], "q1");
    assert_eq!(records[1]["question_id"], "q2");
    let terminal: Vec<_> = rows
        .iter()
        .filter(|row| row["event"] == "terminal")
        .collect();
    assert_eq!(terminal.len(), 2);
    assert_eq!(terminal[0]["seq"], observed_seq);
    assert_eq!(terminal[0]["index"], 1);
    assert_eq!(terminal[1]["index"], 0);
    let counts = &terminal[1]["counts"];
    for (field, expected) in [
        ("done", 2),
        ("completed", 2),
        ("active", 0),
        ("pending", 0),
        ("graded", 0),
        ("ungraded", 2),
        ("ingest_failed", 0),
        ("retrieval_failed", 0),
    ] {
        assert_eq!(counts[field], expected, "terminal count {field}");
    }
    assert_eq!(counts["accuracy"], Value::Null);
    let partial = report_files(&sandbox, "live")
        .into_iter()
        .find(|path| path.to_string_lossy().ends_with(".partial.jsonl"))
        .expect("legacy partial results");
    let partial = fs::read_to_string(partial).expect("read legacy partial results");
    assert_eq!(partial.lines().count(), terminal.len());
    for (row, line) in terminal.into_iter().zip(partial.lines()) {
        let index = row["index"].as_u64().unwrap() as usize;
        assert_eq!(row["record"], records[index], "full question evidence");
        assert!(row["record"]["retrieved"].is_array());
        assert_eq!(row["record"]["question_id"], records[index]["question_id"]);
        let result: QuestionResult = serde_json::from_str(line).expect("legacy QuestionResult");
        let expected: QuestionResult = serde_json::from_value(records[index].clone()).unwrap();
        assert_eq!(
            serde_json::to_value(result).unwrap(),
            serde_json::to_value(expected).unwrap()
        );
    }

    let (output, events) = online_run(
        &sandbox,
        Scenario::Normal,
        "live-replay",
        &["--target", "replay:spaces.json", "--repetitions", "2"],
    );
    assert_success(&output);
    report_files(&sandbox, "live-replay");
    let mut replay = progress_rows(&sandbox, "live-replay").expect("read replay streams");
    assert_eq!(replay.len(), 2);
    replay.sort_by_key(|rows| rows[0]["repetition"].as_u64().unwrap());
    let ids = [
        assert_inventory(&replay[0], 1, 2),
        assert_inventory(&replay[1], 2, 2),
    ];
    assert_ne!(ids[0], ids[1]);
    for rows in replay {
        assert!(rows.iter().all(|row| row["state"] != "ingesting"));
        assert_eq!(
            rows.iter()
                .filter(|row| row["state"] == "completed")
                .count(),
            2
        );
    }
    let reads = benchmark_events(&events);
    assert_eq!(reads.len(), 4);
    assert!(reads
        .iter()
        .all(|event| event.opcode() == Opcode::RecallReq));

    #[cfg(target_os = "macos")]
    measure_local_progress(&sandbox, detailed["read"].clone());
}

#[test]
fn live_progress_follows_the_measured_arm_and_the_report_waits_for_every_arm() {
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let reports = "live-control-arms";
    let (peer, gate) = Peer::start_with_recall_gate(Scenario::OracleArm, Q1_ORACLE_CUE);
    let metrics = peer.diagnostic_metrics(QUIET_METRICS);
    let mut command = sandbox.base_command();
    command
        .args(["run", "dmr"])
        .env("BRAIN_EVAL_BRAIN_ENDPOINT", peer.endpoint().to_string())
        .env("BRAIN_EVAL_BRAIN_NAMESPACE", "acme")
        .env("BRAIN_EVAL_BRAIN_SERVICE_SPACE", SERVICE_SPACE)
        .env(
            "BRAIN_EVAL_BRAIN_DATA_TOKEN_ENV",
            "BRAIN_EVAL_FIXTURE_TOKEN",
        )
        .env("BRAIN_EVAL_FIXTURE_TOKEN", TOKEN)
        .env("BRAIN_EVAL_DATA_DIR", "datasets")
        .env("BRAIN_EVAL_OUTPUT_DIR", reports)
        .env("BRAIN_EVAL_RUN_ARMS", "none,oracle")
        .env("BRAIN_EVAL_SCHEDULER_FALLBACK", "2")
        .env("BRAIN_EVAL_SCORING_MODE", "retrieval")
        .env("BRAIN_EVAL_REPEAT_COUNT", "1")
        .env("BRAIN_EVAL_TRACE", "none")
        .env("BRAIN_EVAL_BRAIN_METRICS_URL", metrics.url());
    let mut released = false;
    let output = execute_observed(
        &mut command,
        Duration::from_secs(20),
        Some(&mut || {
            if !released {
                released = gate.release_if_entered(|| {
                    let streams = progress_rows(&sandbox, reports)?;
                    let [rows] = streams.as_slice() else {
                        return Err("expected one progress stream at q1 oracle gate".to_owned());
                    };
                    // The measured arm runs first and its terminal is the
                    // question's progress; a control arm still reading
                    // holds only the report.
                    let q1 = rows
                        .iter()
                        .rfind(|row| row["index"] == 0)
                        .ok_or("q1 has no progress at the oracle gate")?;
                    if q1["event"] != "terminal" || q1["arm"] != "measured" {
                        return Err(format!(
                            "expected q1's measured terminal at the oracle gate, got {q1}"
                        ));
                    }
                    let published = report_files(&sandbox, reports)
                        .iter()
                        .any(|path| path.to_string_lossy().ends_with(".run.json"));
                    if published {
                        return Err("report published while the oracle arm was reading".into());
                    }
                    Ok(())
                })?;
            }
            Ok(())
        }),
    );
    assert!(
        released,
        "child exited before q1 entered the oracle recall gate: {}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_success(&output);
    peer.finish();
    assert_redacted(&output.stdout);
    assert_redacted(&output.stderr);

    let streams = progress_rows(&sandbox, reports).expect("published progress");
    let [rows] = streams.as_slice() else {
        panic!("expected one progress stream");
    };
    assert_inventory(rows, 1, 1);
    assert_eq!(rows[0]["progress_arm"], "measured");
    assert_progress_console(&output, rows);
    let mut terminals: Vec<_> = rows
        .iter()
        .filter(|row| row["event"] == "terminal")
        .collect();
    terminals.sort_by_key(|row| row["index"].as_u64().expect("terminal index"));
    let [q1, q2] = terminals.as_slice() else {
        panic!("expected one terminal per selected question");
    };
    assert_eq!(q1["index"], 0);
    assert_eq!(q2["index"], 1);
    assert_eq!(q1["state"], "completed");
    assert_eq!(q1["arm"], "measured");
    let record = &q1["record"];
    let decoded: QuestionRecord =
        serde_json::from_value(record.clone()).expect("full q1 question record");
    assert_eq!(
        serde_json::to_value(decoded).expect("serialize q1 record"),
        *record
    );
    assert_eq!(record["question_id"], "q1");
    assert_eq!(record["question"], "Color 1?");
    assert_eq!(record["ground_truth"], "blue");
    assert_eq!(record["verdict"], "not_judged");
    assert_eq!(record["system_answer"], "");
    let retrieved = record["retrieved"].as_array().expect("q1 retrieved list");
    assert!(
        retrieved
            .iter()
            .all(|memory| memory["text"] != Q1_ORACLE_MEMORY),
        "q1 measured terminal contains oracle-only fixture memory"
    );
    assert!(
        retrieved.is_empty(),
        "q1 measured terminal retrieved memories"
    );
    assert_eq!(
        rows.last().expect("final progress row")["counts"],
        serde_json::json!({
            "selected": 2, "pending": 0, "active": 0, "done": 2,
            "completed": 2, "failed": 0, "ingest_failed": 0, "retrieval_failed": 0,
            "graded": 0, "ungraded": 2, "accuracy": null
        })
    );

    let files = report_files(&sandbox, reports);
    let partial = files
        .iter()
        .find(|path| path.to_string_lossy().ends_with(".partial.jsonl"))
        .expect("partial ledger");
    assert_eq!(
        fs::read_to_string(partial)
            .expect("read partial ledger")
            .lines()
            .count(),
        2
    );
    let report = read_json(&partial.with_extension("").with_extension("json"));
    let measured: Vec<_> = report["per_question"]
        .as_array()
        .expect("measured question records")
        .iter()
        .map(|row| row["question_id"].as_str().expect("question id"))
        .collect();
    assert_eq!(measured, ["q1", "q2"]);
    let arms: Vec<_> = report["arms"]
        .as_array()
        .expect("report arms")
        .iter()
        .map(|arm| arm["arm"].as_str().expect("arm name"))
        .collect();
    assert_eq!(arms, ["measured", "none", "oracle"]);
}

fn assert_progress_console(output: &Output, rows: &[Value]) {
    let console: Vec<serde_json::Map<String, Value>> = std::str::from_utf8(&output.stdout)
        .expect("CLI stdout")
        .lines()
        .filter_map(|line| line.strip_prefix("eval progress "))
        .map(|line| serde_json::from_str(line).expect("console progress JSON"))
        .collect();
    assert_eq!(console.len(), rows.len());
    for (mut line, row) in console.into_iter().zip(rows) {
        let mut file = row.as_object().expect("event progress object").clone();
        line.retain(|field, _| !matches!(field.as_str(), "events_path" | "partial_path"));
        file.retain(|field, _| !matches!(field.as_str(), "benchmark" | "record"));
        assert_eq!(line, file, "console progress row {}", row["seq"]);
    }
}

fn assert_success(output: &Output) {
    assert!(
        output.status.success(),
        "child exit {}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(target_os = "macos")]
fn measure_local_progress(sandbox: &Sandbox, mut expected_read: Value) {
    let mut binaries = vec![("candidate", PathBuf::from(env!("CARGO_BIN_EXE_brain-eval")))];
    if let Some(baseline) = std::env::var_os("BRAIN_EVAL_PROGRESS_BASELINE_BIN") {
        let baseline = PathBuf::from(baseline)
            .canonicalize()
            .expect("resolve baseline binary");
        binaries.push(("baseline", baseline));
    }
    remove_question_timing(&mut expected_read);
    for (variant, binary) in binaries {
        let mut table = format!(
            "binary\t{}\nconcurrency\trun\telapsed_s\tquestions_per_s\tpeak_rss_bytes\tevents\n",
            binary.display()
        );
        for concurrency in ["1", "2"] {
            let mut rates = Vec::new();
            let mut max_rss = 0;
            let mut event_total = 0;
            for run in 0..=5 {
                let reports = format!("timed-{variant}-{concurrency}-{run}");
                let mut command = Command::new("/usr/bin/time");
                command
                    .env_clear()
                    .env("PATH", &sandbox.0)
                    .current_dir(&sandbox.0)
                    .arg("-l")
                    .arg(&binary)
                    .args(["run", "dmr"]);
                let (output, _) = online_run_with_command(
                    sandbox,
                    Peer::start_with_recall_delay(Duration::from_millis(100)),
                    &reports,
                    false,
                    &["--concurrency", concurrency],
                    &mut command,
                    None,
                );
                assert_success(&output);
                let (_, mut report) = assert_online_report(sandbox, &reports);
                remove_question_timing(&mut report["read"]);
                assert_eq!(report["read"], expected_read, "{reports} read semantics");
                let streams = progress_rows(sandbox, &reports).expect("timed progress files");
                let events = if variant == "candidate" {
                    let [rows] = streams.as_slice() else {
                        panic!("expected one timed candidate progress stream");
                    };
                    assert_inventory(rows, 1, 1);
                    assert_eq!(rows.last().unwrap()["counts"]["done"], 2);
                    rows.len()
                } else {
                    streams.iter().map(Vec::len).sum()
                };
                let stderr = std::str::from_utf8(&output.stderr).expect("time -l output");
                let elapsed: f64 = stderr
                    .lines()
                    .find_map(|line| {
                        let mut fields = line.split_whitespace();
                        let value = fields.next()?;
                        (fields.next()? == "real").then(|| value.parse().expect("elapsed seconds"))
                    })
                    .expect("time -l real time");
                let rss: u64 = stderr
                    .lines()
                    .find_map(|line| {
                        let (value, label) = line.trim().split_once(char::is_whitespace)?;
                        (label.trim() == "maximum resident set size")
                            .then(|| value.parse().expect("peak RSS bytes"))
                    })
                    .expect("time -l maximum resident set size");
                assert!(elapsed.is_finite() && elapsed > 0.0);
                assert!(rss > 0);
                let rate = 2.0 / elapsed;
                let label = if run == 0 {
                    "warmup".to_owned()
                } else {
                    run.to_string()
                };
                table.push_str(&format!(
                    "{concurrency}\t{label}\t{elapsed}\t{rate:.3}\t{rss}\t{events}\n"
                ));
                if run != 0 {
                    rates.push(rate);
                    max_rss = max_rss.max(rss);
                    event_total += events;
                }
            }
            rates.sort_by(f64::total_cmp);
            table.push_str(&format!(
                "{concurrency}\tmedian/max/total\t\t{:.3}\t{max_rss}\t{event_total}\n",
                rates[2]
            ));
        }
        let destination = sandbox.0.with_extension(format!("{variant}.timings.tsv"));
        let staged = sandbox.0.join("measurement.tsv");
        fs::write(&staged, table).expect("stage local timing data");
        fs::rename(staged, &destination).expect("publish local timing data");
        println!("local CLI timing data: {}", destination.display());
    }
}

#[cfg(target_os = "macos")]
fn remove_question_timing(read: &mut Value) {
    for row in read["per_question"]
        .as_array_mut()
        .expect("reported questions")
    {
        let row = row.as_object_mut().expect("question record");
        row.remove("write_latency_ms");
        row.remove("read_latency_ms");
    }
}

const QUIET_METRICS: &str = concat!(
    "brain_worker_pending_work{worker=\"extractor\"} 0\n",
    "brain_extractor_items_written_total{item_kind=\"entity\"} 11\n",
);

#[test]
fn delegated_question_error_limit_stops_before_the_next_question() {
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let (output, events) = online_run(
        &sandbox,
        Scenario::EncodeRefused,
        "reports",
        &["--question-error-limit", "1"],
    );
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("stopped after 1 question errors"));
    assert!(!events
        .iter()
        .any(|event| event.opcode() == Opcode::RecallReq));
    let streams = progress_rows(&sandbox, "reports").unwrap();
    assert_eq!(
        streams
            .iter()
            .flatten()
            .filter(|row| row["event"] == "terminal")
            .count(),
        1
    );
}

#[test]
fn online_ack_repetition_carries_corpus_wait_identity() {
    for write_trace in [false, true] {
        let scenario = Scenario::AckWithoutPending;
        let wait = WaitMode::Ack;
        let wait_id = "ack";
        let exit_code = 0;
        let verdict = "queues_empty";
        let sandbox = Sandbox::new();
        write_online_dataset(&sandbox);
        let (output, events) = online_run_with_peer(
            &sandbox,
            Peer::start(scenario),
            "reports",
            write_trace,
            &["--record", "spaces.json", "--repetitions", "2"],
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(exit_code),
            "{wait_id}/{verdict}: {stderr}"
        );
        let (summary, detailed) = assert_online_report(&sandbox, "reports");
        let manifest = read_json(&sandbox.0.join("spaces.json"));
        assert_eq!(summary["stability"]["scope"], "read");
        assert_eq!(summary["stability"]["repetitions"], 2);
        assert_eq!(summary["meta"]["ingest_wait"], wait_id);
        assert_eq!(detailed["run"]["ingest_wait"], wait_id);
        assert_eq!(summary["comparability"]["ingest_wait"], wait_id);
        assert_eq!(
            summary["comparability"]["verdict"]
                .as_str()
                .expect("comparison verdict")
                .contains(ProtocolBlockReason::UnderivedIngest.description()),
            wait == WaitMode::Ack,
        );
        assert_eq!(summary["drain"]["verdict"], verdict);
        assert_eq!(summary["drain"]["flushed"], true);
        assert_eq!(summary["drain"], detailed["write"]["drain"]);
        assert_eq!(summary["drain"], manifest["ingest_drain"]);

        let selectors = ["c1", "c2"].map(|conversation| {
            manifest["delegated_identity"]["selectors"][conversation]
                .as_str()
                .expect("persisted selector")
        });
        assert_ne!(selectors[0], selectors[1]);
        // The recording pass writes and reads both conversations, pipelined:
        // a conversation reads once its own write is acknowledged, while the
        // other may still be writing. The replaying pass then reads both again.
        let ops = benchmark_events(&events);
        assert_eq!(ops.len(), 6, "{ops:?}");
        let (recording, replaying) = ops.split_at(4);
        assert_eq!(recording[0].opcode(), Opcode::EncodeReq);
        let (writes, recording_reads): (Vec<_>, Vec<_>) = recording
            .iter()
            .copied()
            .partition(|event| event.opcode() == Opcode::EncodeReq);
        assert_eq!(writes.len(), 2, "{ops:?}");
        assert!(writes
            .iter()
            .all(|event| event.accepted_write() && event.wait() == Some(wait)));
        assert_selector_pair(&writes, selectors);
        assert!(recording_reads
            .iter()
            .chain(replaying)
            .all(|event| event.opcode() == Opcode::RecallReq));
        assert_selector_pair(&recording_reads, selectors);
        assert_selector_pair(replaying, selectors);
        for (index, read) in recording.iter().enumerate() {
            if read.opcode() == Opcode::RecallReq {
                assert!(
                    recording[..index].iter().any(|event| {
                        event.opcode() == Opcode::EncodeReq
                            && event.identity().space == read.identity().space
                    }),
                    "a conversation is read before its write is acknowledged: {ops:?}"
                );
            }
        }
    }
}

#[test]
fn a_run_whose_space_never_settles_fails_naming_the_stall_instead_of_reading() {
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let started = std::time::Instant::now();
    let (output, events) = online_run_with_peer(
        &sandbox,
        Peer::start(Scenario::SettlementDeadline),
        "reports",
        false,
        &["--limit", "1", "--ingest-stall-secs=1"],
    );
    assert!(started.elapsed() < Duration::from_secs(60));
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(
            "conversation c1 settlement failed: settlement stalled: Brain neither acknowledged \
             nor settled any write of the run for 1 s"
        ),
        "{stderr}"
    );
    assert!(
        stderr.contains(&format!(
            "space settled through lsn 0 of {WRITE_LSN} accepted"
        )),
        "{stderr}"
    );
    assert!(!events
        .iter()
        .any(|event| event.opcode() == Opcode::RecallReq));
}

#[test]
fn read_only_replay_keeps_its_settlement_target() {
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let (fresh, _) = online_run(
        &sandbox,
        Scenario::Normal,
        "fresh",
        &["--record", "spaces.json", "--limit", "1"],
    );
    assert_success(&fresh);

    let (replayed, events) = online_run(
        &sandbox,
        Scenario::ReplayWatermarkAdvances,
        "replayed",
        &["--target", "replay:spaces.json", "--limit", "1"],
    );
    assert_success(&replayed);
    let operations: Vec<_> = events
        .iter()
        .filter(|event| {
            matches!(
                event.opcode(),
                Opcode::SpaceStatusReq | Opcode::EncodeReq | Opcode::RecallReq
            )
        })
        .map(|event| (event.opcode(), event.settled_through_lsn()))
        .collect();
    assert_eq!(
        operations,
        [
            (Opcode::SpaceStatusReq, Some(0)),
            (Opcode::SpaceStatusReq, Some(WRITE_LSN)),
            (Opcode::RecallReq, None),
        ]
    );
    assert!(report_files(&sandbox, "replayed")
        .iter()
        .any(|file| file.to_string_lossy().ends_with(".run.json")));
}

#[tokio::test]
async fn runner_waits_for_space_settlement_before_first_question() {
    use brain_db_sdk::wire::types::{AuthOkPayload, LifecycleFailureCause, LifecycleStage};
    use brain_eval::client::{
        harness::{CheckedService, HarnessOptions, IngestPolicy, IngestWindow, SettlementError},
        turn::TurnRecord,
        Secret,
    };

    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let peer = Peer::start(Scenario::PendingThenSettled);
    let metrics = peer.metrics(QUIET_METRICS, Some(1));
    let (output, events) = online_run_with_peer(
        &sandbox,
        peer,
        "reports",
        false,
        &["--limit", "1", "--metrics-url", &metrics.url()],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let write = events
        .iter()
        .find(|event| event.accepted_write())
        .expect("accepted write");
    let conversation: Vec<_> = events
        .iter()
        .filter(|event| {
            matches!(
                event.opcode(),
                Opcode::EncodeReq | Opcode::SpaceStatusReq | Opcode::RecallReq
            )
        })
        .collect();
    assert!(conversation.iter().all(|event| {
        event.identity().namespace == write.identity().namespace
            && event.identity().space == write.identity().space
    }));
    assert_eq!(
        conversation
            .iter()
            .map(|event| (event.opcode(), event.settled_through_lsn()))
            .collect::<Vec<_>>(),
        [
            (Opcode::EncodeReq, None),
            (Opcode::SpaceStatusReq, Some(0)),
            (Opcode::SpaceStatusReq, Some(0)),
            (Opcode::SpaceStatusReq, Some(WRITE_LSN)),
            (Opcode::RecallReq, None),
        ],
        "question must follow settlement through the accepted write",
    );
    metrics.finish();

    {
        let scenario = Scenario::SettlementDenied;
        let cause = "fixture refusal";
        let sandbox = Sandbox::new();
        write_online_dataset(&sandbox);
        let (output, events) = online_run_with_peer(
            &sandbox,
            Peer::start(scenario),
            "reports",
            true,
            &["--limit", "1", "--record", "spaces.json"],
        );
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("conversation c1 settlement failed"),
            "{stderr}"
        );
        assert!(stderr.contains(cause), "{stderr}");
        let write = events
            .iter()
            .find(|event| event.accepted_write())
            .expect("accepted write");
        let polls: Vec<_> = events
            .iter()
            .filter(|event| event.opcode() == Opcode::SpaceStatusReq)
            .collect();
        assert_eq!(polls.len(), 1);
        assert_eq!(polls[0].identity().namespace, write.identity().namespace);
        assert_eq!(polls[0].identity().space, write.identity().space);
        assert!(!events
            .iter()
            .any(|event| event.opcode() == Opcode::RecallReq));
        assert!(!sandbox.0.join("spaces.json").exists());
        assert!(report_files(&sandbox, "reports").iter().all(|file| file
            .extension()
            .is_some_and(|extension| extension == "jsonl")));
    }

    for (scenario, cause) in [
        (
            Scenario::FailedPendingAck,
            LifecycleFailureCause::RetryExhausted,
        ),
        (
            Scenario::FailedAckWithoutPending,
            LifecycleFailureCause::PermanentProviderFailure,
        ),
    ] {
        let sandbox = Sandbox::new();
        write_online_dataset(&sandbox);
        let (output, events) = online_run_with_peer(
            &sandbox,
            Peer::start(scenario),
            "reports",
            true,
            &["--limit", "1"],
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        if matches!(scenario, Scenario::FailedPendingAck) {
            assert_eq!(output.status.code(), Some(1), "{stderr}");
            assert!(
                stderr.contains("the write pipeline did not settle"),
                "{stderr}"
            );
        } else {
            assert!(output.status.success(), "{stderr}");
        }
        let first_question = events
            .iter()
            .position(|event| event.opcode() == Opcode::RecallReq)
            .expect("question after terminal failure");
        // A terminal failure settles its write: the wait ends at the first
        // snapshot with no pending work, which reports the failure.
        assert!(
            events[..first_question]
                .iter()
                .filter(|event| event.opcode() == Opcode::SpaceStatusReq)
                .count()
                >= if matches!(scenario, Scenario::FailedPendingAck) {
                    3
                } else {
                    1
                }
        );
        let sidecar = report_files(&sandbox, "reports")
            .into_iter()
            .find(|file| file.to_string_lossy().ends_with(".run.json"))
            .expect("published run sidecar");
        let report = read_json(&sidecar);
        let context = &report["read"]["per_question"][0]["write_settlement"];
        assert_eq!(context["failed_writes"], 1);
        assert_eq!(
            context["first_failure"]["stage"],
            serde_json::json!(LifecycleStage::Extraction)
        );
        assert_eq!(context["first_failure"]["cause"], serde_json::json!(cause));
        assert_eq!(context["first_failure"]["write_lsn"], WRITE_LSN);
    }

    let peer = Peer::start(Scenario::SettlementDeadline);
    let stall_window = Duration::from_millis(125);
    let principal: AuthOkPayload = brain_db_sdk::wire::cbor::from_cbor_bytes(include_bytes!(
        "../../../brain-sdk/conformance/corpus/resp_auth_ok_act_as.bin"
    ))
    .expect("decode fixture principal");
    let service = CheckedService::connect(
        peer.endpoint(),
        "acme".into(),
        principal.space_id,
        Secret::new(TOKEN),
        false,
    )
    .await
    .expect("connect fixture service")
    .with_harness_options(
        HarnessOptions::new(false, false).with_ingest_policy(IngestPolicy::new(
            IngestWindow::configured(std::num::NonZeroUsize::MIN),
            stall_window,
        )),
    );
    let harness = service
        .connect_conversation("fixture:deadline".into())
        .await
        .expect("connect deadline space");
    harness.create_space().await.expect("create deadline space");
    let ingest = harness
        .ingest(&[TurnRecord {
            session_id: 0,
            role: "user".into(),
            content: Q1_ORACLE_CUE.into(),
            source_context: None,
        }])
        .await
        .expect("accept deadline fixture write");
    let target = ingest.memory_lifecycles[0].lsn;
    assert_eq!(target, WRITE_LSN);
    let started = std::time::Instant::now();
    let stall = match harness.await_settlement(Some(target)).await {
        Err(SettlementError::Stalled(stall)) => stall.to_string(),
        other => panic!("expected a stall, got {other:?}"),
    };
    assert!(started.elapsed() >= stall_window);
    assert!(
        stall.contains(&format!(
            "waiting for the space to settle through lsn {WRITE_LSN}; space settled through lsn 0 of {WRITE_LSN} accepted"
        )),
        "{stall}"
    );
    harness.close().await.expect("close deadline space");
    let events = peer.finish();
    assert!(events
        .iter()
        .any(|event| event.settled_through_lsn() == Some(0)));
    assert!(!events
        .iter()
        .any(|event| event.opcode() == Opcode::RecallReq));
}

/// Preconfigure a running staging Brain server with a dedicated Eval namespace.
/// Set BRAIN_EVAL_BRAIN_ENDPOINT (IP:port), BRAIN_EVAL_BRAIN_NAMESPACE, and
/// BRAIN_EVAL_BRAIN_SERVICE_SPACE (the service token principal's non-nil UUID).
/// Set BRAIN_EVAL_BRAIN_DATA_TOKEN_ENV to BRAIN_EVAL_SMOKE_DATA_TOKEN and export
/// the latter with that principal's token. The principal needs ACT_AS scoped
/// to the Eval namespace, ENCODE and RECALL, with admin disabled.
/// The fixture uses one user turn in the DMR row format.
#[test]
#[ignore = "requires a provisioned staging Brain server and BRAIN_EVAL_BRAIN_* connection variables"]
fn independent_server_smoke() {
    let names = [
        "BRAIN_EVAL_BRAIN_ENDPOINT",
        "BRAIN_EVAL_BRAIN_NAMESPACE",
        "BRAIN_EVAL_BRAIN_SERVICE_SPACE",
        "BRAIN_EVAL_BRAIN_DATA_TOKEN_ENV",
        STAGING_TOKEN_ENV,
    ];
    let connection = names.map(|name| {
        let value = std::env::var_os(name)
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| panic!("staging fixture requires {name}"));
        (name, value)
    });
    assert!(
        connection[3].1.as_os_str() == STAGING_TOKEN_ENV,
        "BRAIN_EVAL_BRAIN_DATA_TOKEN_ENV must name BRAIN_EVAL_SMOKE_DATA_TOKEN"
    );

    let sandbox = Sandbox::new();
    fs::create_dir(sandbox.0.join("dmr")).expect("create smoke dataset directory");
    let row = serde_json::json!({
        "id": "independent-smoke-01",
        "conversation_id": "independent-smoke",
        "question": "What is the fixture's favorite color?",
        "answer": "blue",
        "sessions": [{"turns": [{"role": "user", "content": "My favorite color is blue."}]}]
    });
    fs::write(sandbox.0.join("dmr/dmr.jsonl"), format!("{row}\n"))
        .expect("write one-turn staging dataset");

    let output = execute(
        sandbox.command().envs(connection).args([
            "dmr",
            "--datasets-dir",
            ".",
            "--output-dir",
            "reports",
            "--limit",
            "1",
            "--scoring",
            "retrieval",
        ]),
        Duration::from_secs(120),
    );
    assert!(
        sandbox.operation_log(None).is_empty(),
        "staging run invoked Docker"
    );
    assert_eq!(
        output.status.code(),
        Some(0),
        "staging brain-eval run failed"
    );
    assert!(
        fs::read_dir(sandbox.0.join("reports"))
            .expect("open staging reports")
            .any(|entry| entry
                .expect("read staging report entry")
                .file_name()
                .to_string_lossy()
                .ends_with(".run.json")),
        "staging run did not publish a report"
    );
}

#[test]
fn latency_pass_runs_after_accuracy_at_one_read_permit() {
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let (output, events) = online_run(
        &sandbox,
        Scenario::Normal,
        "reports",
        &["--limit", "all", "--latency-samples", "2"],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let recalls = events
        .iter()
        .filter(|event| event.opcode() == Opcode::RecallReq)
        .collect::<Vec<_>>();
    assert_eq!(recalls.len(), 4);
    let folder = brain_eval::run::RunFolder::find(&sandbox.0.join("runs"), None).unwrap();
    let evidence = read_json(&folder.path().join("latency-1.json"));
    assert_eq!(evidence["concurrency"], 1);
    assert_eq!(evidence["accuracy_read_concurrency"], 2);
    assert_eq!(evidence["samples"][0]["question_id"], "q1");
    assert_eq!(evidence["samples"][1]["question_id"], "q2");
    let accuracy = recalls[..2]
        .iter()
        .map(|event| event.identity().space.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    let serial = recalls[2..]
        .iter()
        .map(|event| event.identity().space.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(accuracy, serial);
    assert_eq!(serial.len(), 2);
}

#[test]
fn resume_reuses_the_ingest_and_completed_question_after_cancel() {
    use brain_eval::run::{Phase, RunFolder};

    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let root = sandbox.0.join("runs");
    let (peer, gate) = Peer::start_with_recall_gate(Scenario::Normal, "Color 2?");
    let mut command = sandbox.command();
    command.env("BRAIN_EVAL_FIXTURE_TOKEN", TOKEN).args([
        "dmr",
        "--endpoint",
        &peer.endpoint().to_string(),
        "--namespace",
        "acme",
        "--service-space",
        SERVICE_SPACE,
        "--data-token-env",
        "BRAIN_EVAL_FIXTURE_TOKEN",
        "--datasets-dir",
        "datasets",
        "--output-dir",
        "reports",
        "--limit",
        "all",
        "--trace",
        "write",
        "--scoring",
        "retrieval",
        "--latency-samples",
        "0",
    ]);
    let mut cancelled = false;
    let mut observe = || {
        if cancelled {
            return Ok(());
        }
        let Ok(folder) = RunFolder::find(&root, None) else {
            return Ok(());
        };
        let events =
            fs::read_to_string(folder.journal_path()).map_err(|error| error.to_string())?;
        if !events.contains("\"event\":\"question_judged\"") {
            return Ok(());
        }
        cancelled = gate.release_if_entered(|| {
            let cancel = execute(
                sandbox
                    .base_command()
                    .arg("cancel")
                    .arg(folder.identity().id().to_string()),
                Duration::from_secs(2),
            );
            assert!(
                cancel.status.success(),
                "{}",
                String::from_utf8_lossy(&cancel.stderr)
            );
            thread::sleep(Duration::from_millis(400));
            Ok(())
        })?;
        Ok(())
    };
    let first = execute_observed(&mut command, Duration::from_secs(15), Some(&mut observe));
    assert!(cancelled);
    assert_eq!(
        first.status.code(),
        Some(130),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let folder = RunFolder::find(&root, None).unwrap();
    assert_eq!(folder.snapshot().unwrap().phase(), Phase::Interrupted);
    let journal = folder.journal_path();
    use std::io::Write as _;
    fs::OpenOptions::new()
        .append(true)
        .open(&journal)
        .unwrap()
        .write_all(b"{\"torn\"")
        .unwrap();
    let resumed = execute(
        sandbox
            .base_command()
            .env("BRAIN_EVAL_FIXTURE_TOKEN", TOKEN)
            .env("BRAIN_EVAL_READ_TOP_K", "0")
            .arg("resume")
            .arg(folder.identity().id().to_string()),
        Duration::from_secs(15),
    );
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    assert_eq!(folder.snapshot().unwrap().phase(), Phase::Completed);
    let (state, tail) = brain_eval::run::replay(&journal).unwrap();
    assert_eq!(state.phase(), Phase::Completed);
    assert_eq!(tail, None);
    assert_eq!(
        read_json(&folder.path().join("report.json"))["per_question"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let events = peer.finish();
    assert_eq!(
        events.iter().filter(|event| event.accepted_write()).count(),
        2
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event.opcode() == Opcode::RecallReq)
            .count(),
        3
    );
}

#[test]
fn resume_retries_a_failed_recall_and_replaces_its_journal_outcome() {
    use brain_eval::run::{Phase, RunFolder, SpaceKey, Unit, UnitState};
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let root = sandbox.0.join("runs");
    let peer = Peer::start(Scenario::FirstRecallRefused);
    let output = execute(
        sandbox
            .command()
            .env("BRAIN_EVAL_FIXTURE_TOKEN", TOKEN)
            .args([
                "dmr",
                "--endpoint",
                &peer.endpoint().to_string(),
                "--namespace",
                "acme",
                "--service-space",
                SERVICE_SPACE,
                "--data-token-env",
                "BRAIN_EVAL_FIXTURE_TOKEN",
                "--datasets-dir",
                "datasets",
                "--output-dir",
                "reports",
                "--limit",
                "1",
                "--trace",
                "write",
                "--scoring",
                "retrieval",
                "--latency-samples",
                "0",
            ]),
        Duration::from_secs(15),
    );
    assert_eq!(output.status.code(), Some(1));
    let folder = RunFolder::find(&root, None).unwrap();
    assert_eq!(folder.snapshot().unwrap().phase(), Phase::Failed);
    let resumed = execute(
        sandbox
            .base_command()
            .env("BRAIN_EVAL_FIXTURE_TOKEN", TOKEN)
            .arg("resume")
            .arg(folder.identity().id().to_string()),
        Duration::from_secs(15),
    );
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let (state, tail) = brain_eval::run::replay(&folder.journal_path()).unwrap();
    let space = SpaceKey::new(std::num::NonZeroUsize::MIN, "c1".into());
    assert_eq!(tail, None);
    assert_eq!(state.phase(), Phase::Completed);
    assert_eq!(state.unit(&space, Unit::Read(0)), Some(UnitState::Done));
    assert_eq!(
        state.unit(&space, Unit::FinishQuestion(0)),
        Some(UnitState::Done)
    );
    assert_eq!(
        read_json(&folder.path().join("report.json"))["per_question"][0]["retrieval_failed"],
        false
    );
    let events = peer.finish();
    assert_eq!(
        events.iter().filter(|event| event.accepted_write()).count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| event.opcode() == Opcode::RecallReq)
            .count(),
        2
    );
}

/// The LoCoMo conversation an existing space is given: turns in ingest
/// order as (dia_id, speaker, text), split across two sessions.
const EXISTING_TURNS: [(&str, &str, &str); 5] = [
    ("D1:1", "Alice", "Alice adopted a grey cat named Pebble."),
    ("D1:2", "Bob", "Bob started learning the cello."),
    ("D1:3", "Alice", "Alice moved to Lisbon in March."),
    ("D1:4", "Bob", "Bob's sister lives in Oslo."),
    ("D2:1", "Alice", "Alice finished her first marathon."),
];

/// Each question's cited evidence, in file order (ids `conv-x-0000`…).
const EXISTING_QUESTIONS: [&[&str]; 5] = [
    &["D1:3"],
    &["D1:1"],
    &["D2:1"],
    &["D1:1", "D1:2"],
    &["D1:4"],
];

const INGESTED_TURNS: usize = 2;

fn write_existing_conversation(sandbox: &Sandbox) {
    let turn = |(dia_id, speaker, text): (&str, &str, &str)| serde_json::json!({"dia_id": dia_id, "speaker": speaker, "text": text});
    let qa: Vec<_> = EXISTING_QUESTIONS
        .iter()
        .enumerate()
        .map(|(index, evidence)| {
            serde_json::json!({
                "question": format!("Fixture question {index}?"),
                "answer": "fixture answer",
                "category": 1,
                "evidence": evidence,
            })
        })
        .collect();
    let rows = serde_json::json!([{
        "sample_id": "conv-x",
        "conversation": {
            "speaker_a": "Alice",
            "speaker_b": "Bob",
            "session_1": EXISTING_TURNS[..4].iter().copied().map(turn).collect::<Vec<_>>(),
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_2": EXISTING_TURNS[4..].iter().copied().map(turn).collect::<Vec<_>>(),
            "session_2_date_time": "9:10 am on 9 May, 2023",
        },
        "qa": qa,
    }]);
    let folder = sandbox.0.join("datasets/locomo");
    fs::create_dir_all(&folder).expect("create LoCoMo fixture directory");
    fs::write(
        folder.join("locomo10.json"),
        serde_json::to_vec(&rows).unwrap(),
    )
    .expect("write LoCoMo fixture");
}

/// The question ids whose cited turns all lie within the first `cap` turns.
fn answerable_within(cap: usize) -> Vec<String> {
    EXISTING_QUESTIONS
        .iter()
        .enumerate()
        .filter(|(_, evidence)| {
            evidence.iter().all(|cited| {
                EXISTING_TURNS
                    .iter()
                    .position(|(dia_id, _, _)| dia_id == cited)
                    .expect("fixture evidence names a fixture turn")
                    < cap
            })
        })
        .map(|(index, _)| format!("conv-x-{index:04}"))
        .collect()
}

/// `run locomo` into `existing:acme/my-agent`, verified by a fake gateway
/// answering `whoami`, ingesting the first [`INGESTED_TURNS`] turns and
/// scoring only the questions they answer.
fn run_existing_space(whoami: Whoami) -> (Sandbox, Output, Vec<Event>, Vec<gateway::Request>) {
    let sandbox = Sandbox::new();
    write_existing_conversation(&sandbox);
    let gateway = Gateway::start(whoami);
    let ingest = format!("turns:{INGESTED_TURNS}");
    let mut command = sandbox.command();
    command.arg("locomo").env(SPACE_KEY_ENV, SPACE_KEY);
    let (output, events) = online_run_with_command(
        &sandbox,
        Peer::start(Scenario::Existing),
        "reports",
        false,
        &[
            "--target",
            "existing:acme/my-agent",
            "--space-key-env",
            SPACE_KEY_ENV,
            "--conversation",
            "conv-x",
            "--ingest",
            &ingest,
            "--answerable",
            "--limit",
            "all",
            "--gateway-url",
            gateway.url(),
        ],
        &mut command,
        None,
    );
    let requests = gateway.finish();
    (sandbox, output, events, requests)
}

fn existing_identity() -> Whoami {
    Whoami::Identity {
        namespace: "acme",
        space: "my-agent",
        space_id: EXISTING_SPACE_ID,
    }
}

fn assert_one_whoami_for_the_named_space(requests: &[gateway::Request]) {
    let [request] = requests else {
        panic!("expected one whoami request, got {}", requests.len());
    };
    assert_eq!(request.line, "GET /v1/whoami HTTP/1.1");
    assert!(
        request.bearer.as_deref() == Some(SPACE_KEY),
        "whoami did not present the space key as a bearer token"
    );
    assert_eq!(request.space.as_deref(), Some("my-agent"));
}

#[test]
fn existing_space_ingests_capped_turns_into_the_verified_selector() {
    let (_sandbox, output, events, requests) = run_existing_space(existing_identity());
    assert_success(&output);
    assert_one_whoami_for_the_named_space(&requests);

    assert!(
        !events
            .iter()
            .any(|event| event.opcode() == Opcode::SpaceCreateReq),
        "an existing space is never created"
    );
    let space_ops: Vec<_> = events
        .iter()
        .filter(|event| {
            matches!(
                event.opcode(),
                Opcode::SpaceStatusReq
                    | Opcode::MemoryListReq
                    | Opcode::EncodeReq
                    | Opcode::RecallReq
            )
        })
        .collect();
    assert!(!space_ops.is_empty());
    for event in &space_ops {
        assert_eq!(event.identity().namespace, "acme");
        assert_eq!(
            event.identity().space,
            EXISTING_SPACE_ID,
            "{:?} left the verified selector",
            event.opcode()
        );
    }
    let first_write = space_ops
        .iter()
        .position(|event| event.opcode() == Opcode::EncodeReq)
        .expect("ingested turns");
    assert!(
        space_ops[..first_write]
            .iter()
            .any(|event| event.opcode() == Opcode::MemoryListReq),
        "the space's memories are counted before the first write"
    );
    let writes: Vec<_> = events
        .iter()
        .filter_map(Event::encode)
        .map(|request| request.text.as_str())
        .collect();
    let expected: Vec<_> = EXISTING_TURNS[..INGESTED_TURNS]
        .iter()
        .map(|(_, _, text)| *text)
        .collect();
    assert_eq!(writes, expected);
    assert!(events
        .iter()
        .filter(|event| event.opcode() == Opcode::EncodeReq)
        .all(Event::accepted_write));
}

#[test]
fn answerable_questions_follow_the_ingested_turns() {
    let (sandbox, output, events, _) = run_existing_space(existing_identity());
    assert_success(&output);
    let expected = answerable_within(INGESTED_TURNS);
    assert_eq!(expected, ["conv-x-0001", "conv-x-0003"]);

    let sidecar = report_files(&sandbox, "reports")
        .into_iter()
        .find(|path| path.to_string_lossy().ends_with(".run.json"))
        .expect("published run sidecar");
    let report = read_json(&sidecar);
    let mut asked: Vec<_> = report["read"]["per_question"]
        .as_array()
        .expect("reported questions")
        .iter()
        .map(|row| row["question_id"].as_str().expect("question id").to_owned())
        .collect();
    asked.sort_unstable();
    assert_eq!(asked, expected);
    assert_eq!(
        events
            .iter()
            .filter(|event| event.opcode() == Opcode::RecallReq)
            .count(),
        expected.len(),
        "a question the ingested turns cannot answer was asked"
    );
}

#[test]
fn existing_space_refuses_a_key_for_another_space() {
    for (whoami, reason) in [
        (
            Whoami::Identity {
                namespace: "other",
                space: "my-agent",
                space_id: EXISTING_SPACE_ID,
            },
            "the space key belongs to namespace 'other', not 'acme'",
        ),
        (
            Whoami::Identity {
                namespace: "acme",
                space: "other-space",
                space_id: EXISTING_SPACE_ID,
            },
            "the space key addresses space 'other-space', not 'my-agent'",
        ),
        (
            Whoami::Status(403),
            "the gateway refused the space key (HTTP 403)",
        ),
    ] {
        let (sandbox, output, events, requests) = run_existing_space(whoami);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{reason}: {stderr}");
        assert!(
            stderr.contains(&format!("target existing:acme/my-agent: {reason}")),
            "expected {reason}: {stderr}"
        );
        assert_one_whoami_for_the_named_space(&requests);
        let opcodes: Vec<_> = events.iter().map(Event::opcode).collect();
        assert!(
            opcodes.iter().all(|opcode| matches!(
                opcode,
                Opcode::Hello | Opcode::Auth | Opcode::GetCapabilitiesReq
            )),
            "{reason}: the refused space was touched: {opcodes:?}"
        );
        assert!(!events.iter().any(Event::accepted_write));
        assert!(report_files(&sandbox, "reports")
            .iter()
            .all(|file| !file.to_string_lossy().ends_with(".run.json")));
    }
}
