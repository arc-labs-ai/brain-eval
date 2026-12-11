use std::fs;
use std::io::ErrorKind;
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use brain_db_sdk::wire::{types::WaitMode, Opcode};
use brain_eval::bench::core::outcome::QuestionResult;
use brain_eval::bench::report::run_report::QuestionRecord;
use serde_json::Value;
use uuid::Uuid;

#[path = "run_contract/peer.rs"]
mod peer;

use peer::{Event, MetricsPeer, MintPeer, Peer, Scenario, Q1_ORACLE_CUE, Q1_ORACLE_MEMORY};

const ADMIN_TOKEN: &str = "private-admin-token-fixture";
const TOKEN: &str = "private-data-token-fixture";
const PROXY_KEY: &str = "private-proxy-key-fixture";
const INVALID_DATASET: &str = "private-invalid-dataset-fixture";
const STAGING_TOKEN_ENV: &str = "BRAIN_EVAL_SMOKE_DATA_TOKEN";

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
                r#"endpoint = "{endpoint}"
namespace = "toml-namespace"
service_space_id = "15a99947-619a-4e8d-b116-0a02e1283ab1"
data_token_env = "BRAIN_EVAL_FIXTURE_TOKEN"
proxy_base_url = "http://{endpoint}/v1"
proxy_key_env = "BRAIN_EVAL_FIXTURE_PROXY_KEY"
dataset = "dmr"
datasets_dir = "missing-datasets"
output_dir = "reports"
max_questions = 8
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

    fn run(&self, args: &[&str]) -> Output {
        self.run_with_proxy_key(args, Some(PROXY_KEY))
    }

    fn run_with_proxy_key(&self, args: &[&str], proxy_key: Option<&str>) -> Output {
        let mut command = self.sandbox.command();
        command
            .args(["--config", "eval.toml"])
            .args(args)
            .env("BRAIN_EVAL_FIXTURE_TOKEN", TOKEN)
            .env("BRAIN_EVAL_NAMESPACE", "env-namespace")
            .env("BRAIN_EVAL_TOP_K", "4");
        if let Some(key) = proxy_key {
            command.env("BRAIN_EVAL_FIXTURE_PROXY_KEY", key);
        }
        let output = execute(&mut command, Duration::from_secs(10));
        assert_eq!(
            self.sandbox.operation_log(Some(&self.listener)),
            Vec::<String>::new()
        );
        for path in ["reports", "eval-reports", "missing-datasets"] {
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

#[test]
fn run_help_describes_the_wire_client() {
    let sandbox = Sandbox::new();
    let output = execute(sandbox.command().arg("--help"), Duration::from_secs(10));
    assert_eq!(output.status.code(), Some(0));
    let help = String::from_utf8_lossy(&output.stdout);
    for label in [
        "--config",
        "--endpoint",
        "--data-token-env",
        "--validate-config",
        "--dry-run",
        "--proxy-base-url",
        "The operator runs Brain",
    ] {
        assert!(help.contains(label), "run help omitted {label}");
    }
    for removed in [
        "--image-tag",
        "--model-volume",
        "--admin-secret",
        "--self-boot",
    ] {
        assert!(!help.contains(removed), "run help advertised {removed}");
    }
    assert!(sandbox.operation_log(None).is_empty());
}

#[test]
fn offline_modes_print_the_redacted_plan_without_connecting_or_loading_datasets() {
    let fixture = OfflineFixture::new();
    for mode in ["--validate-config", "--dry-run"] {
        let output = fixture.run(&[mode, "--top-k", "6", "--retrieval-only"]);
        assert_eq!(output.status.code(), Some(0), "{mode}");
        assert!(output.stderr.is_empty(), "{mode} emitted diagnostics");
        let plan: Value = serde_json::from_slice(&output.stdout).expect("read redacted plan");
        assert_eq!(plan["endpoint"], fixture.endpoint.as_str());
        assert_eq!(plan["namespace"], "env-namespace");
        assert_eq!(plan["max_questions"], 8);
        assert_eq!(plan["top_k"], 6);
        assert_eq!(plan["dataset"], "dmr");
        assert_eq!(plan["datasets_dir"], "missing-datasets");
        assert_eq!(plan["data_token_env"], "BRAIN_EVAL_FIXTURE_TOKEN");
        for slot in ["judge", "synth"] {
            assert_eq!(plan[slot]["key_env"], "BRAIN_EVAL_FIXTURE_PROXY_KEY");
            assert_eq!(plan[slot]["enabled"], false);
        }
    }
}

#[test]
fn scoring_configuration_matches_binary() {
    let fixture = OfflineFixture::new();
    let path = fixture.sandbox.0.join("eval.toml");
    let config = fs::read_to_string(&path).expect("read synthetic TOML");
    fs::write(
        &path,
        config
            .replace("proxy_base_url", "anthropic_base_url")
            .replace("proxy_key_env", "anthropic_key_env"),
    )
    .expect("configure the Anthropic-compatible scoring slot");

    for (slot, field, flag, other) in [
        (
            "judge",
            "judge_model",
            "--judge-model=claude-sonnet-4-6",
            "synth",
        ),
        (
            "synth",
            "synth_model",
            "--synth-model=claude-sonnet-4-6",
            "judge",
        ),
    ] {
        for mode in ["--validate-config", "--dry-run"] {
            let output = fixture.run_with_proxy_key(&[mode, flag, "--retrieval-only"], None);
            assert_eq!(output.status.code(), Some(0));
            assert!(output.stderr.is_empty());
            let plan: Value = serde_json::from_slice(&output.stdout).expect("read retrieval plan");
            assert_eq!(plan[slot]["enabled"], false);
            assert_eq!(plan[other]["enabled"], false);
        }

        if cfg!(feature = "live-llm") {
            for mode in ["--validate-config", "--dry-run"] {
                let output = fixture.run(&[mode, flag]);
                assert_eq!(output.status.code(), Some(0));
                assert!(output.stderr.is_empty());
                let plan: Value =
                    serde_json::from_slice(&output.stdout).expect("read scoring plan");
                assert_eq!(plan[slot]["provider"], "anthropic");
                assert_eq!(
                    plan[slot]["base_url"],
                    format!("http://{}/v1", fixture.endpoint)
                );
                assert_eq!(plan[slot]["enabled"], true);
                assert_eq!(plan[other]["enabled"], false);
            }
        } else {
            for mode in [None, Some("--validate-config"), Some("--dry-run")] {
                let args: Vec<_> = mode.into_iter().chain([flag]).collect();
                let output = fixture.run_with_proxy_key(&args, None);
                assert_eq!(output.status.code(), Some(2), "{field} in {mode:?}");
                assert!(output.stdout.is_empty());
                assert_eq!(
                    String::from_utf8_lossy(&output.stderr).trim(),
                    format!("error: {field} requires the live-llm build feature\nSee brain-eval run --help.")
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
        for mode in ["--validate-config", "--dry-run"] {
            let output = fixture.run(&[mode, "--retrieval-only"]);
            assert_eq!(output.status.code(), Some(status), "{mode} at {size} bytes");
            if status == 0 {
                assert!(output.stderr.is_empty());
                let plan: Value =
                    serde_json::from_slice(&output.stdout).expect("read redacted plan");
                assert_eq!(plan["dataset"], "dmr");
            } else {
                assert!(output.stdout.is_empty());
                assert_eq!(
                    String::from_utf8_lossy(&output.stderr).trim(),
                    "error: config exceeds the 1 MiB size limit\nSee brain-eval run --help."
                );
            }
        }
    }
}

#[test]
fn invalid_preflight_refuses_before_connecting() {
    let fixture = OfflineFixture::new();
    for (args, field) in [
        (["--dataset", INVALID_DATASET], "dataset"),
        (
            ["--data-token-env", "BRAIN_EVAL_MISSING_TOKEN"],
            "data_token_env",
        ),
    ] {
        let output = fixture.run(&args);
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
        let diagnostic = String::from_utf8_lossy(&output.stderr);
        assert!(
            diagnostic.contains(&format!("error: {field} ")),
            "missing {field} diagnostic"
        );
    }
}

fn assert_redacted(bytes: &[u8]) {
    let text = String::from_utf8_lossy(bytes);
    for marker in [TOKEN, ADMIN_TOKEN, PROXY_KEY, INVALID_DATASET] {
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
        .args([
            "dmr",
            "--endpoint",
            &peer.endpoint().to_string(),
            "--namespace",
            "acme",
            "--service-space-id",
            "22222222-2222-2222-2222-222222222222",
            "--data-token-env",
            "BRAIN_EVAL_FIXTURE_TOKEN",
            "--datasets-dir",
            "datasets",
            "--output-dir",
            reports,
            "--retrieval-only",
            if write_trace {
                "--write-trace=true"
            } else {
                "--write-trace=false"
            },
            "--stage-subscribe=false",
        ])
        .args(extra);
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
            &["--require-namespace-schema"],
            &[Hello, Auth, GetCapabilitiesReq, SchemaGetReq],
            "Brain namespace has no active schema; provision one",
        ),
        (
            Scenario::Normal,
            true,
            &["--question-ids", "q-missing"],
            &[Hello, Auth, GetCapabilitiesReq],
            "question ID \"q-missing\" was not found",
        ),
        (
            Scenario::CredentialMissing,
            true,
            &["--max-questions", "1"],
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
        let args = ["--persist-spaces", "spaces.json"]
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

fn benchmark_events(events: &[Event]) -> Vec<&Event> {
    assert_eq!(
        events.iter().take(3).map(Event::opcode).collect::<Vec<_>>(),
        [Opcode::Hello, Opcode::Auth, Opcode::GetCapabilitiesReq]
    );
    assert!(events[2].identity().space.starts_with("eval-preflight:"));
    events[3..]
        .iter()
        .filter(|event| !matches!(event.opcode(), Opcode::Hello | Opcode::Auth))
        .collect()
}

fn fresh_benchmark_events(events: &[Event]) -> Vec<&Event> {
    let mut created = std::collections::BTreeSet::new();
    benchmark_events(events)
        .into_iter()
        .filter(|event| match event.opcode() {
            Opcode::SpaceCreateReq => {
                assert!(created.insert(event.identity().space.as_str()));
                false
            }
            Opcode::EncodeReq => {
                assert!(created.contains(event.identity().space.as_str()));
                true
            }
            _ => true,
        })
        .collect()
}

#[test]
fn conversation_space_is_created_before_first_encode() {
    for scenario in [Scenario::Normal, Scenario::SpaceAlreadyExists] {
        let sandbox = Sandbox::new();
        write_online_dataset(&sandbox);
        let (output, events) = online_run(&sandbox, scenario, "reports", &["--max-questions", "1"]);
        assert_success(&output);
        let ops = benchmark_events(&events);
        assert_eq!(
            ops.iter().map(|event| event.opcode()).collect::<Vec<_>>(),
            [Opcode::SpaceCreateReq, Opcode::EncodeReq, Opcode::RecallReq]
        );
        assert_eq!(ops[0].identity(), ops[1].identity());
        assert!(ops[1].accepted_write());
    }
}

#[test]
fn space_create_refusal_fails_the_conversation() {
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let (output, events) = online_run(
        &sandbox,
        Scenario::SpaceCreateDenied,
        "reports",
        &["--persist-spaces", "spaces.json"],
    );
    assert_eq!(output.status.code(), Some(1));
    let ops = benchmark_events(&events);
    let [create] = ops.as_slice() else {
        panic!("expected only SPACE_CREATE after preflight: {ops:?}");
    };
    assert_eq!(create.opcode(), Opcode::SpaceCreateReq);
    let selector = &create.identity().space;
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(&format!(
            "SPACE_CREATE failed for space '{selector}' in namespace 'acme': server error [PermissionDenied / Authorization]"
        )),
        "{stderr}"
    );
    assert!(!sandbox.0.join("spaces.json").exists());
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
        &["--persist-spaces", "spaces.json"],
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

    let data_ops = fresh_benchmark_events(&events);
    assert_eq!(
        data_ops
            .iter()
            .map(|event| event.opcode())
            .collect::<Vec<_>>(),
        [
            Opcode::EncodeReq,
            Opcode::EncodeReq,
            Opcode::RecallReq,
            Opcode::RecallReq
        ]
    );
    assert!(data_ops[..2].iter().all(|event| event.accepted_write()));
    assert_selector_pair(&data_ops[..2], selectors);
    assert_selector_pair(&data_ops[2..], selectors);

    for (reports, repetitions) in [("replay", "1"), ("repeat", "2")] {
        let (output, events) = online_run(
            &sandbox,
            Scenario::Normal,
            reports,
            &[
                "--read-only-spaces",
                "spaces.json",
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
        sandbox.command().env("RUST_LOG", "info"),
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
        &["--concurrency", "2", "--persist-spaces", "spaces.json"],
        &mut sandbox.command(),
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
        &["--read-only-spaces", "spaces.json", "--repetitions", "2"],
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
fn live_progress_control_only_waits_for_every_arm() {
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let reports = "live-control-only";
    let (peer, gate) = Peer::start_with_recall_gate(Scenario::Direct, Q1_ORACLE_CUE);
    let mint = MintPeer::start();
    let mut command = sandbox.base_command();
    command
        .args(["dmr", "--endpoint", &peer.endpoint().to_string()])
        .env("BRAIN_EVAL_ADMIN_PORT", mint.port().to_string())
        .env("BRAIN_EVAL_ADMIN_SECRET", ADMIN_TOKEN)
        .env("BRAIN_EVAL_NAMESPACE", "acme")
        .env("BRAIN_EVAL_DATASETS_DIR", "datasets")
        .env("BRAIN_EVAL_OUTPUT_DIR", reports)
        .env("BRAIN_EVAL_ARMS", "none,oracle")
        .env("BRAIN_EVAL_CONCURRENCY", "2")
        .env("BRAIN_EVAL_RETRIEVAL_ONLY", "1")
        .env("BRAIN_EVAL_REPETITIONS", "1")
        .env("BRAIN_EVAL_STAGE_SUBSCRIBE", "0")
        .env("BRAIN_EVAL_WRITE_TRACE", "0")
        .env("BRAIN_EVAL_INGEST_WAIT", "ack")
        .env("BRAIN_EVAL_NO_DRAIN", "1");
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
                    let mut last_state = None;
                    for row in rows.iter().filter(|row| row["index"] == 0) {
                        if row["event"] == "terminal" {
                            return Err("q1 terminal before gate release".to_owned());
                        }
                        last_state = row["state"].as_str();
                    }
                    if last_state != Some("reading") {
                        return Err(format!(
                            "expected q1 reading at oracle gate, got {last_state:?}"
                        ));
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
    assert_eq!(rows[0]["progress_arm"], "none");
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
    assert_eq!(q1["arm"], "none");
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
        "q1 none terminal contains oracle-only fixture memory"
    );
    assert!(retrieved.is_empty(), "q1 none terminal retrieved memories");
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
    assert!(fs::read(partial).expect("read partial ledger").is_empty());
    let report = read_json(&partial.with_extension("").with_extension("json"));
    assert_eq!(report["per_question"], serde_json::json!([]));
    let arms: Vec<_> = report["arms"]
        .as_array()
        .expect("report arms")
        .iter()
        .map(|arm| arm["arm"].as_str().expect("arm name"))
        .collect();
    assert_eq!(arms, ["none", "oracle"]);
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
                    .arg("run");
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
    "brain_worker_pending_work{worker=\"auto_edge\"} 0\n",
    "brain_worker_pending_work{worker=\"temporal_edge\"} 0\n",
    "brain_worker_pending_work{worker=\"causal_edge\"} 0\n",
    "brain_worker_pending_work{worker=\"space_link\"} 0\n",
    "brain_extractor_items_written_total{item_kind=\"entity\"} 11\n",
    "brain_statement_embed_rows_embedded_total 0\n",
);
const PENDING_METRICS: &str = concat!(
    "brain_worker_pending_work{worker=\"extractor\"} 3\n",
    "brain_worker_pending_work{worker=\"auto_edge\"} 0\n",
    "brain_worker_pending_work{worker=\"temporal_edge\"} 0\n",
    "brain_worker_pending_work{worker=\"causal_edge\"} 0\n",
    "brain_worker_pending_work{worker=\"space_link\"} 0\n",
);
const MISSING_WORKER_METRICS: &str = "brain_worker_pending_work{worker=\"extractor\"} 0\n";
const EXTRACTION_ONLY_METRICS: &str =
    "brain_extractor_tier_runs_total{tier=\"llm\",status=\"ran\"} 7\n";

fn run_with_metrics(sandbox: &Sandbox, body: &'static str, exit_code: i32) -> (Value, Value) {
    let peer = Peer::start(Scenario::WriteEvidence(WaitMode::Ack));
    let metrics = peer.metrics(body);
    let (summary, detailed, _) = run_with_metrics_peer(sandbox, peer, metrics, exit_code);
    (summary, detailed)
}

fn run_with_metrics_peer(
    sandbox: &Sandbox,
    peer: Peer,
    metrics: MetricsPeer,
    exit_code: i32,
) -> (Value, Value, usize) {
    write_online_dataset(sandbox);
    let (output, events) = online_run_with_peer(
        sandbox,
        peer,
        "reports",
        false,
        &[
            "--metrics-url",
            &metrics.url(),
            "--persist-spaces",
            "spaces.json",
        ],
    );
    let scrapes = metrics.finish();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(exit_code), "fresh run: {stderr}");
    if exit_code != 0 {
        assert!(
            stderr.contains("the write pipeline did not settle; see the report"),
            "{stderr}"
        );
    }
    let ops = fresh_benchmark_events(&events);
    assert_eq!(
        ops.iter().map(|event| event.opcode()).collect::<Vec<_>>(),
        [
            Opcode::EncodeReq,
            Opcode::EncodeReq,
            Opcode::RecallReq,
            Opcode::RecallReq
        ]
    );
    assert!(ops[..2]
        .iter()
        .all(|event| event.accepted_write() && event.wait() == Some(WaitMode::Ack)));

    let (summary, detailed) = assert_online_report(sandbox, "reports");
    let manifest = read_json(&sandbox.0.join("spaces.json"));
    let selectors = ["c1", "c2"].map(|conversation| {
        manifest["delegated_identity"]["selectors"][conversation]
            .as_str()
            .expect("persisted selector")
    });
    assert_ne!(selectors[0], selectors[1]);
    assert_selector_pair(&ops[..2], selectors);
    assert_selector_pair(&ops[2..], selectors);
    assert_eq!(summary["drain"], detailed["write"]["drain"]);
    assert_eq!(summary["drain"], manifest["ingest_drain"]);
    (summary, detailed, scrapes)
}

fn assert_unsettled_drain(drain: &Value, verdict: &str) {
    assert_eq!(drain["verdict"], verdict);
    assert_eq!(drain["flushed"], false);
    assert!(drain["extractor_items_written"].is_null());
    assert!(drain["statement_rows_embedded"].is_null());
}

#[test]
fn online_ack_repetition_carries_corpus_wait_identity() {
    for (scenario, exit_code, verdict) in [
        (Scenario::AckWithoutPending, 0, "unobserved"),
        (
            Scenario::WriteEvidence(WaitMode::Ack),
            1,
            "declared_stages_unconfirmed_at_read",
        ),
    ] {
        let sandbox = Sandbox::new();
        write_online_dataset(&sandbox);
        let (output, events) = online_run_with_peer(
            &sandbox,
            Peer::start(scenario),
            "reports",
            false,
            &["--persist-spaces", "spaces.json", "--repetitions", "2"],
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(exit_code), "{verdict}: {stderr}");
        if exit_code != 0 {
            assert!(
                stderr.contains("the write pipeline did not settle; see the report"),
                "{stderr}"
            );
        }

        let (summary, detailed) = assert_online_report(&sandbox, "reports");
        let manifest = read_json(&sandbox.0.join("spaces.json"));
        assert_eq!(summary["stability"]["scope"], "read");
        assert_eq!(summary["stability"]["repetitions"], 2);
        assert_eq!(summary["meta"]["ingest_wait"], "ack");
        assert_eq!(detailed["run"]["ingest_wait"], "ack");
        assert_eq!(summary["comparability"]["ingest_wait"], "ack");
        assert_unsettled_drain(&summary["drain"], verdict);
        assert_eq!(summary["drain"], detailed["write"]["drain"]);
        assert_eq!(summary["drain"], manifest["ingest_drain"]);

        let selectors = ["c1", "c2"].map(|conversation| {
            manifest["delegated_identity"]["selectors"][conversation]
                .as_str()
                .expect("persisted selector")
        });
        assert_ne!(selectors[0], selectors[1]);
        let ops = fresh_benchmark_events(&events);
        assert_eq!(
            ops.iter().map(|event| event.opcode()).collect::<Vec<_>>(),
            [
                Opcode::EncodeReq,
                Opcode::EncodeReq,
                Opcode::RecallReq,
                Opcode::RecallReq,
                Opcode::RecallReq,
                Opcode::RecallReq,
            ]
        );
        assert!(ops[..2]
            .iter()
            .all(|event| event.accepted_write() && event.wait() == Some(WaitMode::Ack)));
        for pass in ops.as_chunks::<2>().0 {
            assert_selector_pair(pass, selectors);
        }
    }
}

#[test]
fn online_derived_write_trace_is_refused_before_connecting() {
    let sandbox = Sandbox::new();
    write_online_dataset(&sandbox);
    let (output, events) = online_run_with_peer(
        &sandbox,
        Peer::start(Scenario::Normal),
        "reports",
        true,
        &[],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("write_trace"), "{stderr}");
    assert!(
        stderr.contains("Derived ENCODE is unavailable on exact space storage"),
        "{stderr}"
    );
    assert!(events.is_empty(), "refused run sent Brain protocol events");
}

#[test]
fn reads_start_only_after_the_drain_barrier() {
    const PENDING_SCRAPES: usize = 3;
    let peer = Peer::start(Scenario::AckWithoutPending);
    let metrics = peer.metrics_sequence(PENDING_METRICS, PENDING_SCRAPES, QUIET_METRICS);
    let (summary, _, scrapes) = run_with_metrics_peer(&Sandbox::new(), peer, metrics, 0);
    assert!(scrapes > PENDING_SCRAPES);
    assert_eq!(summary["drain"]["verdict"], "queues_empty");
    assert_eq!(summary["drain"]["flushed"], true);
}

#[test]
fn harness_closes_after_the_barrier() {
    const PENDING_SCRAPES: usize = 3;
    let peer = Peer::start(Scenario::AckWithoutPending);
    let ingest_byes = peer.ingest_byes();
    let metrics = peer.metrics_sequence(PENDING_METRICS, PENDING_SCRAPES, QUIET_METRICS);
    let (_, _, scrapes) = run_with_metrics_peer(&Sandbox::new(), peer, metrics, 0);
    assert!(scrapes > PENDING_SCRAPES);
    assert_eq!(ingest_byes.scrapes_at_bye(), [Some(scrapes); 2]);
}

#[test]
fn unsettled_drain_is_recorded_before_reads() {
    let peer = Peer::start(Scenario::AckWithoutPending);
    let metrics = peer.metrics(MISSING_WORKER_METRICS);
    let sandbox = Sandbox::new();
    let (summary, _, _) = run_with_metrics_peer(&sandbox, peer, metrics, 1);
    assert_unsettled_drain(&summary["drain"], "expected_worker_missing");
    let text_path = report_files(&sandbox, "reports")
        .into_iter()
        .find(|path| path.extension().and_then(|extension| extension.to_str()) == Some("txt"))
        .expect("text report");
    let text = fs::read_to_string(text_path).expect("read text report");
    assert!(text
        .lines()
        .any(|line| line.starts_with("PUBLICATION  : does not meet the publication bar; ")));
}

#[test]
fn online_ack_quiet_metrics_records_observed_settlement() {
    let sandbox = Sandbox::new();
    let (summary, detailed) = run_with_metrics(&sandbox, QUIET_METRICS, 0);
    assert_eq!(summary["meta"]["ingest_wait"], "ack");
    assert_eq!(detailed["run"]["ingest_wait"], "ack");
    assert_eq!(summary["comparability"]["ingest_wait"], "ack");
    assert_eq!(
        summary["meta"]["task_completeness"]["meets_publication_bar"],
        true
    );
    assert_eq!(
        detailed["run"]["task_completeness"]["meets_publication_bar"],
        true
    );
    assert_eq!(summary["drain"]["verdict"], "queues_empty");
    assert_eq!(summary["drain"]["flushed"], true);
    assert_eq!(summary["extraction"]["entities"], 11);
    assert_eq!(summary["extraction"], detailed["write"]["extraction"]);
}

#[test]
fn online_extraction_only_metrics_preserve_observations() {
    let (summary, detailed) = run_with_metrics(&Sandbox::new(), EXTRACTION_ONLY_METRICS, 1);
    assert_unsettled_drain(&summary["drain"], "declared_stages_unconfirmed_at_read");
    assert_eq!(summary["extraction"]["tier_ran_llm"], 7);
    assert_eq!(summary["extraction"], detailed["write"]["extraction"]);
}

/// Preconfigure a running staging Brain server with a dedicated Eval namespace.
/// Set BRAIN_EVAL_ENDPOINT (IP:port), BRAIN_EVAL_NAMESPACE, and
/// BRAIN_EVAL_SERVICE_SPACE_ID (the service token principal's non-nil UUID).
/// Set BRAIN_EVAL_DATA_TOKEN_ENV to BRAIN_EVAL_SMOKE_DATA_TOKEN and export the
/// latter with that principal's token. The principal needs ACT_AS scoped to
/// the Eval namespace, ENCODE and RECALL, with admin disabled
/// (src/client/harness/connect.rs:76 and :105).
/// The fixture uses one user turn (DMR row format in src/bench/datasets/dmr.rs:28).
#[test]
#[ignore = "requires a provisioned staging Brain server and BRAIN_EVAL_* connection variables"]
fn independent_server_smoke() {
    let names = [
        "BRAIN_EVAL_ENDPOINT",
        "BRAIN_EVAL_NAMESPACE",
        "BRAIN_EVAL_SERVICE_SPACE_ID",
        "BRAIN_EVAL_DATA_TOKEN_ENV",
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
        "BRAIN_EVAL_DATA_TOKEN_ENV must name BRAIN_EVAL_SMOKE_DATA_TOKEN"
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
            "--max-questions",
            "1",
            "--retrieval-only",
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
