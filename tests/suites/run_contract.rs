use std::fs;
use std::io::ErrorKind;
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use brain_db_sdk::wire::{types::WaitMode, Opcode};
use brain_eval::bench::report::shape::ProtocolBlockReason;
use serde_json::Value;
use uuid::Uuid;

#[path = "run_contract/peer.rs"]
mod peer;

use peer::{Event, Peer, Scenario};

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
        let mut command = Command::new(env!("CARGO_BIN_EXE_brain-eval"));
        command
            .env_clear()
            .env("PATH", &self.0)
            .current_dir(&self.0)
            .arg("run");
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
        match child.try_wait() {
            Ok(Some(status)) => {
                return Output {
                    status,
                    stdout: fs::read(stdout).expect("read subprocess stdout"),
                    stderr: fs::read(stderr).expect("read subprocess stderr"),
                };
            }
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(10)),
            result => {
                let killed = child.kill();
                if killed.is_err() {
                    assert!(child
                        .try_wait()
                        .expect("poll brain-eval after kill")
                        .is_some());
                }
                child.wait().expect("reap brain-eval");
                panic!("brain-eval did not exit normally before deadline: {result:?}");
            }
        }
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
    let admin = TcpListener::bind(("127.0.0.1", 0)).expect("bind admin observer");
    admin
        .set_nonblocking(true)
        .expect("observe admin without blocking");
    let output = execute(
        sandbox
            .command()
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
                "--concurrency",
                "2",
            ])
            .args(extra),
        Duration::from_secs(20),
    );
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
    use Opcode::{Auth, EncodeReq, GetCapabilitiesReq, Hello, SchemaGetReq};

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
            &[Hello, Auth, GetCapabilitiesReq, Hello, Auth, EncodeReq],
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
            assert!(artifacts.iter().all(|path| path
                .file_name()
                .expect("artifact name")
                .to_string_lossy()
                .ends_with(".partial.jsonl")));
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

    let data_ops = benchmark_events(&events);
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
        assert_eq!(summary["meta"]["ingest_wait"], "derived");
        assert_eq!(detailed["run"]["ingest_wait"], "derived");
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
        for pass in reads.chunks_exact(2) {
            assert_selector_pair(pass, selectors);
        }
        assert!(
            fs::read(sandbox.0.join("spaces.json")).expect("replayed manifest") == bytes,
            "replay changed the persisted manifest"
        );
    }
}

const QUIET_METRICS: &str = concat!(
    "brain_worker_pending_work{worker=\"extractor\"} 0\n",
    "brain_extractor_items_written_total{item_kind=\"entity\"} 11\n",
    "brain_statement_embed_rows_embedded_total 0\n",
);
const EXTRACTION_ONLY_METRICS: &str =
    "brain_extractor_tier_runs_total{tier=\"llm\",status=\"ran\"} 7\n";

fn run_with_metrics(
    sandbox: &Sandbox,
    wait: WaitMode,
    body: &'static str,
    exit_code: i32,
) -> (Value, Value) {
    write_online_dataset(sandbox);
    let peer = Peer::start(Scenario::WriteEvidence(wait));
    let metrics = peer.metrics(body);
    let (output, events) = online_run_with_peer(
        sandbox,
        peer,
        "reports",
        wait == WaitMode::Derived,
        &[
            "--metrics-url",
            &metrics.url(),
            "--persist-spaces",
            "spaces.json",
        ],
    );
    metrics.finish();
    assert_eq!(
        output.status.code(),
        Some(exit_code),
        "fresh run: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let ops = benchmark_events(&events);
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
        .all(|event| event.accepted_write() && event.wait() == Some(wait)));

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
    (summary, detailed)
}

fn assert_unsettled_drain(drain: &Value, verdict: &str) {
    assert_eq!(drain["verdict"], verdict);
    assert_eq!(drain["flushed"], false);
    assert!(drain["extractor_items_written"].is_null());
    assert!(drain["statement_rows_embedded"].is_null());
}

#[test]
fn online_ack_repetition_carries_corpus_wait_identity() {
    for (scenario, wait, wait_id, exit_code, verdict) in [
        (
            Scenario::AckWithoutPending,
            WaitMode::Ack,
            "ack",
            0,
            "unobserved",
        ),
        (
            Scenario::WriteEvidence(WaitMode::Ack),
            WaitMode::Ack,
            "ack",
            1,
            "declared_stages_unconfirmed_at_read",
        ),
        (
            Scenario::WriteEvidence(WaitMode::Derived),
            WaitMode::Derived,
            "derived",
            0,
            "unobserved",
        ),
    ] {
        let sandbox = Sandbox::new();
        write_online_dataset(&sandbox);
        let (output, events) = online_run_with_peer(
            &sandbox,
            Peer::start(scenario),
            "reports",
            wait == WaitMode::Derived,
            &["--persist-spaces", "spaces.json", "--repetitions", "2"],
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(exit_code),
            "{wait_id}/{verdict}: {stderr}"
        );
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
        assert_unsettled_drain(&summary["drain"], verdict);
        assert_eq!(summary["drain"], detailed["write"]["drain"]);
        assert_eq!(summary["drain"], manifest["ingest_drain"]);

        let selectors = ["c1", "c2"].map(|conversation| {
            manifest["delegated_identity"]["selectors"][conversation]
                .as_str()
                .expect("persisted selector")
        });
        assert_ne!(selectors[0], selectors[1]);
        let ops = benchmark_events(&events);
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
            .all(|event| event.accepted_write() && event.wait() == Some(wait)));
        for pass in ops.chunks_exact(2) {
            assert_selector_pair(pass, selectors);
        }
    }
}

#[test]
fn online_ack_late_metrics_cannot_attest_reads() {
    let sandbox = Sandbox::new();
    let (summary, detailed) = run_with_metrics(&sandbox, WaitMode::Ack, QUIET_METRICS, 1);
    assert_eq!(summary["meta"]["ingest_wait"], "ack");
    assert_eq!(detailed["run"]["ingest_wait"], "ack");
    assert_eq!(summary["comparability"]["ingest_wait"], "ack");
    assert!(summary["comparability"]["verdict"]
        .as_str()
        .expect("comparison verdict")
        .contains(ProtocolBlockReason::UnderivedIngest.description()));
    assert_eq!(
        summary["meta"]["task_completeness"]["meets_publication_bar"],
        true
    );
    assert_eq!(
        detailed["run"]["task_completeness"]["meets_publication_bar"],
        true
    );
    let text_path = report_files(&sandbox, "reports")
        .into_iter()
        .find(|path| path.extension().and_then(|extension| extension.to_str()) == Some("txt"))
        .expect("text report");
    let text = fs::read_to_string(text_path).expect("read text report");
    assert!(text
        .lines()
        .any(|line| line.starts_with("PUBLICATION  : does not meet the publication bar; ")));
    assert_unsettled_drain(&summary["drain"], "declared_stages_unconfirmed_at_read");
    assert_eq!(summary["extraction"]["entities"], 11);
    assert_eq!(summary["extraction"], detailed["write"]["extraction"]);

    let (summary, detailed) =
        run_with_metrics(&Sandbox::new(), WaitMode::Derived, QUIET_METRICS, 0);
    assert_eq!(summary["meta"]["ingest_wait"], "derived");
    assert_eq!(detailed["run"]["ingest_wait"], "derived");
    assert_eq!(summary["comparability"]["ingest_wait"], "derived");
    assert!(!summary["comparability"]["verdict"]
        .as_str()
        .expect("comparison verdict")
        .contains(ProtocolBlockReason::UnderivedIngest.description()));
    assert_eq!(summary["drain"]["flushed"], true);
    assert_eq!(summary["drain"]["extractor_items_written"], 11);
    assert_eq!(summary["drain"]["statement_rows_embedded"], 0);
}

#[test]
fn online_extraction_only_metrics_preserve_observations() {
    let (summary, detailed) = run_with_metrics(
        &Sandbox::new(),
        WaitMode::Derived,
        EXTRACTION_ONLY_METRICS,
        0,
    );
    assert_unsettled_drain(&summary["drain"], "unobserved");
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
