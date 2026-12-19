//! Collect supplied run overrides without resolving defaults or reading the environment.

use std::collections::BTreeMap;

/// Options for a delegated benchmark run.
pub const RUN_USAGE: &str = "\
Usage: brain-eval run [DATASET | --dataset NAME] [OPTIONS]

Configuration precedence is CLI > BRAIN_EVAL_* > project TOML > profile > defaults.
Use --config FILE or BRAIN_EVAL_CONFIG to replace ./brain-eval.toml. Field names
use underscores in TOML and uppercase underscores after BRAIN_EVAL_ in the
environment. Supply token and key references by variable name.
The operator runs Brain and provisions the data-plane token.

Existing Brain server:
  --endpoint IP:PORT
  --namespace NAME
  --service-space-id UUID
  --data-token-env NAME
  --provisioning dashboard|service
  --gateway-url URL
  --metrics-url URL
  --require-namespace-schema[=true|false]

Dataset and output:
  --profile round11       Pin the round-11 inputs and scoring defaults
  --runs-dir DIR          Durable runs root (default runs)
  --dataset NAME          Benchmark name (default smoke)
  --datasets-dir DIR
  --output-dir DIR        Report directory (default eval-reports)
  --persist-spaces FILE   Manifest output path
  --read-only-spaces FILE Manifest replay path, mutually exclusive with --persist-spaces
  --read TARGET           Read already-ingested data, skipping ingest: space=SPACE (with
                          --only-conversation), namespace=NS, or namespace=NS;space=SPACE
  --only-conversation ID
  --question-ids ID[,ID]
  --question-type TYPE[,TYPE]
  --offset N              Skip matching questions (default 0)
  --max-questions N       Maximum selected questions (default 3)
  --all-questions         Select every matching question after the offset
  --top-k N               Maximum results per recall (default 10)
  --concurrency N         Fallback pool size (default machine parallelism)
  --latency-samples N     Serial RECALL sample count (0 disables the pass)
  --repetitions N         Scoring repetitions (default 1)
  --repeat-scope read|full       Repetition scope (default read)
  --stability-tolerance N        Nonnegative finite spread tolerance (default 0)
  --full-trace[=true|false]      Enable full trace capture (default false)
  --question-error-limit N      Run serially and stop after N terminal question errors
  --write-trace[=true|false]      Enable write tracing (default true)
  --stage-subscribe[=true|false]  Subscribe to stage events (default true)
  --ingest-window N             Per-space write window (TOML ingest.window)
  --ingest-terminal-timeout-secs N   Time from ACK to terminal before freeing a slot
  --ingest-bounds-url URL        Brain admin /v1/bounds URL for automatic sizing
  --ingest-bounds-token-env NAME Optional admin bearer variable for bounds discovery

Evaluator scoring:
  --verify-memory-list    Verify memory enumeration without scoring
  --retrieval-only[=true|false]
  --judge-model MODEL
  --synth-model MODEL
  --proxy-base-url URL
  --proxy-key-env NAME
  --openai-base-url URL
  --openai-key-env NAME
  --anthropic-base-url URL
  --anthropic-key-env NAME

A shared /v1 base supports OpenAI chat/completions and Anthropic messages.
Dialect-specific bases and key references override the shared settings.

Offline preflight:
  --validate-config       Validate and print the redacted run plan
  --dry-run               Same offline validation without loading datasets
  -h, --help              Show this help
";

const VALUE_OPTIONS: &[&str] = &[
    "config",
    "profile",
    "runs-dir",
    "endpoint",
    "namespace",
    "service-space-id",
    "data-token-env",
    "metrics-url",
    "provisioning",
    "gateway-url",
    "ingest-window",
    "ingest-terminal-timeout-secs",
    "ingest-bounds-url",
    "ingest-bounds-token-env",
    "dataset",
    "datasets-dir",
    "output-dir",
    "persist-spaces",
    "read-only-spaces",
    "read",
    "only-conversation",
    "question-ids",
    "question-type",
    "offset",
    "max-questions",
    "top-k",
    "question-error-limit",
    "concurrency",
    "latency-samples",
    "repetitions",
    "repeat-scope",
    "stability-tolerance",
    "judge-model",
    "synth-model",
    "proxy-base-url",
    "proxy-key-env",
    "openai-base-url",
    "openai-key-env",
    "anthropic-base-url",
    "anthropic-key-env",
];

pub struct RunArgs<'a> {
    options: BTreeMap<&'static str, &'a str>,
}

impl<'a> RunArgs<'a> {
    pub fn parse(args: &'a [String]) -> Result<Self, String> {
        let mut options = BTreeMap::new();
        let mut tokens = args.iter().map(String::as_str);
        while let Some(token) = tokens.next() {
            let (field, value) = if let Some(option) = token.strip_prefix("--") {
                let (flag, inline) = option
                    .split_once('=')
                    .map_or((option, None), |(flag, value)| (flag, Some(value)));
                match flag {
                    "validate-config" | "dry-run" | "all-questions" => {
                        if inline.is_some() {
                            return Err(format!("--{flag} takes no value"));
                        }
                        let field = match flag {
                            "validate-config" => "validate-config",
                            "dry-run" => "dry-run",
                            _ => "all-questions",
                        };
                        (field, "true")
                    }
                    "verify-memory-list" => ("verify-memory-list", inline.unwrap_or("true")),
                    "retrieval-only" => ("retrieval-only", inline.unwrap_or("true")),
                    "write-trace" => ("write-trace", inline.unwrap_or("true")),
                    "full-trace" => ("full-trace", inline.unwrap_or("true")),
                    "stage-subscribe" => ("stage-subscribe", inline.unwrap_or("true")),
                    "require-namespace-schema" => {
                        ("require-namespace-schema", inline.unwrap_or("true"))
                    }
                    _ => {
                        let field = VALUE_OPTIONS
                            .iter()
                            .copied()
                            .find(|field| *field == flag)
                            .ok_or("unknown run option")?;
                        let value = inline
                            .or_else(|| {
                                tokens.next().filter(|value| {
                                    !value.starts_with('-')
                                        || (field == "stability-tolerance"
                                            && value.parse::<f64>().is_ok())
                                })
                            })
                            .ok_or_else(|| format!("missing value for --{field}"))?;
                        (field, value)
                    }
                }
            } else if token.starts_with('-') {
                return Err("unknown run option".into());
            } else {
                ("dataset", token)
            };
            if options.insert(field, value).is_some() {
                return Err(format!("--{field} may be supplied only once"));
            }
        }
        Ok(Self { options })
    }

    pub fn get(&self, field: &str) -> Option<&'a str> {
        self.options.get(field).copied()
    }

    pub fn offline(&self) -> bool {
        self.get("validate-config").is_some() || self.get("dry-run").is_some()
    }
}
