//! Parse the local-first benchmark command before opening a server or reading keys.

use std::collections::{BTreeMap, HashSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use brain_eval::bench::core::instance::QuestionType;
use brain_eval::client::{auth::ENV_ADMIN_SECRET, MAX_RECALL_RESULTS};
use serde::de::value::{Error as ValueError, StrDeserializer};
use serde::Deserialize;

const DEFAULT_EMBED_KEY_ENV: &str = "BRAIN_EMBED_OPENAI_KEY";
const DEFAULT_LLM_KEY_ENV: &str = "BRAIN__LLM__API_KEY";
const DEFAULT_MAX_QUESTIONS: usize = 3;
const DEFAULT_TOP_K: u32 = 10;

pub const RUN_USAGE: &str = "\
Usage: brain-eval run [DATASET | --dataset NAME] [OPTIONS]

Runs the built-in smoke benchmark by default. Use brain-eval matrix to list benchmarks.

Run options:
  --datasets-dir DIR      Directory containing benchmark datasets
  --output-dir DIR        Directory for reports (default eval-reports)
  --only-conversation ID  Select a single conversation
  --question-ids ID[,ID]  Select exact question IDs in dataset order
  --question-type TYPE[,TYPE]  Filter by normalized types, such as single_hop
  --offset N              Skip N matching questions before scoring (default 0)
  --max-questions N       Score up to N questions after the offset (default 3)
  --all-questions         Score all matching questions after the offset
  --top-k N               Maximum results per recall (default 10)
  --concurrency N         Maximum conversations in flight (default 1)
  --repetitions N         Number of scoring repetitions (default 1)
  --namespace NAME        Namespace to write and read
  --retrieval-only        Skip answer synthesis and judging
  --dry-run               Validate the benchmark selection without a server or keys

Managed Docker server (default):
  --image-tag TAG         Start brain:TAG (default latest)
  --models-volume NAME    Docker model volume (default brain-models)
  --embed-key-env NAME     Embedding key variable (default BRAIN_EMBED_OPENAI_KEY)
  --llm-key-env NAME       Namespace LLM key variable (default BRAIN__LLM__API_KEY)
  --llm-model MODEL        Namespace LLM model
  --embedding-base-url URL  Embedding endpoint as seen by the container
  --llm-base-url URL       LLM endpoint as seen by the container

Existing server:
  --endpoint IP:PORT      Attach to a running Brain server
  --admin-port PORT       Admin HTTP port on that server
  --metrics-port PORT     Metrics port on that server
  --admin-key-env NAME    Admin bearer token variable (default BRAIN_EVAL_ADMIN_SECRET)

  -h, --help              Show this help
";

const LOCAL_OPTIONS: &[&str] = &[
    "--image-tag",
    "--models-volume",
    "--embed-key-env",
    "--llm-key-env",
    "--llm-model",
    "--embedding-base-url",
    "--llm-base-url",
];
const EXTERNAL_OPTIONS: &[&str] = &["--admin-port", "--metrics-port", "--admin-key-env"];
const RUN_OPTIONS: &[&str] = &[
    "--endpoint",
    "--dataset",
    "--datasets-dir",
    "--output-dir",
    "--only-conversation",
    "--question-ids",
    "--question-type",
    "--offset",
    "--max-questions",
    "--top-k",
    "--concurrency",
    "--repetitions",
    "--namespace",
];

#[derive(Debug)]
pub struct RunArgs {
    benchmark: String,
    target: RunTarget,
    namespace: Option<String>,
    datasets_dir: Option<PathBuf>,
    output_dir: Option<PathBuf>,
    only_conversation: Option<String>,
    question_ids: Option<Vec<String>>,
    question_types: Option<Vec<String>>,
    offset: usize,
    max_questions: Option<usize>,
    top_k: u32,
    concurrency: usize,
    repetitions: usize,
    retrieval_only: bool,
    dry_run: bool,
}

#[derive(Debug)]
pub enum RunTarget {
    Local(LocalArgs),
    External(ExternalArgs),
}

#[derive(Debug)]
pub struct LocalArgs {
    image_tag: Option<String>,
    models_volume: Option<String>,
    embed_key_env: String,
    llm_key_env: String,
    llm_model: Option<String>,
    embedding_base_url: Option<String>,
    llm_base_url: Option<String>,
}

#[derive(Debug)]
pub struct ExternalArgs {
    endpoint: SocketAddr,
    admin_port: Option<u16>,
    metrics_port: Option<u16>,
    admin_key_env: String,
}

impl RunArgs {
    pub fn parse(args: &[String]) -> Result<Self, String> {
        let mut benchmark = None;
        let mut options = BTreeMap::new();
        let mut tokens = args.iter().map(String::as_str);
        while let Some(token) = tokens.next() {
            if !token.starts_with('-') {
                if benchmark.is_some() || !is_benchmark_name(token) {
                    return Err("expected a single benchmark name".into());
                }
                benchmark = Some(token);
                continue;
            }

            let (flag, inline) = token
                .split_once('=')
                .map_or((token, None), |(flag, value)| (flag, Some(value)));
            let value = match flag {
                "--all-questions" | "--retrieval-only" | "--dry-run" => {
                    if inline.is_some() {
                        return Err(format!("{flag} takes no value"));
                    }
                    ""
                }
                _ if RUN_OPTIONS.contains(&flag)
                    || LOCAL_OPTIONS.contains(&flag)
                    || EXTERNAL_OPTIONS.contains(&flag) =>
                {
                    inline
                        .or_else(|| tokens.next().filter(|token| !token.starts_with('-')))
                        .filter(|value| {
                            !value.trim().is_empty() && !value.chars().any(char::is_control)
                        })
                        .ok_or_else(|| format!("missing or invalid value for {flag}"))?
                }
                _ => return Err("unknown run option".into()),
            };
            if options.insert(flag, value).is_some() {
                return Err(format!("{flag} may be supplied only once"));
            }
        }

        let value = |flag| options.get(flag).copied();
        let benchmark = match (benchmark, value("--dataset")) {
            (Some(_), Some(_)) => return Err("choose one dataset by position or --dataset".into()),
            (_, Some(name)) if !is_benchmark_name(name) => {
                return Err("--dataset requires a benchmark name".into());
            }
            (Some(name), None) | (None, Some(name)) => name,
            (None, None) => "smoke",
        };
        let question_ids = comma_list("--question-ids", value("--question-ids"))?;
        let question_types = comma_list("--question-type", value("--question-type"))?;
        if question_types
            .iter()
            .flatten()
            .any(|tag| QuestionType::deserialize(StrDeserializer::<ValueError>::new(tag)).is_err())
        {
            return Err(
                "--question-type requires normalized question types such as single_hop or temporal"
                    .into(),
            );
        }
        let offset = value("--offset")
            .unwrap_or("0")
            .parse()
            .map_err(|_| "--offset requires a nonnegative integer within range")?;

        let target = if let Some(endpoint) = value("--endpoint") {
            if let Some(flag) = LOCAL_OPTIONS
                .iter()
                .find(|flag| options.contains_key(*flag))
            {
                return Err(format!("{flag} cannot be used with --endpoint"));
            }
            let endpoint = endpoint
                .parse::<SocketAddr>()
                .ok()
                .filter(|endpoint| endpoint.port() != 0)
                .ok_or("--endpoint requires an IP address and a nonzero port")?;
            RunTarget::External(ExternalArgs {
                endpoint,
                admin_port: positive("--admin-port", value("--admin-port"))?,
                metrics_port: positive("--metrics-port", value("--metrics-port"))?,
                admin_key_env: binding_env(
                    "--admin-key-env",
                    value("--admin-key-env"),
                    ENV_ADMIN_SECRET,
                )?,
            })
        } else {
            if let Some(flag) = EXTERNAL_OPTIONS
                .iter()
                .find(|flag| options.contains_key(*flag))
            {
                return Err(format!("{flag} requires --endpoint"));
            }
            RunTarget::Local(LocalArgs {
                image_tag: docker_identifier("--image-tag", value("--image-tag"))?,
                models_volume: docker_identifier("--models-volume", value("--models-volume"))?,
                embed_key_env: binding_env(
                    "--embed-key-env",
                    value("--embed-key-env"),
                    DEFAULT_EMBED_KEY_ENV,
                )?,
                llm_key_env: binding_env(
                    "--llm-key-env",
                    value("--llm-key-env"),
                    DEFAULT_LLM_KEY_ENV,
                )?,
                llm_model: value("--llm-model").map(str::to_owned),
                embedding_base_url: value("--embedding-base-url").map(str::to_owned),
                llm_base_url: value("--llm-base-url").map(str::to_owned),
            })
        };

        let max_questions = if options.contains_key("--all-questions") {
            if options.contains_key("--max-questions") {
                return Err("--all-questions conflicts with --max-questions".into());
            }
            None
        } else {
            Some(
                positive("--max-questions", value("--max-questions"))?
                    .unwrap_or(DEFAULT_MAX_QUESTIONS),
            )
        };
        let top_k = positive("--top-k", value("--top-k"))?.unwrap_or(DEFAULT_TOP_K);
        if top_k > MAX_RECALL_RESULTS {
            return Err(format!(
                "--top-k must be between 1 and {MAX_RECALL_RESULTS}"
            ));
        }
        let namespace = value("--namespace").map(validate_namespace).transpose()?;

        Ok(Self {
            benchmark: benchmark.to_owned(),
            target,
            namespace,
            datasets_dir: value("--datasets-dir").map(PathBuf::from),
            output_dir: value("--output-dir").map(PathBuf::from),
            only_conversation: value("--only-conversation").map(str::to_owned),
            question_ids,
            question_types,
            offset,
            max_questions,
            top_k,
            concurrency: positive("--concurrency", value("--concurrency"))?.unwrap_or(1),
            repetitions: positive("--repetitions", value("--repetitions"))?.unwrap_or(1),
            retrieval_only: options.contains_key("--retrieval-only"),
            dry_run: options.contains_key("--dry-run"),
        })
    }

    pub fn benchmark(&self) -> &str {
        &self.benchmark
    }

    pub fn target(&self) -> &RunTarget {
        &self.target
    }

    pub fn namespace(&self) -> Option<&str> {
        self.namespace.as_deref()
    }

    pub fn datasets_dir(&self) -> Option<&Path> {
        self.datasets_dir.as_deref()
    }

    pub fn output_dir(&self) -> Option<&Path> {
        self.output_dir.as_deref()
    }

    pub fn only_conversation(&self) -> Option<&str> {
        self.only_conversation.as_deref()
    }

    pub fn question_ids(&self) -> Option<&[String]> {
        self.question_ids.as_deref()
    }

    pub fn question_types(&self) -> Option<&[String]> {
        self.question_types.as_deref()
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn max_questions(&self) -> Option<usize> {
        self.max_questions
    }

    pub fn top_k(&self) -> u32 {
        self.top_k
    }

    pub fn concurrency(&self) -> usize {
        self.concurrency
    }

    pub fn repetitions(&self) -> usize {
        self.repetitions
    }

    pub fn retrieval_only(&self) -> bool {
        self.retrieval_only
    }

    pub fn dry_run(&self) -> bool {
        self.dry_run
    }
}

impl LocalArgs {
    pub fn image_tag(&self) -> Option<&str> {
        self.image_tag.as_deref()
    }

    pub fn models_volume(&self) -> Option<&str> {
        self.models_volume.as_deref()
    }

    pub fn embed_key_env(&self) -> &str {
        &self.embed_key_env
    }

    pub fn llm_key_env(&self) -> &str {
        &self.llm_key_env
    }

    pub fn llm_model(&self) -> Option<&str> {
        self.llm_model.as_deref()
    }

    pub fn embedding_base_url(&self) -> Option<&str> {
        self.embedding_base_url.as_deref()
    }

    pub fn llm_base_url(&self) -> Option<&str> {
        self.llm_base_url.as_deref()
    }
}

impl ExternalArgs {
    pub fn endpoint(&self) -> SocketAddr {
        self.endpoint
    }

    pub fn admin_port(&self) -> Option<u16> {
        self.admin_port
    }

    pub fn metrics_port(&self) -> Option<u16> {
        self.metrics_port
    }

    pub fn admin_key_env(&self) -> &str {
        &self.admin_key_env
    }
}

fn positive<T: FromStr + PartialOrd + From<u8>>(
    flag: &str,
    value: Option<&str>,
) -> Result<Option<T>, String> {
    value
        .map(|value| {
            value
                .parse::<T>()
                .ok()
                .filter(|value| *value > T::from(0))
                .ok_or_else(|| format!("{flag} requires a positive integer within range"))
        })
        .transpose()
}

fn comma_list(flag: &str, value: Option<&str>) -> Result<Option<Vec<String>>, String> {
    let Some(value) = value else {
        return Ok(None);
    };
    let mut seen = HashSet::new();
    let mut values = Vec::new();
    for item in value.split(',').map(str::trim) {
        if item.is_empty() || !seen.insert(item) {
            return Err(format!(
                "{flag} requires a comma-separated list of distinct values"
            ));
        }
        values.push(item.to_owned());
    }
    Ok(Some(values))
}

fn binding_env(flag: &str, value: Option<&str>, default: &str) -> Result<String, String> {
    let name = value.unwrap_or(default);
    let mut bytes = name.bytes();
    if bytes
        .next()
        .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        Ok(name.to_owned())
    } else {
        Err(format!("{flag} requires an environment variable name"))
    }
}

fn docker_identifier(flag: &str, value: Option<&str>) -> Result<Option<String>, String> {
    value
        .map(|value| {
            if value.starts_with(|character: char| {
                character.is_ascii_alphanumeric() || character == '_'
            }) && value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
            {
                Ok(value.to_owned())
            } else {
                Err(format!(
                    "{flag} requires a Docker name without a registry, path or mount suffix"
                ))
            }
        })
        .transpose()
}

fn is_benchmark_name(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

fn validate_namespace(value: &str) -> Result<String, String> {
    let mut bytes = value.bytes();
    let valid_char = |byte: u8| byte.is_ascii_lowercase() || byte.is_ascii_digit();
    if value.len() <= 64
        && bytes.next().is_some_and(valid_char)
        && bytes.all(|byte| valid_char(byte) || matches!(byte, b'_' | b'-'))
    {
        Ok(value.to_owned())
    } else {
        Err("--namespace requires a lowercase Brain namespace of up to 64 bytes".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(values: &[&str]) -> Result<RunArgs, String> {
        RunArgs::parse(
            &values
                .iter()
                .map(|value| value.to_string())
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn defaults_to_a_bounded_local_smoke_run() {
        let args = parse(&[]).unwrap();
        assert_eq!(args.benchmark(), "smoke");
        assert!(args.question_ids().is_none());
        assert!(args.question_types().is_none());
        assert_eq!(args.offset(), 0);
        assert_eq!(args.max_questions(), Some(3));
        assert_eq!(args.top_k(), 10);
        assert_eq!(args.concurrency(), 1);
        assert_eq!(args.repetitions(), 1);
        assert!(args.namespace().is_none());
        let RunTarget::Local(local) = args.target() else {
            panic!("expected managed Docker mode");
        };
        assert_eq!(local.embed_key_env(), "BRAIN_EMBED_OPENAI_KEY");
        assert_eq!(local.llm_key_env(), "BRAIN__LLM__API_KEY");
    }

    #[test]
    fn parses_named_dataset_and_section_filters() {
        let args = parse(&[
            "--dataset",
            "locomo",
            "--only-conversation=conv-30",
            "--question-ids",
            "conv-30-0003, conv-30-0001",
            "--question-type=single_hop,temporal",
            "--offset=1",
            "--max-questions=1",
        ])
        .unwrap();
        assert_eq!(args.benchmark(), "locomo");
        assert_eq!(args.only_conversation(), Some("conv-30"));
        assert_eq!(
            args.question_ids().unwrap(),
            ["conv-30-0003", "conv-30-0001"]
        );
        assert_eq!(args.question_types().unwrap(), ["single_hop", "temporal"]);
        assert_eq!(args.offset(), 1);
        assert_eq!(args.max_questions(), Some(1));

        let args = parse(&["--dataset=dmr", "--offset", "0", "--all-questions"]).unwrap();
        assert_eq!(args.benchmark(), "dmr");
        assert_eq!(args.offset(), 0);
        assert_eq!(args.max_questions(), None);
    }

    #[test]
    fn rejects_invalid_dataset_section_filters() {
        for (args, expected) in [
            (&["dmr", "--dataset=dmr"][..], "--dataset"),
            (&["--dataset=DMR"][..], "--dataset"),
            (&["--dataset=dmr", "--dataset=locomo"][..], "--dataset"),
            (&["--question-ids=a,,b"][..], "--question-ids"),
            (&["--question-ids=a, a"][..], "--question-ids"),
            (&["--question-ids=a\nb"][..], "--question-ids"),
            (&["--question-type=SingleHop"][..], "--question-type"),
            (
                &["--question-type=single_hop,single_hop"][..],
                "--question-type",
            ),
            (&["--question-type=single_hop,"][..], "--question-type"),
            (&["--offset=-1"][..], "--offset"),
            (&["--offset=0.5"][..], "--offset"),
            (&["--offset=100000000000000000000000"][..], "--offset"),
        ] {
            assert!(parse(args).unwrap_err().contains(expected), "{args:?}");
        }
    }

    #[test]
    fn parses_explicit_modes_and_scoring_controls() {
        let args = parse(&[
            "--dry-run",
            "locomo",
            "--endpoint=[::1]:20800",
            "--admin-port",
            "9200",
            "--metrics-port=9100",
            "--admin-key-env",
            "LOCAL_ADMIN",
            "--namespace=eval-tests",
            "--datasets-dir=./my data",
            "--output-dir",
            "./reports",
            "--only-conversation=session-04",
            "--all-questions",
            "--top-k=50",
            "--concurrency=2",
            "--repetitions=3",
            "--retrieval-only",
        ])
        .unwrap();
        assert_eq!(args.benchmark(), "locomo");
        assert_eq!(args.datasets_dir(), Some(Path::new("./my data")));
        assert_eq!(args.output_dir(), Some(Path::new("./reports")));
        assert_eq!(args.only_conversation(), Some("session-04"));
        assert_eq!(args.namespace(), Some("eval-tests"));
        assert_eq!(args.max_questions(), None);
        assert_eq!(args.top_k(), 50);
        assert_eq!(args.concurrency(), 2);
        assert_eq!(args.repetitions(), 3);
        assert!(args.retrieval_only() && args.dry_run());
        let RunTarget::External(external) = args.target() else {
            panic!("expected an existing server");
        };
        assert_eq!(external.endpoint(), "[::1]:20800".parse().unwrap());
        assert_eq!(external.admin_port(), Some(9200));
        assert_eq!(external.metrics_port(), Some(9100));
        assert_eq!(external.admin_key_env(), "LOCAL_ADMIN");

        let args = parse(&[
            "--image-tag=v0.4.5",
            "--models-volume",
            "models_1",
            "--embed-key-env=OPENAI_API_KEY",
            "--llm-key-env",
            "CUSTOM_LLM_KEY",
            "--llm-model=gpt-4o-mini",
            "--max-questions=9",
            "--embedding-base-url=http://127.0.0.1:8081/v1",
            "--llm-base-url=http://127.0.0.1:8082/v1",
        ])
        .unwrap();
        assert_eq!(args.max_questions(), Some(9));
        let RunTarget::Local(local) = args.target() else {
            panic!("expected managed Docker mode");
        };
        assert_eq!(local.image_tag(), Some("v0.4.5"));
        assert_eq!(local.models_volume(), Some("models_1"));
        assert_eq!(local.embed_key_env(), "OPENAI_API_KEY");
        assert_eq!(local.llm_key_env(), "CUSTOM_LLM_KEY");
        assert_eq!(local.llm_model(), Some("gpt-4o-mini"));
        assert_eq!(local.embedding_base_url(), Some("http://127.0.0.1:8081/v1"));
        assert_eq!(local.llm_base_url(), Some("http://127.0.0.1:8082/v1"));
    }

    #[test]
    fn rejects_bad_arguments_without_echoing_supplied_values() {
        let marker = "DO-NOT-PRINT-SECRET";
        let unknown = format!("--{marker}=opaque");
        let too_many_hits = format!("--top-k={}", MAX_RECALL_RESULTS + 1);
        for bad in [
            vec![unknown.as_str()],
            vec!["--max-qestions", marker],
            vec!["--max-questions", marker],
            vec!["--llm-key-env", marker],
            vec!["--endpoint", marker],
            vec!["--dry-run", "smoke", marker],
            vec!["--output-dir", "--dry-run"],
            vec!["--dry-run=true"],
            vec!["--output-dir="],
            vec!["--max-questions=0"],
            vec!["--concurrency=0"],
            vec!["--repetitions=0"],
            vec![too_many_hits.as_str()],
            vec!["--endpoint=127.0.0.1:0"],
            vec!["--endpoint=[::1]:8080", "--admin-port=0"],
            vec!["--max-questions=4", "--all-questions"],
            vec!["--top-k=3", "--top-k", "4"],
            vec!["--dry-run", "--dry-run"],
            vec!["--metrics-port=9091"],
            vec!["--endpoint=127.0.0.1:8080", "--image-tag=latest"],
            vec!["--models-volume=./host/path"],
        ] {
            let error = parse(&bad).unwrap_err();
            assert!(!error.contains(marker));
        }
    }
}
