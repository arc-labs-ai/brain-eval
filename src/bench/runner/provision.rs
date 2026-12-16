//! What a conversation needs before it can write: a space, a data-plane key,
//! and a namespace LLM credential.
//!
//! A read-only run takes its spaces from a persisted manifest, which is
//! reusable only while it names the corpus this run describes; an ingesting
//! run mints them and lands a manifest that says so. Brain refuses every
//! write in a namespace with no LLM credential, so one is registered and
//! verified once per run, before any conversation attempts ENCODE.

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::manifest_publication::{ManifestPublisher, PublicationReceipt};

use tracing::info;

use crate::bench::core::benchmark::EvalError;
use crate::bench::space_manifest::{CorpusFingerprint, SpaceManifest};
use crate::client::auth::KeyMinter;
use crate::client::harness::{BrainEvalHarness, HarnessError};
use crate::client::{CredentialError, NamespaceLlmCredential};
use brain_db_sdk::wire::types::{
    ErrorCodeWire, LlmCredentialGetRequest, LlmCredentialVerifyRequest,
    LlmCredentialVerifyResponse, VerifyOutcome,
};
use brain_db_sdk::BrainError;
use brain_db_sdk::CallOptions;

/// Get the cached data-plane token for `space_id`, minting (and caching) a
/// fresh one on first use. Caching keeps a reconnect of the same space on the
/// same key instead of minting a new one each time.
pub async fn mint_or_cached(
    minter: &KeyMinter,
    tokens: &mut BTreeMap<[u8; 16], String>,
    space_id: [u8; 16],
) -> Result<String, HarnessError> {
    if let Some(t) = tokens.get(&space_id) {
        return Ok(t.clone());
    }
    let token = minter.mint(space_id).await?;
    tokens.insert(space_id, token.clone());
    Ok(token)
}

/// Load a published manifest and verify its corpus off the async worker.
pub async fn load_space_manifest(
    publisher: &ManifestPublisher,
    path: PathBuf,
    corpus: CorpusFingerprint,
) -> Result<SpaceManifest, EvalError> {
    publisher
        .load_verified(path, corpus)
        .await
        .map_err(|error| EvalError::Io(error.into_io()))
}

/// Load a delegated snapshot and verify its corpus before opening workers.
pub async fn load_delegated_manifest(
    path: PathBuf,
    corpus: CorpusFingerprint,
) -> Result<SpaceManifest, EvalError> {
    let span = tracing::Span::current();
    tokio::task::spawn_blocking(move || {
        span.in_scope(|| {
            let manifest = SpaceManifest::load_delegated(&path, &corpus.namespace)?;
            manifest
                .verify_for(&corpus)
                .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
            Ok::<_, std::io::Error>(manifest)
        })
    })
    .await
    .map_err(std::io::Error::other)?
    .map_err(EvalError::Io)
}

/// Publish an owned snapshot off the async worker, failing on uncertain completion.
///
/// An IO or join error can occur after rename: a new snapshot may already be
/// visible without confirmed durability. The original cause remains available.
pub async fn save_space_manifest(
    publisher: &ManifestPublisher,
    manifest: SpaceManifest,
    path: PathBuf,
) -> Result<PublicationReceipt, EvalError> {
    publisher
        .publish(manifest, path)
        .await
        .map_err(|error| EvalError::Io(error.into_io()))
}

pub async fn ensure_namespace_credential(
    harness: &BrainEvalHarness,
    namespace: &str,
) -> Result<(), EvalError> {
    let existing = harness
        .client()
        .get_llm_credential(
            &LlmCredentialGetRequest { act_as: None },
            &CallOptions::default(),
        )
        .await
        .map_err(HarnessError::from)
        .map_err(EvalError::Harness)?
        .value;

    if let Some(credential) = existing.credential {
        info!(
            namespace,
            provider = %credential.provider,
            model = %credential.model,
            "namespace LLM credential already registered"
        );
    } else {
        let credential = required_namespace_credential(namespace)?;
        let request = credential.to_request();
        let put = harness
            .client()
            .put_llm_credential(&request, &CallOptions::default())
            .await;
        let response = match put.map_err(HarnessError::from) {
            Ok(response) => response.value,
            Err(error) if is_loopback_registration_refusal(&error) => {
                return Err(EvalError::NotAResult(loopback_registration_refusal_message(
                    namespace,
                )))
            }
            Err(_) => {
                return Err(EvalError::NotAResult(format!(
                    "namespace '{namespace}' has no credential and credential registration failed. Check the credential configuration and server availability; remote diagnostic text is withheld to protect the provider key."
                )))
            }
        };
        info!(
            namespace,
            provider = %response.provider,
            model = %response.model,
            "registered namespace LLM credential"
        );
    }

    let verified = harness
        .client()
        .verify_llm_credential(
            &LlmCredentialVerifyRequest { act_as: None },
            &CallOptions::default(),
        )
        .await
        .map_err(HarnessError::from)
        .map_err(|error| {
            if is_missing_llm_credential(&error) {
                EvalError::NotAResult(missing_llm_credential_message(namespace))
            } else {
                EvalError::Harness(error)
            }
        })?
        .value;
    verified_credential_admits_run(namespace, &verified)
}

/// Admit the run only when the provider accepted the namespace credential.
///
/// Every outcome other than `ok` refuses the run and names the outcome, the
/// installed provider and the model; Brain's detail text is never shown.
fn verified_credential_admits_run(
    namespace: &str,
    verified: &LlmCredentialVerifyResponse,
) -> Result<(), EvalError> {
    match verified.outcome {
        VerifyOutcome::Ok => {
            info!(
                namespace,
                provider = %verified.provider,
                model = %verified.model,
                "namespace LLM credential verified"
            );
            Ok(())
        }
        outcome => Err(EvalError::NotAResult(format!(
            "namespace '{namespace}' LLM credential verification returned '{}' for provider '{}' model '{}'; Eval refuses to run until verification returns 'ok'. Provider diagnostic text is withheld to protect the provider key.",
            outcome.as_wire(),
            verified.provider,
            verified.model,
        ))),
    }
}

fn required_namespace_credential(namespace: &str) -> Result<NamespaceLlmCredential, EvalError> {
    match NamespaceLlmCredential::from_env() {
        Ok(credential) => Ok(credential),
        Err(CredentialError::MissingKey) => Err(EvalError::NotAResult(
            missing_llm_credential_message(namespace),
        )),
        Err(error) => Err(EvalError::Harness(HarnessError::Credential(error))),
    }
}

fn is_loopback_registration_refusal(error: &HarnessError) -> bool {
    matches!(error, HarnessError::Sdk(BrainError::InsecureTransport))
        || matches!(
            error,
            HarnessError::Sdk(BrainError::Server {
                code: ErrorCodeWire::PermissionDenied,
                message,
                ..
            }) if message.contains("requires a TLS, mTLS or loopback connection")
        )
}

fn loopback_registration_refusal_message(namespace: &str) -> String {
    format!(
        "namespace '{namespace}' has no credential and I could not register one from here: Brain only admits credential registration over TLS, mTLS, or loopback. Use confidential transport, a host-local brain, or the Docker harness's in-container loopback relay. A published Docker data port alone does not establish a loopback peer in the engine's network-namespace. This is a network-namespace restriction, not evidence that the key is bad."
    )
}

pub fn delegated_credential_refusal(namespace: &str) -> EvalError {
    EvalError::NotAResult(format!(
        "Brain refused ENCODE because namespace '{namespace}' has no LLM credential. Ask the Brain operator to provision the namespace LLM credential before running Eval."
    ))
}

pub fn is_missing_llm_credential(error: &HarnessError) -> bool {
    matches!(error, HarnessError::Sdk(error) if error.is_llm_credential_missing())
}

/// Explain the namespace-wide precondition that makes a credential failure
/// different from an ordinary conversation ingest failure.
pub fn missing_llm_credential_message(namespace: &str) -> String {
    format!(
        "namespace '{namespace}' has no LLM credential; Brain refuses every write until one is registered because extraction and HyPE are mandatory. Set BRAIN__LLM__API_KEY and send LLM_CREDENTIAL_PUT to brain-server over TLS, mTLS, or loopback; the Docker harness registers it through an in-container loopback relay. External servers require a registered credential for each namespace."
    )
}

/// Reusing a persisted corpus, and landing the manifest that describes one.
///
/// Both are the same defect from opposite ends: a read-only run that reuses
/// the wrong haystack publishes a number off bytes that never reached the
/// store, and an ingesting run whose manifest did not land leaves a corpus
/// nothing can address.
#[cfg(test)]
mod reused_corpus_tests {
    use super::super::manifest_publication::ReuseFailure;
    use super::*;
    use crate::bench::config::RunConfig;
    use crate::bench::report::shape::DatasetBundle;
    use crate::bench::space_manifest::CorpusMismatch;
    use std::io::ErrorKind;
    use std::path::Path;

    fn cfg(repetitions: usize) -> RunConfig {
        let mut c = RunConfig::repetition_fixture(
            "127.0.0.1:9090".parse().unwrap(),
            repetitions,
            crate::bench::config::RepeatScope::Read,
            None,
            None,
        );
        c.namespace = "eval".to_owned();
        c.question_types = None;
        c.max_questions = None;
        c.only_conversation = None;
        c
    }

    fn bundle(sha: &str) -> DatasetBundle {
        DatasetBundle {
            path: "locomo/locomo10.json".to_owned(),
            size_bytes: 128,
            sha256: sha.to_owned(),
        }
    }

    fn corpus(config: &RunConfig) -> CorpusFingerprint {
        CorpusFingerprint::for_run("locomo", config, &[bundle("aa")], 199)
    }

    /// A manifest written by an ingest of `config`'s corpus.
    fn manifest_for(config: &RunConfig) -> SpaceManifest {
        let mut m = SpaceManifest::new("127.0.0.1:9090", corpus(config));
        m.record("conv-26", [7u8; 16]);
        m
    }

    struct OwnedManifestPath(PathBuf);

    impl std::ops::Deref for OwnedManifestPath {
        type Target = PathBuf;
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    impl AsRef<Path> for OwnedManifestPath {
        fn as_ref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for OwnedManifestPath {
        fn drop(&mut self) {
            if let Some(parent) = self.0.parent() {
                let _ = std::fs::remove_dir_all(parent);
            }
        }
    }

    fn temp_path(label: &str) -> OwnedManifestPath {
        let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join(".work/scratchpad/080-brain-eval-pr-14-integration/runner-manifest-tests")
            .join(format!("{label}-{}", uuid::Uuid::now_v7()));
        std::fs::create_dir_all(&directory).unwrap();
        OwnedManifestPath(directory.join("manifest.json"))
    }

    fn read_error(error: &EvalError) -> (ErrorKind, &ReuseFailure) {
        let EvalError::Io(error) = error else {
            panic!("expected an I/O error, got {error}");
        };
        let cause = error
            .get_ref()
            .and_then(|cause| cause.downcast_ref::<ReuseFailure>())
            .expect("reuse should retain the typed read error");
        (error.kind(), cause)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_matching_corpus_is_reused() {
        let config = cfg(1);
        let target = temp_path("matching_corpus");
        manifest_for(&config).save(&target).unwrap();
        let loaded = load_space_manifest(
            &ManifestPublisher::new(),
            target.to_path_buf(),
            corpus(&config),
        )
        .await
        .unwrap();
        assert_eq!(loaded.space_for("conv-26"), Some([7u8; 16]));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn reserved_artifact_refuses_read_only_loading() {
        let config = cfg(1);
        let target = temp_path("reserved_corpus");
        let reserved = target.with_file_name(".brn0-pub-tmp-fixture");
        let bytes = serde_json::to_vec(&manifest_for(&config)).unwrap();
        std::fs::write(&reserved, &bytes).unwrap();

        let error =
            load_space_manifest(&ManifestPublisher::new(), reserved.clone(), corpus(&config))
                .await
                .unwrap_err();
        let (kind, cause) = read_error(&error);
        assert_eq!(kind, ErrorKind::InvalidInput);
        assert!(matches!(cause, ReuseFailure::Load { path, source }
                if path == &reserved && source.kind() == ErrorKind::InvalidInput));
        let message = error.to_string();
        assert!(message.contains("read-only space manifest"), "{message}");
        assert!(!message.contains("durability"), "{message}");
        assert_eq!(std::fs::read(&reserved).unwrap(), bytes);
    }

    /// Every dimension that changed what was WRITTEN has to refuse, and the
    /// message has to name it: "corpus mismatch" with no field is how an
    /// operator ends up deleting the manifest they needed.
    #[tokio::test(flavor = "current_thread")]
    async fn each_corpus_dimension_is_refused_by_name() {
        let target = temp_path("changed_corpus");
        manifest_for(&cfg(1)).save(&target).unwrap();
        let publisher = ManifestPublisher::new();

        // dataset bytes: same benchmark, same questions, different file.
        let changed_bytes = CorpusFingerprint::for_run("locomo", &cfg(1), &[bundle("bb")], 199);
        // instance count: a loader change the file hashes do not show.
        let changed_count = CorpusFingerprint::for_run("locomo", &cfg(1), &[bundle("aa")], 42);
        // benchmark: two benchmarks can mint the same conversation key.
        let changed_benchmark =
            CorpusFingerprint::for_run("longmemeval-s", &cfg(1), &[bundle("aa")], 199);

        let mut other_ns = cfg(1);
        other_ns.namespace = "eval-2".to_owned();
        let mut filtered = cfg(1);
        filtered.question_types = Some(vec!["single_hop".to_owned()]);
        let mut capped = cfg(1);
        capped.max_questions = Some(50);
        let mut one_conv = cfg(1);
        one_conv.only_conversation = Some("conv-26".to_owned());
        let doubled = cfg(3);

        let cases = [
            ("dataset_sha256", changed_bytes),
            ("instance_count", changed_count),
            ("benchmark", changed_benchmark),
            ("namespace", corpus(&other_ns)),
            ("selector", corpus(&filtered)),
            ("selector", corpus(&capped)),
            ("selector", corpus(&one_conv)),
            ("ingest_repetitions", corpus(&doubled)),
        ];
        for (field, want) in cases {
            let error = load_space_manifest(&publisher, target.to_path_buf(), want)
                .await
                .unwrap_err();
            let (kind, cause) = read_error(&error);
            assert_eq!(kind, ErrorKind::InvalidData);
            assert!(
                matches!(cause, ReuseFailure::Corpus { source: CorpusMismatch::Changed { field: actual, .. }, .. }
                    if *actual == field),
                "{cause}"
            );
            let msg = error.to_string();
            assert!(msg.contains(field), "must name {field}: {msg}");
            assert!(
                msg.contains("BRAIN_EVAL_PERSIST_SPACES")
                    || msg.contains("BRAIN_EVAL_READ_ONLY_SPACES"),
                "must say what to do about it: {msg}"
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn missing_and_null_fingerprints_refuse_read_only_loading() {
        let config = cfg(1);
        let publisher = ManifestPublisher::new();
        for null in [false, true] {
            let target = temp_path("required_corpus");
            let mut value = serde_json::to_value(manifest_for(&config)).unwrap();
            if null {
                value["corpus"] = serde_json::Value::Null;
            } else {
                value.as_object_mut().unwrap().remove("corpus");
            }
            let bytes = serde_json::to_vec(&value).unwrap();
            std::fs::write(&target, &bytes).unwrap();
            let error = load_space_manifest(&publisher, target.to_path_buf(), corpus(&config))
                .await
                .unwrap_err();
            let (kind, cause) = read_error(&error);
            assert_eq!(kind, ErrorKind::InvalidData);
            let ReuseFailure::Load { source, .. } = cause else {
                panic!("expected a load failure, got {cause}");
            };
            let cause = source
                .get_ref()
                .and_then(|cause| cause.downcast_ref::<serde_json::Error>())
                .expect("manifest decode error should retain the serde JSON cause");
            assert_eq!(cause.classify(), serde_json::error::Category::Data);
            assert_eq!(std::fs::read(&target).unwrap(), bytes);
        }
    }

    /// A failed publication refuses the run and retains its filesystem cause.
    #[tokio::test(flavor = "current_thread")]
    async fn a_save_that_does_not_land_fails_the_run() {
        let target = temp_path("clobber");
        manifest_for(&cfg(1)).save(&target).expect("first save");

        let mut other = cfg(1);
        other.namespace = "eval-2".to_owned();
        let err = save_space_manifest(
            &ManifestPublisher::new(),
            manifest_for(&other),
            target.to_path_buf(),
        )
        .await
        .unwrap_err();
        let msg = format!("{err}");
        assert!(matches!(err, EvalError::Io(_)), "{msg}");
        assert!(msg.contains("different corpus"), "{msg}");
        assert!(msg.contains(&target.display().to_string()), "{msg}");

        // The corpus already on disk survives, which is why the refusal is
        // the right behaviour rather than a last-writer-wins overwrite.
        let kept = SpaceManifest::load(&target).expect("load");
        assert_eq!(kept.space_for("conv-26"), Some([7u8; 16]));
        let _ = std::fs::remove_file(&target);
    }

    /// An unwritable location is the plain filesystem case, and it must fail
    /// the run too rather than leaving the corpus unaddressable.
    #[tokio::test(flavor = "current_thread")]
    async fn an_unwritable_manifest_path_fails_the_run() {
        let blocker = temp_path("blocker");
        std::fs::write(&blocker, b"not a directory").expect("write blocker");
        let under_a_file = blocker.join("spaces.json");
        let err = save_space_manifest(
            &ManifestPublisher::new(),
            manifest_for(&cfg(1)),
            under_a_file,
        )
        .await
        .unwrap_err();
        let msg = format!("{err}");
        assert!(matches!(err, EvalError::Io(_)), "{msg}");
        assert!(msg.contains("space manifest"), "{msg}");
        let _ = std::fs::remove_file(&blocker);
    }

    /// A successful publication carries the required corpus identity.
    #[tokio::test(flavor = "current_thread")]
    async fn the_runner_attaches_a_fingerprint_before_saving() {
        let target = temp_path("fingerprinted");
        save_space_manifest(
            &ManifestPublisher::new(),
            manifest_for(&cfg(1)),
            target.to_path_buf(),
        )
        .await
        .expect("save");
        let loaded = SpaceManifest::load(&target).expect("load");
        assert_eq!(loaded.corpus, corpus(&cfg(1)));
        let _ = std::fs::remove_file(&target);
    }

    /// A read-only run records `write.drain = null` and zero writes of its
    /// own, so the only route for the ingesting run's caveats is the
    /// manifest. The runner prints these; the check here is that a corpus
    /// with an unattested ingest produces them at all.
    #[test]
    fn an_unattested_corpus_carries_caveats_into_a_reusing_run() {
        let m = manifest_for(&cfg(1));
        let caveats = m.reuse_caveats();
        assert!(
            caveats.iter().any(|c| c.contains("no drain verdict")),
            "{caveats:?}"
        );
        assert!(
            caveats.iter().any(|c| c.contains("no recorded ingest")),
            "{caveats:?}"
        );
    }
}

#[cfg(test)]
mod ingest_failure_tests {
    use super::{
        is_loopback_registration_refusal, is_missing_llm_credential,
        loopback_registration_refusal_message, missing_llm_credential_message,
    };
    use crate::client::harness::HarnessError;
    use brain_db_sdk::wire::types::{ErrorCategoryWire, ErrorCodeWire, ErrorResponse};
    use brain_db_sdk::BrainError;

    fn sdk_error(code: ErrorCodeWire) -> HarnessError {
        HarnessError::Sdk(BrainError::from_server(ErrorResponse {
            code,
            category: ErrorCategoryWire::Conflict,
            message: "test failure".to_owned(),
            details: None,
            retry_after_ms: None,
        }))
    }

    #[test]
    fn only_missing_credential_is_fatal() {
        assert!(is_missing_llm_credential(&sdk_error(
            ErrorCodeWire::LlmCredentialMissing
        )));
        assert!(!is_missing_llm_credential(&sdk_error(
            ErrorCodeWire::Internal
        )));
        assert!(!is_missing_llm_credential(&HarnessError::Sdk(
            BrainError::Closed
        )));
    }

    #[test]
    fn missing_credential_message_leads_with_namespace_and_action() {
        let message = missing_llm_credential_message("eval-test");
        assert!(message.starts_with("namespace 'eval-test'"));
        assert!(message.contains("Brain refuses every write"));
        assert!(message.contains("extraction and HyPE are mandatory"));
        assert!(message.contains("LLM_CREDENTIAL_PUT"));
        assert!(message.contains("loopback"));
        assert!(message.contains("TLS, mTLS, or loopback"));
        assert!(message.contains("in-container loopback relay"));
    }

    #[test]
    fn loopback_registration_refusal_is_distinct_and_actionable() {
        let error = HarnessError::Sdk(BrainError::from_server(ErrorResponse {
            code: ErrorCodeWire::PermissionDenied,
            category: ErrorCategoryWire::Authorization,
            message: "requires a TLS, mTLS or loopback connection".to_owned(),
            details: None,
            retry_after_ms: None,
        }));
        assert!(is_loopback_registration_refusal(&error));
        assert!(is_loopback_registration_refusal(&HarnessError::Sdk(
            BrainError::InsecureTransport
        )));
        let message = loopback_registration_refusal_message("eval-test");
        assert!(message.contains("no credential and I could not register one from here"));
        assert!(message.contains("network-namespace"));
        assert!(message.contains("key is bad"));
    }
}

#[cfg(test)]
mod credential_precondition_tests {
    use super::required_namespace_credential;
    use crate::bench::core::benchmark::EvalError;
    use crate::client::harness::HarnessError;
    use crate::client::CredentialError;

    #[test]
    fn namespace_precondition_refuses_missing_and_invalid_keys() {
        const CHILD: &str = "BRAIN_EVAL_080_PROVISION_TEST_CHILD";
        match std::env::var(CHILD).ok().as_deref() {
            Some("missing") => {
                let error = required_namespace_credential("test-no-key").unwrap_err();
                assert!(matches!(&error, EvalError::NotAResult(_)));
                let message = error.to_string();
                assert!(message.contains("test-no-key"));
                assert!(message.contains("BRAIN__LLM__API_KEY"));
                assert!(message.contains("LLM_CREDENTIAL_PUT"));
                return;
            }
            Some("invalid") => {
                let error = required_namespace_credential("test-invalid-key").unwrap_err();
                assert!(matches!(
                    &error,
                    EvalError::Harness(HarnessError::Credential(CredentialError::InvalidKey))
                ));
                assert!(!error.to_string().contains("synthetic-padded-key"));
                return;
            }
            _ => {}
        }
        // Separate processes isolate environment from parallel tests. The
        // production helper runs before PUT, so neither case needs a server.
        for case in ["missing", "invalid"] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .arg("--exact")
                .arg("bench::runner::provision::credential_precondition_tests::namespace_precondition_refuses_missing_and_invalid_keys")
                .env(CHILD, case)
                .env_remove("BRAIN__LLM__API_KEY");
            if case == "invalid" {
                child.env("BRAIN__LLM__API_KEY", " synthetic-padded-key ");
            }
            let output = child.output().expect("start isolated precondition test");
            assert!(
                output.status.success(),
                "isolated {case} precondition test failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        }
    }
}

#[cfg(test)]
mod credential_verification_tests {
    use super::verified_credential_admits_run;
    use crate::bench::core::benchmark::EvalError;
    use brain_db_sdk::wire::types::{LlmCredentialVerifyResponse, VerifyOutcome};

    fn response(outcome: VerifyOutcome) -> LlmCredentialVerifyResponse {
        LlmCredentialVerifyResponse {
            outcome,
            provider: "openai".to_owned(),
            model: "gpt-4o-mini".to_owned(),
            detail: Some("provider said something".to_owned()),
        }
    }

    #[test]
    fn a_verified_credential_admits_the_run() {
        assert!(verified_credential_admits_run("eval-test", &response(VerifyOutcome::Ok)).is_ok());
    }

    #[test]
    fn every_unverified_outcome_refuses_the_run_and_names_the_outcome() {
        for (outcome, wire) in [
            (VerifyOutcome::Unauthorized, "unauthorized"),
            (VerifyOutcome::NotFound, "not_found"),
            (VerifyOutcome::Unreachable, "unreachable"),
            (VerifyOutcome::RefusedByPolicy, "refused_by_policy"),
            (VerifyOutcome::TlsError, "tls_error"),
            (VerifyOutcome::Timeout, "timeout"),
            (VerifyOutcome::RateLimited, "rate_limited"),
        ] {
            let error = verified_credential_admits_run("eval-test", &response(outcome))
                .expect_err("a non-ok outcome must refuse the run");
            assert!(matches!(&error, EvalError::NotAResult(_)));
            let message = error.to_string();
            assert!(message.contains("namespace 'eval-test'"), "{message}");
            assert!(message.contains(&format!("'{wire}'")), "{message}");
            assert!(message.contains("'openai'"), "{message}");
            assert!(message.contains("'gpt-4o-mini'"), "{message}");
            assert!(!message.contains("provider said something"), "{message}");
        }
    }
}
