//! What a conversation needs before it can write: a space, a data-plane key,
//! and a namespace LLM credential.
//!
//! A read-only run takes its spaces from a persisted manifest, which is
//! reusable only while it names the corpus this run describes; an ingesting
//! run mints them and lands a manifest that says so. Brain refuses every
//! write in a namespace with no LLM credential, so one is registered and
//! verified once per run, before any conversation attempts ENCODE.

use std::collections::BTreeMap;
use std::path::Path;

use tracing::{info, warn};

use crate::bench::core::benchmark::EvalError;
use crate::bench::space_manifest::{CorpusFingerprint, CorpusMismatch, SpaceManifest};
use crate::client::auth::KeyMinter;
use crate::client::harness::{BrainEvalHarness, HarnessError};
use crate::client::{CredentialError, NamespaceLlmCredential};
use brain_db_sdk::wire::types::{
    ErrorCodeWire, LlmCredentialGetRequest, LlmCredentialVerifyRequest, VerifyOutcome,
};
use brain_db_sdk::BrainError;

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

/// Resolve a loaded space manifest against the corpus this run describes.
///
/// A read-only run reuses a haystack this process never wrote: the questions
/// come from the dataset on disk NOW, the haystack came from whatever an
/// earlier process wrote THEN. Every space id in the manifest resolves
/// regardless, so a mismatch produces no error from the store — only
/// plausible-looking accuracy, published under a `DatasetBundle.sha256` this
/// run computed from bytes that never reached the store.
///
/// `allow_unverified` waives the ABSENCE of a fingerprint and nothing else.
/// A fingerprint that is present and different is always a refusal: the
/// manifest then positively states it was filled from another corpus.
///
/// # Errors
///
/// [`EvalError::Pipeline`] naming the field that differs, what each side
/// holds, and the knob or re-ingest that resolves it.
pub fn verify_reused_corpus(
    manifest: &SpaceManifest,
    corpus: &CorpusFingerprint,
    path: &Path,
    allow_unverified: bool,
) -> Result<(), EvalError> {
    match manifest.verify_for(corpus) {
        Ok(()) => Ok(()),
        Err(CorpusMismatch::Unfingerprinted) if allow_unverified => {
            warn!(
                manifest = %path.display(),
                "{} records no corpus fingerprint; reusing it anyway because \
                 {} is set — nothing in the file relates its spaces to this run's dataset",
                path.display(),
                crate::bench::config::ENV_ALLOW_UNVERIFIED_SPACES,
            );
            println!(
                "eval: WARNING — reusing UNVERIFIED spaces from {} ({}=1): no fingerprint \
                 relates them to this run's dataset",
                path.display(),
                crate::bench::config::ENV_ALLOW_UNVERIFIED_SPACES,
            );
            Ok(())
        }
        // `{e}` already names the override and its scope (a missing
        // fingerprint only, never a disagreeing one), so this wrapper adds the
        // two facts it does not carry: how to get a checkable manifest, and
        // what reusing one unverified costs. Naming the variable again here
        // read as two separate offers of the same flag.
        Err(e @ CorpusMismatch::Unfingerprinted) => Err(EvalError::Pipeline(format!(
            "read-only space manifest {}: {e}. Re-ingest with BRAIN_EVAL_PERSIST_SPACES to \
             produce a checkable manifest; reusing this one unverified makes the \
             dataset_files this run reports a claim about bytes nothing proves were ingested.",
            path.display(),
        ))),
        Err(e @ CorpusMismatch::Changed { .. }) => Err(EvalError::Pipeline(format!(
            "read-only space manifest {}: {e}. Re-ingest this corpus with \
             BRAIN_EVAL_PERSIST_SPACES=<new path>, or point BRAIN_EVAL_READ_ONLY_SPACES at \
             the manifest written for it — do not delete this one, it is the only record of \
             the corpus its spaces hold.",
            path.display(),
        ))),
    }
}

/// Write the space manifest, failing the run if it did not land.
///
/// # Errors
///
/// [`EvalError::Pipeline`] with the filesystem or refusal reason and the
/// consequence of proceeding without the manifest.
pub fn save_space_manifest(manifest: &SpaceManifest, path: &Path) -> Result<(), EvalError> {
    manifest.save(path).map_err(|e| {
        EvalError::Pipeline(format!(
            "failed to write the space manifest to {}: {e}. The ingest already ran, so \
             continuing would leave this corpus unreachable: a later \
             BRAIN_EVAL_READ_ONLY_SPACES run would find no manifest (and re-ingest on top of \
             it) or find an older one describing different spaces.",
            path.display(),
        ))
    })
}

pub async fn ensure_namespace_credential(
    harness: &BrainEvalHarness,
    namespace: &str,
) -> Result<(), EvalError> {
    let existing = harness
        .client()
        .get_llm_credential(&LlmCredentialGetRequest { act_as: None })
        .await
        .map_err(HarnessError::from)
        .map_err(EvalError::Harness)?;

    if let Some(credential) = existing.credential {
        info!(
            namespace,
            provider = %credential.provider,
            model = %credential.model,
            "namespace LLM credential already registered"
        );
    } else {
        let credential = required_namespace_credential(namespace)?;
        let request = credential.to_request(brain_db_sdk::new_id());
        let put = harness.client().put_llm_credential(&request).await;
        let response = match put.map_err(HarnessError::from) {
            Ok(response) => response,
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
        .verify_llm_credential(&LlmCredentialVerifyRequest {
            request_id: brain_db_sdk::new_id(),
            act_as: None,
        })
        .await
        .map_err(HarnessError::from)
        .map_err(EvalError::Harness)?;
    match verified.outcome {
        VerifyOutcome::Ok => Ok(()),
        VerifyOutcome::Unreachable => {
            warn!(
                namespace,
                provider = verified.provider.as_deref().unwrap_or("unspecified"),
                model = verified.model.as_deref().unwrap_or("unspecified"),
                detail_present = verified.detail.is_some(),
                "namespace LLM credential verification was inconclusive; proceeding"
            );
            Ok(())
        }
        outcome => Err(EvalError::NotAResult(format!(
            "namespace '{namespace}' LLM credential verification returned {outcome:?}; provider diagnostic text is withheld to protect the provider key"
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
    use super::*;
    use crate::bench::config::RunConfig;
    use crate::bench::report::shape::DatasetBundle;
    use std::path::PathBuf;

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
        let mut m = SpaceManifest::new("locomo", "127.0.0.1:9090").with_corpus(corpus(config));
        m.record("conv-26", [7u8; 16]);
        m
    }

    fn path() -> PathBuf {
        PathBuf::from("/out/spaces.json")
    }

    fn temp_path(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "brain_eval_runner_spaces_{}_{label}.json",
            std::process::id()
        ))
    }

    #[test]
    fn a_matching_corpus_is_reused() {
        let config = cfg(1);
        assert!(
            verify_reused_corpus(&manifest_for(&config), &corpus(&config), &path(), false).is_ok()
        );
    }

    /// Every dimension that changed what was WRITTEN has to refuse, and the
    /// message has to name it: "corpus mismatch" with no field is how an
    /// operator ends up deleting the manifest they needed.
    #[test]
    fn each_corpus_dimension_is_refused_by_name() {
        let recorded = manifest_for(&cfg(1));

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

        let cases: [(&str, CorpusFingerprint); 7] = [
            ("dataset_sha256", changed_bytes),
            ("instance_count", changed_count),
            ("benchmark", changed_benchmark),
            ("namespace", corpus(&other_ns)),
            ("selector", corpus(&filtered)),
            ("selector", corpus(&capped)),
            ("ingest_repetitions", corpus(&doubled)),
        ];
        for (field, want) in cases {
            let msg = format!(
                "{}",
                verify_reused_corpus(&recorded, &want, &path(), false).unwrap_err()
            );
            assert!(msg.contains(field), "must name {field}: {msg}");
            assert!(
                msg.contains("BRAIN_EVAL_PERSIST_SPACES")
                    || msg.contains("BRAIN_EVAL_READ_ONLY_SPACES"),
                "must say what to do about it: {msg}"
            );
        }

        // A narrowed selector must refuse even though it only ever writes a
        // SUBSET: the missing conversations would score as retrieval misses.
        let msg = format!(
            "{}",
            verify_reused_corpus(&recorded, &corpus(&one_conv), &path(), false).unwrap_err()
        );
        assert!(msg.contains("selector"), "{msg}");
    }

    /// The absence of evidence is the defect, not an inconvenience: every
    /// manifest written before fingerprinting is in this state and its space
    /// ids resolve perfectly.
    #[test]
    fn an_unfingerprinted_manifest_is_refused_by_default() {
        let mut m = SpaceManifest::new("locomo", "127.0.0.1:9090");
        m.record("conv-26", [7u8; 16]);
        let msg = format!(
            "{}",
            verify_reused_corpus(&m, &corpus(&cfg(1)), &path(), false).unwrap_err()
        );
        assert!(msg.contains("no corpus fingerprint"), "{msg}");
        assert!(
            msg.contains(crate::bench::config::ENV_ALLOW_UNVERIFIED_SPACES),
            "must name the escape hatch: {msg}"
        );
    }

    #[test]
    fn the_escape_hatch_accepts_an_unfingerprinted_manifest() {
        let mut m = SpaceManifest::new("locomo", "127.0.0.1:9090");
        m.record("conv-26", [7u8; 16]);
        assert!(verify_reused_corpus(&m, &corpus(&cfg(1)), &path(), true).is_ok());
    }

    /// The hatch waives the ABSENCE of a fingerprint and nothing else. A
    /// fingerprint that is present and different is a positive statement
    /// that the spaces hold another corpus.
    #[test]
    fn the_escape_hatch_does_not_waive_a_changed_fingerprint() {
        let want = CorpusFingerprint::for_run("locomo", &cfg(1), &[bundle("bb")], 199);
        let msg = format!(
            "{}",
            verify_reused_corpus(&manifest_for(&cfg(1)), &want, &path(), true).unwrap_err()
        );
        assert!(msg.contains("dataset_sha256"), "{msg}");
    }

    /// A manifest that did not land used to be a `warn!` and a successful
    /// run. That is the 838/419 shape in a different costume: the ingest
    /// happened, nothing addressable came out of it, and the operator was
    /// told in a log line.
    #[test]
    fn a_save_that_does_not_land_fails_the_run() {
        let target = temp_path("clobber");
        manifest_for(&cfg(1)).save(&target).expect("first save");

        let mut other = cfg(1);
        other.namespace = "eval-2".to_owned();
        let err = save_space_manifest(&manifest_for(&other), &target).unwrap_err();
        let msg = format!("{err}");
        assert!(matches!(err, EvalError::Pipeline(_)), "{msg}");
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
    #[test]
    fn an_unwritable_manifest_path_fails_the_run() {
        let blocker = temp_path("blocker");
        std::fs::write(&blocker, b"not a directory").expect("write blocker");
        let under_a_file = blocker.join("spaces.json");
        let err = save_space_manifest(&manifest_for(&cfg(1)), &under_a_file).unwrap_err();
        let msg = format!("{err}");
        assert!(matches!(err, EvalError::Pipeline(_)), "{msg}");
        assert!(msg.contains("space manifest"), "{msg}");
        let _ = std::fs::remove_file(&blocker);
    }

    /// The supported write still works, and carries the corpus the runner
    /// attached — a `save` with no fingerprint is refused by the manifest.
    #[test]
    fn the_runner_attaches_a_fingerprint_before_saving() {
        let target = temp_path("fingerprinted");
        save_space_manifest(&manifest_for(&cfg(1)), &target).expect("save");
        let loaded = SpaceManifest::load(&target).expect("load");
        assert_eq!(loaded.corpus.as_ref(), Some(&corpus(&cfg(1))));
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
