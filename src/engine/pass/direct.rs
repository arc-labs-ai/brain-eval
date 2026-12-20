//! Spaces of an admin-minted run: new spaces, or the spaces a manifest
//! recorded, each reached by a key minted through the admin plane.

use std::collections::BTreeMap;

use tracing::warn;

use super::provisioned::TargetSpaces;
use super::{ConversationPlan, CorpusLedger, PassRun, PlannedSpace};
use crate::bench::core::benchmark::EvalError;
use crate::bench::space_manifest::{CorpusFingerprint, SpaceManifest};
use crate::engine::access::ConversationAccess;
use crate::engine::provision::{ensure_namespace_credential, load_space_manifest, mint_or_cached};

/// The reused manifest, the ledger and the reuse caveats of an
/// admin-minted pass.
///
/// # Errors
/// Refuses a manifest that does not answer this corpus or names delegated
/// spaces.
pub async fn direct_corpus<'run>(
    run: &PassRun<'run>,
    corpus: CorpusFingerprint,
) -> Result<(TargetSpaces<'run>, Vec<String>), EvalError> {
    let runner = run.runner();
    let config = &runner.config;
    let endpoint = config.endpoint.to_string();
    let ledger = match &config.persist_spaces {
        Some(path) => CorpusLedger::Direct {
            manifest: Box::new(SpaceManifest::new(endpoint.clone(), corpus.clone())),
            path: path.clone(),
        },
        _ => CorpusLedger::Unrecorded,
    };
    let Some(path) = &config.read_only_spaces else {
        let spaces = TargetSpaces {
            conversations: Vec::new(),
            read_only: false,
            foreign_spaces: false,
            ledger,
            reused: None,
            held: None,
        };
        return Ok((spaces, Vec::new()));
    };
    let manifest = load_space_manifest(&runner.manifest_publisher, path.clone(), corpus).await?;
    if run
        .dataset()
        .groups()
        .keys()
        .any(|key| manifest.selector_for(key).is_some())
    {
        return Err(EvalError::Pipeline(
            "read-only: delegated spaces require a delegated service connection".into(),
        ));
    }
    let redactor = runner.redactor();
    let path_display = redactor.text(&path.display().to_string());
    println!(
        "eval: read-only mode — reusing {} spaces from {path_display} (no ingest)",
        manifest.len()
    );
    // A read-only run has no write phase, so its own report records
    // `write.drain = null` and `write` counts of zero. Whatever bounds the
    // ingesting run observed can only reach this run's reader through the
    // manifest.
    let caveats = manifest.reuse_caveats();
    for caveat in &caveats {
        println!("eval: reused-corpus caveat — {}", redactor.text(caveat));
        warn!(manifest = %path.display(), caveat = %caveat, "reused corpus caveat");
    }
    let spaces = TargetSpaces {
        conversations: Vec::new(),
        read_only: true,
        foreign_spaces: false,
        ledger,
        reused: Some(manifest),
        held: None,
    };
    Ok((spaces, caveats))
}

/// Mint one data-plane key per conversation's space, recording each new
/// space in the ledger, then check the namespace's provider credential.
///
/// # Errors
/// Refuses an admin plane that cannot mint and a namespace whose provider
/// credential cannot be registered.
pub async fn direct_conversations<'run>(
    run: &PassRun<'run>,
    reused: Option<&SpaceManifest>,
    ledger: &mut CorpusLedger,
) -> Result<Vec<ConversationPlan<'run>>, EvalError> {
    let config = &run.runner().config;
    let minter = config.key_minter();
    if let Err(e) = minter.mint(*uuid::Uuid::new_v4().as_bytes()).await {
        return Err(EvalError::Pipeline(format!(
            "preflight: cannot mint data-plane keys via the admin plane — {e}. \
             The docker-boot harness sets the admin secret automatically; for an \
             external server set BRAIN_EVAL_ADMIN_SECRET (and BRAIN_EVAL_ADMIN_PORT \
             if the admin listener is not on 9092)."
        )));
    }
    let groups = run.dataset().groups();
    let mut planned = Vec::with_capacity(groups.len());
    let mut tokens = BTreeMap::new();
    for (conv_key, idxs) in groups {
        let space = match reused {
            Some(manifest) => manifest.space_for(conv_key),
            None => Some(*uuid::Uuid::new_v4().as_bytes()),
        };
        let access = match space {
            Some(space_id) => match mint_or_cached(&minter, &mut tokens, space_id).await {
                Ok(token) => {
                    if reused.is_none() {
                        ledger.record_minted(conv_key, space_id);
                    }
                    Ok(ConversationAccess::Direct { space_id, token })
                }
                Err(error) => {
                    warn!(conversation = %conv_key, %error, "key mint failed");
                    Err("data-plane key mint failed")
                }
            },
            None => {
                warn!(conversation = %conv_key, "read-only conversation has no recorded space");
                Err("read-only: no persisted space for conversation")
            }
        };
        planned.push(ConversationPlan {
            conv_key: conv_key.clone(),
            idxs: idxs.clone(),
            space: PlannedSpace::Direct(access),
        });
    }
    if reused.is_none() {
        let first = planned.iter().find_map(|plan| match &plan.space {
            PlannedSpace::Direct(Ok(access)) => Some(access),
            _ => None,
        });
        if let Some(access) = first {
            let harness = access
                .connect(config.endpoint)
                .await
                .map_err(EvalError::Harness)?;
            let provisioned = ensure_namespace_credential(&harness, &config.namespace).await;
            if let Err(error) = harness.close().await {
                warn!(%error, "credential preflight connection close failed");
            }
            provisioned?;
        }
    }
    Ok(planned)
}
