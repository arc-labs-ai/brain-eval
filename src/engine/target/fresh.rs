//! A fresh corpus: one new space per selected conversation.
//!
//! Service provisioning names each space `eval:<run>:<pass>:<ordinal>` and
//! the delegation creates it before the first write. Dashboard provisioning
//! has the gateway create a product space named by [`space_slug`] in the
//! namespace the namespace key authorises, which must be the service's own
//! namespace; the namespace's provider credential is registered first when
//! it has none. A created dashboard space is recorded in the conversation's
//! journal, so a resumed run reopens it instead of creating another.

use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::bench::core::benchmark::EvalError;
use crate::bench::datasets::ContentDigest;
use crate::bench::space_manifest::{ConversationIngest, SpaceManifest};
use crate::client::drain::DrainBarrierStats;
use crate::client::gateway::ProductNamespace;
use crate::config::{ConfigError, RunConfig};
use crate::domain::{FreshCorpus, IngestScope, Provider, Provisioning, RunTarget};
use crate::engine::manifest_publication::{ManifestPublisher, PublicationReceipt};
use crate::engine::provision::save_space_manifest;
use crate::run::{RunId, SpaceJournal};

use super::{
    bound_secret, CreatedSpace, OpenedSpace, PassScope, PreparedSpaces, SpacePlan, SpaceSource,
};

/// The longest space name the gateway accepts.
const GATEWAY_SLUG_BYTES: usize = 63;
/// Journal evidence holding a conversation's created dashboard space.
const PRODUCT_SPACE_EVIDENCE: &str = "product-space.json";

/// Spaces the run creates.
#[derive(Clone)]
pub struct FreshSource {
    product: Option<ProductNamespace>,
    record: Option<PathBuf>,
    ingest: IngestScope,
}

impl FreshSource {
    /// The source of `corpus`; `product` is the dashboard provisioner of a
    /// dashboard-provisioned corpus.
    #[must_use]
    pub fn new(corpus: &FreshCorpus, product: Option<ProductNamespace>) -> Self {
        Self {
            product,
            record: corpus.record().map(|path| path.as_path().to_owned()),
            ingest: corpus.ingest(),
        }
    }

    /// The same corpus, recorded at `manifest` for the passes that read it
    /// again.
    #[must_use]
    pub fn recording(&self, manifest: PathBuf) -> Self {
        Self {
            record: Some(manifest),
            ..self.clone()
        }
    }

    /// The recorder of the conversation → space map, when the corpus is
    /// recorded for later runs.
    ///
    /// # Errors
    /// Refuses a corpus namespace a delegated manifest cannot hold.
    pub fn recorder(&self, scope: &PassScope<'_>) -> Result<Option<CorpusRecorder>, EvalError> {
        let Some(path) = &self.record else {
            return Ok(None);
        };
        let manifest = SpaceManifest::new_delegated(scope.endpoint, scope.corpus.clone())
            .map_err(|error| EvalError::Pipeline(error.to_string()))?;
        Ok(Some(CorpusRecorder {
            path: path.clone(),
            manifest,
        }))
    }
}

impl SpaceSource for FreshSource {
    fn ingest(&self) -> Option<IngestScope> {
        Some(self.ingest)
    }

    async fn prepare(
        &self,
        scope: &PassScope<'_>,
        conversations: &[&str],
    ) -> Result<PreparedSpaces, EvalError> {
        let mut spaces = Vec::with_capacity(conversations.len());
        let Some(product) = &self.product else {
            for (ordinal, conversation) in conversations.iter().enumerate() {
                let selector = format!("eval:{}:{}:{ordinal}", scope.run, scope.pass);
                spaces.push(((*conversation).to_owned(), SpacePlan::Create(selector)));
            }
            return Ok(PreparedSpaces {
                spaces,
                caveats: Vec::new(),
                held: None,
            });
        };
        product
            .verify_namespace(scope.service)
            .await
            .map_err(EvalError::Harness)?;
        product
            .ensure_provider()
            .await
            .map_err(EvalError::Pipeline)?;
        let mut slugs = BTreeSet::new();
        for conversation in conversations {
            let slug = space_slug(scope.benchmark, conversation, scope.pass.get(), scope.run);
            if slug.len() > GATEWAY_SLUG_BYTES || !slugs.insert(slug.clone()) {
                return Err(EvalError::Pipeline(format!(
                    "conversation {conversation} cannot be assigned a unique product space slug"
                )));
            }
            spaces.push(((*conversation).to_owned(), SpacePlan::Product(slug)));
        }
        Ok(PreparedSpaces {
            spaces,
            caveats: Vec::new(),
            held: None,
        })
    }

    async fn open(
        &self,
        plan: SpacePlan,
        journal: Option<&SpaceJournal>,
    ) -> Result<OpenedSpace, EvalError> {
        let (SpacePlan::Product(slug), Some(product)) = (&plan, &self.product) else {
            return plan.open_delegated();
        };
        let evidence = PRODUCT_SPACE_EVIDENCE.to_owned();
        let selector = match journal {
            Some(journal) => match journal.find::<String>(evidence.clone()).await? {
                Some(selector) => selector,
                None => {
                    let selector = product
                        .create_space(slug)
                        .await
                        .map_err(EvalError::Pipeline)?;
                    journal.save_evidence(evidence, selector).await?
                }
            },
            None => product
                .create_space(slug)
                .await
                .map_err(EvalError::Pipeline)?,
        };
        Ok(OpenedSpace {
            created: Some(CreatedSpace::Product {
                slug: slug.clone(),
                selector: selector.clone(),
            }),
            selector,
            create: false,
        })
    }
}

impl FreshSource {
    /// Delete a dashboard space this run created.
    ///
    /// # Errors
    /// Refuses a source with no dashboard provisioner and a gateway refusal.
    pub async fn delete_product_space(&self, slug: &str) -> Result<(), String> {
        let product = self
            .product
            .as_ref()
            .ok_or("the run's target has no dashboard provisioner")?;
        product.delete_space(slug).await
    }
}

/// The conversation → space map of a recorded fresh corpus, published once
/// the corpus is written.
pub struct CorpusRecorder {
    path: PathBuf,
    manifest: SpaceManifest,
}

impl CorpusRecorder {
    /// A recorder filling `manifest`, published nowhere.
    #[cfg(test)]
    pub fn fixture(manifest: SpaceManifest) -> Self {
        Self {
            path: PathBuf::from("unused-manifest.json"),
            manifest,
        }
    }

    /// The manifest being filled.
    #[cfg(test)]
    pub const fn manifest(&self) -> &SpaceManifest {
        &self.manifest
    }

    /// Record the selector a conversation was written under.
    ///
    /// # Errors
    /// Refuses a blank selector.
    pub fn record_space(&mut self, conversation: &str, selector: String) -> Result<(), EvalError> {
        self.manifest
            .record_delegated(conversation, selector)
            .map(|_| ())
            .map_err(|error| EvalError::Pipeline(error.to_string()))
    }

    /// Whether a space is recorded for the conversation.
    #[must_use]
    pub fn holds(&self, conversation: &str) -> bool {
        self.manifest.space_for(conversation).is_some()
    }

    /// Record what a conversation's ingest achieved.
    pub fn record_ingest(&mut self, conversation: &str, ingest: ConversationIngest) {
        self.manifest.record_ingest(conversation, ingest);
    }

    /// Record the drain verdict of the write phase.
    pub fn record_drain(&mut self, drain: DrainBarrierStats) {
        self.manifest.record_drain(drain);
    }

    /// Publish the manifest durably.
    ///
    /// # Errors
    /// Refuses a busy publisher and a filesystem failure; completion is
    /// unconfirmed after a failure.
    pub async fn publish(
        self,
        publisher: &ManifestPublisher,
    ) -> Result<PublicationReceipt, EvalError> {
        save_space_manifest(publisher, self.manifest, self.path).await
    }
}

/// The dashboard provisioner of a dashboard-provisioned fresh run, with the
/// proxy endpoint it registers for a namespace that has no provider
/// credential.
///
/// # Errors
/// Refuses an unbound key variable and a gateway client that cannot be built.
pub fn product_namespace(config: &RunConfig) -> Result<Option<ProductNamespace>, ConfigError> {
    let RunTarget::Fresh(fresh) = config.target() else {
        return Ok(None);
    };
    let Provisioning::Dashboard { namespace_key } = fresh.provisioning() else {
        return Ok(None);
    };
    let key = bound_secret(config, "target.namespace_key_env", namespace_key)?.clone();
    let proxy = config
        .providers()
        .get(Provider::Proxy)
        .map(|proxy| {
            let key = bound_secret(config, Provider::Proxy.key_setting(), proxy.key())?;
            Ok::<_, ConfigError>((proxy.base().clone(), key.clone()))
        })
        .transpose()?;
    let gateway = config.connection().gateway_url().as_url().clone();
    ProductNamespace::new(gateway, key, proxy)
        .map(Some)
        .map_err(|error| ConfigError::new("brain.gateway_url", error))
}

/// The gateway space name of a conversation's dashboard space:
/// `eval-<suite>-<conversation>-<run>[-p<pass>]`, at most 63 bytes.
///
/// A conversation id that is not a valid name, or does not fit, is replaced
/// by `.h-<label>-<digest>`, so distinct conversations keep distinct names.
#[must_use]
pub fn space_slug(suite: &str, conversation: &str, pass: usize, run_id: RunId) -> String {
    let run_id = run_id.to_string().replace('-', "");
    let run_id = if pass == 1 {
        run_id
    } else {
        format!("{run_id}-p{pass}")
    };
    let stem = conversation;
    let prefix = format!("eval-{suite}-");
    let capacity = GATEWAY_SLUG_BYTES.saturating_sub(prefix.len() + run_id.len() + 1);
    let valid = |byte: u8| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'.' | b'_')
    };
    const HASHED: &str = ".h-";
    let name = if stem.len() <= capacity
        && stem.bytes().all(valid)
        && !stem.is_empty()
        && !stem.starts_with(HASHED)
    {
        stem.to_owned()
    } else {
        let digest = ContentDigest::from_bytes(stem.as_bytes()).into_hex();
        let suffix = &digest[..capacity.saturating_sub(HASHED.len()).min(12)];
        let label = stem
            .bytes()
            .filter(|byte| valid(*byte))
            .take(capacity.saturating_sub(HASHED.len() + suffix.len() + 1))
            .map(char::from)
            .collect::<String>();
        if label.is_empty() {
            format!("{HASHED}{suffix}")
        } else {
            format!("{HASHED}{label}-{suffix}")
        }
    };
    format!("{prefix}{name}-{run_id}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_slugs_keep_the_run_identity_and_distinguish_normalized_conversations() {
        let id = "019bbaee-53f0-7f58-abc3-aba9a9bcaa76".parse().unwrap();
        assert_eq!(
            space_slug("locomo", "conv-42", 1, id),
            "eval-locomo-conv-42-019bbaee53f07f58abc3aba9a9bcaa76"
        );
        let hashed = space_slug("beam", "foo?", 1, id);
        let name = hashed
            .strip_prefix("eval-beam-")
            .unwrap()
            .strip_suffix("-019bbaee53f07f58abc3aba9a9bcaa76")
            .unwrap();
        assert_ne!(hashed, space_slug("beam", name, 1, id));
        let one = space_slug(
            "longmemeval-s",
            "conversation-with-a-long-x-identifier",
            1,
            id,
        );
        let two = space_slug(
            "longmemeval-s",
            "conversation-with-a-long-y-identifier",
            1,
            id,
        );
        assert!(one.len() <= 63);
        assert_ne!(one, two);
        assert_ne!(
            space_slug("locomo", "foo-p2", 1, id),
            space_slug("locomo", "foo", 2, id)
        );
        assert_ne!(
            space_slug("locomo", "conv-42", 1, id),
            space_slug("locomo", "conv-42", 2, id)
        );
    }
}
