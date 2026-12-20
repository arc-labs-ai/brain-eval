//! Corpus identity — what an ingest covered, which bytes it wrote, and
//! whether a recorded corpus is the one a reusing run asked for.
//!
//! What the fingerprint deliberately EXCLUDES is as load-bearing as what
//! it includes: read-path knobs (`max_results`, judge model, arms) must
//! not enter it, because varying them over one corpus is the entire
//! purpose of read-only reuse. Only inputs that changed what was WRITTEN
//! belong here.

use serde::{Deserialize, Serialize};

use super::{CorpusMismatch, SpaceManifest};
use crate::bench::config::RunConfig;
use crate::bench::report::shape::DatasetBundle;
use crate::domain::{Answerability, TurnCap};

/// The knobs that decide WHICH instances an ingest covers.
///
/// Grouped because they are one question — "what was in scope?" — and
/// because each of them, left out, lets a narrower corpus stand in for a
/// wider one: the manifest resolves, the missing conversations simply score
/// as retrieval failures.
#[derive(Debug, Clone, Copy, Default)]
pub struct CorpusSelector<'a> {
    /// `question_types` filter, or `None` for every type.
    pub question_types: Option<&'a [String]>,
    /// `max_questions` cap, or `None` for every question.
    pub max_questions: Option<usize>,
    /// `only_conversation` selector, or `None` for every conversation.
    pub only_conversation: Option<&'a str>,
    /// Exact question IDs to include.
    pub question_ids: Option<&'a [String]>,
    /// Number of filtered questions to skip in source order.
    pub offset: usize,
    /// How many turns of each conversation are ingested. A capped corpus
    /// holds a prefix of each conversation, so it never stands in for an
    /// uncapped one.
    pub turns: TurnCap,
    /// Whether only questions the ingested turns answer are selected.
    pub answerable: Answerability,
}

impl<'a> CorpusSelector<'a> {
    /// Resolve selection from the same config used to prepare the dataset.
    #[must_use]
    pub fn from_config(config: &'a RunConfig) -> Self {
        Self {
            question_types: config.question_types.as_deref(),
            max_questions: config.max_questions,
            only_conversation: config.only_conversation.as_deref(),
            question_ids: config.question_ids(),
            offset: config.question_offset(),
            turns: config.turn_cap,
            answerable: config.answerable,
        }
    }

    /// Unambiguous identity for comparing prepared inputs.
    #[must_use]
    pub fn section_identity(&self) -> String {
        let sorted = |items: Option<&[String]>| {
            items.map(|items| {
                let mut items = items.to_vec();
                items.sort_unstable();
                items.dedup();
                items
            })
        };
        let mut identity = format!(
            "section={}",
            serde_json::json!([
                sorted(self.question_types),
                self.max_questions,
                self.only_conversation,
                sorted(self.question_ids),
                self.offset,
            ])
        );
        if let TurnCap::First(turns) = self.turns {
            identity.push_str(&format!(";turns={turns}"));
        }
        if self.answerable == Answerability::FromIngested {
            identity.push_str(";answerable");
        }
        identity
    }
}

/// Identity of the corpus a set of persisted spaces was filled from.
///
/// Recorded by the ingesting run, compared by the reusing run
/// ([`SpaceManifest::verify_for`]). Each field is here because changing it
/// changes the haystack while leaving the space ids — and therefore every
/// published number — looking untouched.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorpusFingerprint {
    /// Benchmark id (e.g. `locomo`). Benchmarks derive conversation keys
    /// independently, so two of them can mint the same key for different
    /// data; without this field a cross-benchmark reuse resolves to a real
    /// space holding the wrong conversation.
    pub benchmark: String,
    /// Tenant namespace the data-plane keys were minted into. A space id is
    /// only meaningful inside its namespace: reusing a manifest under a
    /// different one addresses a space that exists but is empty, which
    /// reads as "retrieval failed" rather than as a configuration error.
    pub namespace: String,
    /// Lowercase SHA-256 hex over every loaded dataset bundle's path, size
    /// and content hash. Hashed from the same [`DatasetBundle`] values the report
    /// publishes in its comparability block, so a mismatch here and a
    /// changed `sha256` there can never disagree.
    pub dataset_sha256: String,
    /// The bundle paths that went into [`Self::dataset_sha256`]. Carried
    /// only so a mismatch can say WHICH files it is talking about.
    pub dataset_paths: Vec<String>,
    /// The instance filter in force during ingest — see
    /// [`CorpusSelector`]. A filtered ingest reused by an unfiltered run is
    /// a corpus with holes in it.
    pub selector: String,
    /// Instances loaded after filtering. A cheap integrity digit: it moves
    /// when the dataset grows even if a loader change leaves the file
    /// hashes alone.
    pub instance_count: usize,
    /// `repetitions` the ingest ran with. Above 1 an ingest stores every
    /// turn once PER repetition — measured: 838 memories for 419 distinct
    /// turns — and nothing downstream can tell that corpus from a clean
    /// one. `runner::guard_repetitions` now refuses the combination, but
    /// corpora persisted before it exists are still on disk.
    pub ingest_repetitions: usize,
}

impl CorpusFingerprint {
    /// Fingerprint the inputs of an ingesting run.
    ///
    /// `bundles` are the report's own [`DatasetBundle`] values, so the
    /// manifest's notion of "this corpus" is byte-identical to the one the
    /// published report attributes its numbers to.
    #[must_use]
    pub fn new(
        benchmark: impl Into<String>,
        namespace: impl Into<String>,
        bundles: &[DatasetBundle],
        selector: &CorpusSelector<'_>,
        instance_count: usize,
        ingest_repetitions: usize,
    ) -> Self {
        let mut rows: Vec<String> = bundles
            .iter()
            .map(|b| format!("{}|{}|{}", b.path, b.size_bytes, b.sha256))
            .collect();
        // Bundle order is loader-dependent and carries no meaning, so sort
        // before hashing: a reordered `dataset_files` must not read as a
        // different corpus.
        rows.sort();
        let dataset_sha256 =
            crate::bench::datasets::ContentDigest::from_bytes(rows.join("\n").as_bytes())
                .into_hex();
        let mut dataset_paths: Vec<String> = bundles.iter().map(|b| b.path.clone()).collect();
        dataset_paths.sort();
        Self {
            benchmark: benchmark.into(),
            namespace: namespace.into(),
            dataset_sha256,
            dataset_paths,
            selector: selector_label(selector),
            instance_count,
            ingest_repetitions,
        }
    }

    /// Fingerprint an ingesting run from its own config.
    ///
    /// The form the runner uses. Reading the knobs off [`RunConfig`] rather
    /// than taking them one by one is deliberate: a knob added to the
    /// config that shapes an ingest is then one edit away from entering the
    /// fingerprint, instead of silently staying out of it.
    #[must_use]
    pub fn for_run(
        benchmark: impl Into<String>,
        config: &RunConfig,
        bundles: &[DatasetBundle],
        instance_count: usize,
    ) -> Self {
        Self::new(
            benchmark,
            config.namespace.clone(),
            bundles,
            &CorpusSelector::from_config(config),
            instance_count,
            config.repetitions,
        )
    }
}

fn validate_fingerprint(
    fingerprint: &CorpusFingerprint,
    identity: &'static str,
) -> Result<(), CorpusMismatch> {
    for (field, value) in [
        ("benchmark", fingerprint.benchmark.as_str()),
        ("namespace", fingerprint.namespace.as_str()),
        ("selector", fingerprint.selector.as_str()),
    ] {
        if value.trim().is_empty() {
            return Err(CorpusMismatch::InvalidIdentity {
                identity,
                field,
                requirement: "must be nonempty",
            });
        }
    }
    let digest = &fingerprint.dataset_sha256;
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(CorpusMismatch::InvalidIdentity {
            identity,
            field: "dataset_sha256",
            requirement: "must be 64 lowercase hexadecimal characters",
        });
    }
    Ok(())
}

/// Check the recorded fingerprint and its agreement with the manifest benchmark.
pub fn validate_corpus(manifest: &SpaceManifest) -> Result<(), CorpusMismatch> {
    validate_fingerprint(&manifest.corpus, "recorded corpus")?;
    if manifest.benchmark != manifest.corpus.benchmark {
        return Err(CorpusMismatch::InvalidIdentity {
            identity: "manifest",
            field: "benchmark",
            requirement: "must match corpus.benchmark",
        });
    }
    Ok(())
}

impl SpaceManifest {
    /// Whether this manifest's corpus is the one `want` describes.
    ///
    /// The check a read-only run owes its reader: the space ids resolve
    /// either way, so a mismatch is not an error the store will raise. It
    /// surfaces only as plausible-looking accuracy taken off the wrong
    /// haystack.
    ///
    /// # Errors
    ///
    /// [`CorpusMismatch`] naming an invalid identity field or the first
    /// field that differs between the recorded and requested fingerprints.
    pub fn verify_for(&self, want: &CorpusFingerprint) -> Result<(), CorpusMismatch> {
        validate_corpus(self)?;
        validate_fingerprint(want, "requested corpus")?;
        let have = &self.corpus;
        let changed =
            |field, recorded: &dyn std::fmt::Display, requested: &dyn std::fmt::Display| {
                CorpusMismatch::Changed {
                    field,
                    recorded: recorded.to_string(),
                    requested: requested.to_string(),
                }
            };
        if have.benchmark != want.benchmark {
            return Err(changed("benchmark", &have.benchmark, &want.benchmark));
        }
        if have.namespace != want.namespace {
            return Err(changed("namespace", &have.namespace, &want.namespace));
        }
        if have.dataset_sha256 != want.dataset_sha256 {
            return Err(CorpusMismatch::Changed {
                field: "dataset_sha256",
                recorded: format!(
                    "{} over {}",
                    have.dataset_sha256,
                    paths_label(&have.dataset_paths)
                ),
                requested: format!(
                    "{} over {}",
                    want.dataset_sha256,
                    paths_label(&want.dataset_paths)
                ),
            });
        }
        if have.selector != want.selector {
            return Err(changed("selector", &have.selector, &want.selector));
        }
        if have.instance_count != want.instance_count {
            return Err(changed(
                "instance_count",
                &have.instance_count,
                &want.instance_count,
            ));
        }
        if have.ingest_repetitions != want.ingest_repetitions {
            return Err(changed(
                "ingest_repetitions",
                &have.ingest_repetitions,
                &want.ingest_repetitions,
            ));
        }
        Ok(())
    }
}

/// The instance filter as one comparable string. Question types are sorted
/// because the set, not the order, selects instances.
fn selector_label(selector: &CorpusSelector<'_>) -> String {
    if selector.offset != 0 || selector.question_ids.is_some() {
        return selector.section_identity();
    }
    let types = match selector.question_types {
        Some(types) if !types.is_empty() => {
            let mut sorted: Vec<&str> = types.iter().map(String::as_str).collect();
            sorted.sort_unstable();
            sorted.join(",")
        }
        _ => "all".to_owned(),
    };
    let questions = selector
        .max_questions
        .map_or_else(|| "all".to_owned(), |n| n.to_string());
    let conversation = selector.only_conversation.unwrap_or("all");
    let mut label = format!("types={types};questions={questions};conversation={conversation}");
    if let TurnCap::First(turns) = selector.turns {
        label.push_str(&format!(";turns={turns}"));
    }
    if selector.answerable == Answerability::FromIngested {
        label.push_str(";answerable");
    }
    label
}

/// Dataset paths for a mismatch message, abbreviated past the first few.
fn paths_label(paths: &[String]) -> String {
    match paths.len() {
        0 => "no dataset files".to_owned(),
        1..=3 => paths.join(", "),
        n => format!("{} and {} more file(s)", paths[..3].join(", "), n - 3),
    }
}

#[cfg(test)]
mod tests {
    use super::super::fixtures::{bundle, fingerprint, manifest};
    use super::*;

    // ---- corpus identity ----

    #[test]
    fn the_same_inputs_fingerprint_identically() {
        assert_eq!(fingerprint(), fingerprint());
    }

    /// Bundle order is a loader detail, not a corpus difference.
    #[test]
    fn bundle_order_does_not_change_the_fingerprint() {
        let a = CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("one.json", "aa"), bundle("two.json", "bb")],
            &CorpusSelector::default(),
            2,
            1,
        );
        let b = CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("two.json", "bb"), bundle("one.json", "aa")],
            &CorpusSelector::default(),
            2,
            1,
        );
        assert_eq!(a, b);
    }

    /// Question-type order is a set, not a sequence.
    #[test]
    fn question_type_order_does_not_change_the_fingerprint() {
        let types_a = ["temporal".to_owned(), "single_hop".to_owned()];
        let types_b = ["single_hop".to_owned(), "temporal".to_owned()];
        let label = |types: &[String]| {
            selector_label(&CorpusSelector {
                question_types: Some(types),
                ..CorpusSelector::default()
            })
        };
        assert_eq!(label(&types_a), label(&types_b));
    }

    /// Every selector dimension has to reach the label, or a narrower
    /// ingest can stand in for a wider one.
    #[test]
    fn each_selector_dimension_changes_the_label() {
        let base = selector_label(&CorpusSelector::default());
        let types = ["single_hop".to_owned()];
        let ids = ["question-1".to_owned()];
        for narrowed in [
            CorpusSelector {
                question_types: Some(&types),
                ..CorpusSelector::default()
            },
            CorpusSelector {
                max_questions: Some(50),
                ..CorpusSelector::default()
            },
            CorpusSelector {
                only_conversation: Some("conv-26"),
                ..CorpusSelector::default()
            },
            CorpusSelector {
                question_ids: Some(&ids),
                ..CorpusSelector::default()
            },
            CorpusSelector {
                offset: 1,
                ..CorpusSelector::default()
            },
        ] {
            assert_ne!(selector_label(&narrowed), base, "{narrowed:?}");
        }
    }

    #[test]
    fn section_identity_preserves_id_boundaries_and_ignores_list_order() {
        let label = |ids: &[String]| {
            selector_label(&CorpusSelector {
                question_ids: Some(ids),
                ..CorpusSelector::default()
            })
        };
        assert_eq!(
            label(&["a".into(), "b".into()]),
            label(&["b".into(), "a".into()])
        );
        assert_ne!(label(&["a".into(), "b".into()]), label(&["a,b".into()]));
        let unfiltered = CorpusSelector::default();
        let named_all = CorpusSelector {
            only_conversation: Some("all"),
            ..unfiltered
        };
        assert_ne!(unfiltered.section_identity(), named_all.section_identity());
    }

    /// The runner's entry point must produce exactly what the explicit
    /// constructor does, or the check passes in tests and not in a run.
    #[test]
    fn the_config_form_matches_the_explicit_form() {
        let mut config = RunConfig::repetition_fixture(
            "127.0.0.1:9090".parse().unwrap(),
            1,
            crate::bench::config::RepeatScope::Read,
            None,
            None,
        );
        config.namespace = "eval".to_owned();
        let bundles = [bundle("locomo/locomo10.json", "aa")];
        assert_eq!(
            CorpusFingerprint::for_run("locomo", &config, &bundles, 199),
            fingerprint()
        );
    }

    /// An ingest of one conversation must not verify against a full run:
    /// the manifest covers one space and the other 25 questions would score
    /// as retrieval failures.
    #[test]
    fn a_single_conversation_ingest_does_not_verify_against_a_full_run() {
        let one = CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("locomo/locomo10.json", "aa")],
            &CorpusSelector {
                only_conversation: Some("conv-26"),
                ..CorpusSelector::default()
            },
            199,
            1,
        );
        let m = SpaceManifest::new("127.0.0.1:9090", one);
        assert!(matches!(
            m.verify_for(&fingerprint()).unwrap_err(),
            CorpusMismatch::Changed {
                field: "selector",
                ..
            }
        ));
    }

    #[test]
    fn a_matching_corpus_verifies() {
        assert_eq!(manifest().verify_for(&fingerprint()), Ok(()));
    }

    #[test]
    fn matching_selected_corpus_with_no_instances_or_bundles_verifies() {
        let selected = CorpusFingerprint::new(
            "beam",
            "eval",
            &[],
            &CorpusSelector {
                max_questions: Some(0),
                only_conversation: Some("conv;questions=3"),
                ..CorpusSelector::default()
            },
            0,
            1,
        );
        let m = SpaceManifest::new("127.0.0.1:9090", selected.clone());
        assert_eq!(m.benchmark, "beam");
        assert_eq!(m.verify_for(&selected), Ok(()));
    }

    #[test]
    fn an_invalid_requested_fingerprint_is_refused_before_comparison() {
        let mut want = fingerprint();
        want.selector.clear();
        assert!(matches!(
            manifest().verify_for(&want).unwrap_err(),
            CorpusMismatch::InvalidIdentity {
                identity: "requested corpus",
                field: "selector",
                ..
            }
        ));
    }

    /// The headline case: same benchmark, same questions, different dataset
    /// bytes. Every space id still resolves, so only this check can catch it.
    #[test]
    fn a_changed_dataset_file_is_refused() {
        let want = CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("locomo/locomo10.json", "bb")],
            &CorpusSelector::default(),
            199,
            1,
        );
        let err = manifest().verify_for(&want).unwrap_err();
        assert!(
            matches!(
                &err,
                CorpusMismatch::Changed {
                    field: "dataset_sha256",
                    ..
                }
            ),
            "{err:?}"
        );
        assert!(err.to_string().contains("locomo/locomo10.json"), "{err}");
    }

    #[test]
    fn a_different_benchmark_is_refused() {
        let mut want = fingerprint();
        want.benchmark = "longmemeval-s".to_owned();
        assert!(matches!(
            manifest().verify_for(&want).unwrap_err(),
            CorpusMismatch::Changed {
                field: "benchmark",
                ..
            }
        ));
    }

    #[test]
    fn a_different_namespace_is_refused() {
        let mut want = fingerprint();
        want.namespace = "eval-2".to_owned();
        assert!(matches!(
            manifest().verify_for(&want).unwrap_err(),
            CorpusMismatch::Changed {
                field: "namespace",
                ..
            }
        ));
    }

    /// A filtered ingest reused by an unfiltered run: the manifest only
    /// covers the conversations the filter let through.
    #[test]
    fn a_different_question_filter_is_refused() {
        let filtered = CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("locomo/locomo10.json", "aa")],
            &CorpusSelector {
                question_types: Some(&["single_hop".to_owned()]),
                ..CorpusSelector::default()
            },
            32,
            1,
        );
        let m = SpaceManifest::new("127.0.0.1:9090", filtered);
        let err = m.verify_for(&fingerprint()).unwrap_err();
        assert!(
            matches!(
                &err,
                CorpusMismatch::Changed {
                    field: "selector",
                    ..
                }
            ),
            "{err:?}"
        );
    }

    #[test]
    fn a_duplicating_multi_repetition_ingest_is_refused() {
        let doubled = CorpusFingerprint::new(
            "locomo",
            "eval",
            &[bundle("locomo/locomo10.json", "aa")],
            &CorpusSelector::default(),
            199,
            3,
        );
        let m = SpaceManifest::new("127.0.0.1:9090", doubled);
        assert!(matches!(
            m.verify_for(&fingerprint()).unwrap_err(),
            CorpusMismatch::Changed {
                field: "ingest_repetitions",
                ..
            }
        ));
    }

    #[test]
    fn a_missing_fingerprint_is_refused_before_reuse_verification() {
        let mut value = serde_json::to_value(manifest()).unwrap();
        value.as_object_mut().unwrap().remove("corpus");
        assert!(serde_json::from_value::<SpaceManifest>(value).is_err());
    }
}
