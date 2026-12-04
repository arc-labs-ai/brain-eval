//! What a reusing run must be told about the ingest behind its corpus.

use super::SpaceManifest;
use crate::client::drain::DrainVerdict;

impl SpaceManifest {
    /// Facts about the ingest that bound what any figure off this corpus is
    /// worth. Empty when the ingest was clean and fully attested.
    ///
    /// These are not reuse refusals: the corpus is the right one, it is
    /// just incomplete or unproven, and a reader of the read-only report
    /// has no other way to learn that — its own `write` block is empty by
    /// construction.
    #[must_use]
    pub fn reuse_caveats(&self) -> Vec<String> {
        let mut out = Vec::new();
        match &self.ingest_drain {
            Some(drain) if drain.verdict == Some(DrainVerdict::DeclaredStagesUnconfirmedAtRead) => {
                out.push(format!(
                    "the ingest that filled these spaces recorded that {}",
                    DrainVerdict::DeclaredStagesUnconfirmedAtRead.as_str()
                ));
            }
            Some(drain) if drain.verdict == Some(DrainVerdict::Unobserved) => {
                out.push(DrainVerdict::Unobserved.as_str().to_owned());
            }
            Some(drain) if !drain.flushed => {
                // `None` counters mean no scrape ever succeeded. Printing `0`
                // for them re-flattens the exact ambiguity the `Option`s
                // removed: a reader cannot tell a server that wrote nothing
                // from a metrics endpoint that was never reachable. The
                // verdict is what separates the two, so it goes in the
                // message rather than being inferred from the counters.
                let counters = (drain.extractor_items_written, drain.statement_rows_embedded);
                let observed = match counters {
                    (Some(items), Some(rows)) => format!(
                        "{items} extractor item(s) written, {rows} statement row(s) embedded"
                    ),
                    _ => "no counters were read at all".to_owned(),
                };
                let why = drain
                    .verdict
                    .map_or("the ingesting run did not record why", DrainVerdict::as_str);
                out.push(format!(
                    "the ingest that filled these spaces never proved its write path \
                     settled — {why} ({observed}); every figure taken off this corpus is \
                     a floor, not a measurement"
                ));
            }
            Some(_) => {}
            None => out.push(
                "the ingesting run recorded no drain verdict, so nothing attests that \
                 extraction had finished when this corpus stopped being written"
                    .to_owned(),
            ),
        }
        let failed = self.ingest.values().filter(|i| i.failed).count();
        if failed > 0 {
            out.push(format!(
                "{failed} conversation(s) failed to ingest but kept their space id, so their \
                 questions are scored against an empty or partial haystack"
            ));
        }
        let empty = self
            .ingest
            .values()
            .filter(|i| !i.failed && i.attempted > 0 && i.stored == 0)
            .count();
        if empty > 0 {
            out.push(format!(
                "{empty} conversation(s) stored nothing despite attempting writes"
            ));
        }
        let unattested = self
            .spaces
            .keys()
            .filter(|key| !self.ingest.contains_key(*key))
            .count();
        if unattested > 0 {
            out.push(format!(
                "{unattested} of {} conversation(s) carry a space id with no recorded ingest \
                 outcome; a space id is minted BEFORE the first write, so it alone does not \
                 show the haystack was filled",
                self.spaces.len()
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::fixtures::manifest;
    use super::super::ConversationIngest;
    use super::*;
    use crate::bench::report::run_report::DrainBarrierStats;

    // ---- ingest attestation ----

    #[test]
    fn a_clean_fully_attested_ingest_has_no_caveats() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats {
            extractor_items_written: Some(675),
            statement_rows_embedded: Some(370),
            flushed: true,
            ..DrainBarrierStats::default()
        });
        m.record_ingest(
            "conv-26",
            ConversationIngest {
                attempted: 419,
                stored: 419,
                failed: false,
            },
        );
        assert_eq!(m.reuse_caveats(), Vec::<String>::new());
    }

    /// The reports in `reports/conv26-llmjudge*` are read-only runs off an
    /// ingest whose `write.drain.flushed` was false. Their own write block
    /// is empty, so the caveat has to travel in the manifest.
    #[test]
    fn an_unsettled_ingest_drain_is_carried_to_the_reusing_run() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats {
            extractor_items_written: Some(5315),
            statement_rows_embedded: Some(369),
            flushed: false,
            ..DrainBarrierStats::default()
        });
        m.record_ingest(
            "conv-26",
            ConversationIngest {
                attempted: 419,
                stored: 419,
                failed: false,
            },
        );
        let caveats = m.reuse_caveats();
        assert_eq!(caveats.len(), 1, "{caveats:?}");
        assert!(caveats[0].contains("never proved its write path settled"));
        assert!(
            caveats[0].contains("5315 extractor item(s) written, 369 statement row(s) embedded")
        );
        assert!(caveats[0].contains("a floor, not a measurement"));
    }

    #[test]
    fn an_unobserved_ingest_drain_reports_only_the_observation_gap() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats {
            verdict: Some(DrainVerdict::Unobserved),
            ..DrainBarrierStats::default()
        });
        m.record_ingest(
            "conv-26",
            ConversationIngest {
                attempted: 419,
                stored: 419,
                failed: false,
            },
        );
        assert_eq!(m.reuse_caveats(), ["write-path settlement was unobserved"]);
    }

    #[test]
    fn replay_carries_unconfirmed_ack_completion_as_a_corpus_caveat() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats::declared_stages_unconfirmed_at_read());
        m.record_ingest(
            "conv-26",
            ConversationIngest {
                attempted: 1,
                stored: 1,
                failed: false,
            },
        );
        let serialized = serde_json::to_value(m).expect("serialize manifest");
        let m: SpaceManifest = serde_json::from_value(serialized).expect("reuse manifest");
        let caveats = m.reuse_caveats();
        assert_eq!(caveats.len(), 1);
        assert!(caveats[0].contains("completion was unattested when reads started"));
        assert!(caveats[0].contains("declared Ack stages remained unconfirmed"));
        assert!(!caveats[0].contains("floor"));
    }

    /// A wait that never reached the metrics endpoint measured nothing, and
    /// the caveat has to read that way. Printing the counters as `0` puts a
    /// measured idle server where there is no measurement at all — the
    /// confusion `Option` on those fields exists to remove.
    #[test]
    fn an_unscraped_ingest_drain_reports_no_counters_rather_than_zeros() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats {
            extractor_items_written: None,
            statement_rows_embedded: None,
            flushed: false,
            verdict: Some(DrainVerdict::NeverScraped),
        });
        let caveats = m.reuse_caveats();
        let unsettled = caveats
            .iter()
            .find(|c| c.contains("never proved its write path settled"))
            .unwrap_or_else(|| panic!("{caveats:?}"));
        assert!(unsettled.contains("no counters"), "{unsettled}");
        assert!(unsettled.contains("a floor, not a measurement"));
        assert!(
            unsettled.contains(DrainVerdict::NeverScraped.as_str()),
            "the verdict is the only thing that distinguishes this from a server \
             that wrote nothing: {unsettled}"
        );
        assert!(
            !unsettled.contains('0'),
            "no digit may stand in for the counters that were never read: {unsettled}"
        );
    }

    #[test]
    fn a_missing_drain_verdict_is_itself_a_caveat() {
        let mut m = manifest();
        m.record_ingest(
            "conv-26",
            ConversationIngest {
                attempted: 419,
                stored: 419,
                failed: false,
            },
        );
        let caveats = m.reuse_caveats();
        assert!(
            caveats.iter().any(|c| c.contains("no drain verdict")),
            "{caveats:?}"
        );
    }

    #[test]
    fn a_failed_ingest_keeps_its_space_and_is_reported() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats::default());
        m.record_ingest(
            "conv-26",
            ConversationIngest {
                attempted: 419,
                stored: 0,
                failed: true,
            },
        );
        let caveats = m.reuse_caveats();
        assert!(
            caveats.iter().any(|c| c.contains("failed to ingest")),
            "{caveats:?}"
        );
    }

    #[test]
    fn a_conversation_that_stored_nothing_is_reported() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats::default());
        m.record_ingest(
            "conv-26",
            ConversationIngest {
                attempted: 419,
                stored: 0,
                failed: false,
            },
        );
        let caveats = m.reuse_caveats();
        assert!(
            caveats.iter().any(|c| c.contains("stored nothing")),
            "{caveats:?}"
        );
    }

    /// A space id is minted before the first write, so a manifest whose
    /// conversations carry no ingest outcome proves nothing about the
    /// haystack — including every manifest written before this field.
    #[test]
    fn a_space_with_no_recorded_ingest_is_unattested() {
        let mut m = manifest();
        m.record_drain(DrainBarrierStats::default());
        let caveats = m.reuse_caveats();
        assert!(
            caveats.iter().any(|c| c.contains("no recorded ingest")),
            "{caveats:?}"
        );
    }
}
