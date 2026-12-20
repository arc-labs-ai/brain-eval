//! The polling loop that decides when the write pipeline has settled.

use std::time::Instant;

use tracing::warn;

use crate::client::metrics::PrometheusMetrics;

use super::gauges::{self, busy_label};
use super::source::MetricsSource;
use super::verdict::plateau_polls;
use super::{
    pending_by_worker, pending_write_work, DeclaredStageLedger, DrainLimits, DrainOutcome,
    DrainVerdict,
};

/// The metric family every extractor write lands in, including the HyPE
/// question vectors the refresh sweep regenerates.
const ITEMS_WRITTEN: &str = "brain_extractor_items_written_total";
const ROWS_EMBEDDED: &str = "brain_statement_embed_rows_embedded_total";

/// The `item_kind` label HyPE question vectors are counted under
/// (`brain-ops/src/metrics/histograms.rs`: `ITEM_KIND_LABELS`).
const HYPE_ITEM_KIND: &str = "item_kind=\"hype\"";

pub async fn drain_with_source(
    source: MetricsSource<'_>,
    conv: &str,
    limits: DrainLimits,
    declared: Option<&DeclaredStageLedger>,
    mut on_scrape: impl FnMut(&PrometheusMetrics),
) -> DrainOutcome {
    let started = Instant::now();
    let mut stable: u32 = 0;
    let resolved = matches!(&source, MetricsSource::Resolved { .. });
    let mut counters = (None, None);
    let mut scrapes_ok: u64 = 0;
    // Plateau-fallback state, used only on polls where the gauge is absent.
    let mut plateau_last: i64 = -1;
    let mut plateau_stable: u32 = 0;
    let plateau_polls = plateau_polls(&limits);
    let mut gauge_seen = false;
    let mut activity_seen = false;
    let mut pending_at_end: Option<f64> = None;
    let mut busy_workers: Vec<(&'static str, f64)> = Vec::new();
    // HyPE quiescence, tracked on every poll because the refresh sweep is
    // invisible to the queue gauge.
    let mut hype_last: Option<u64> = None;
    let mut hype_quiet: u32 = 0;
    let mut hype_written: u64 = 0;
    // The ledger is the run's finished writes, so it does not change during
    // the wait and both readings of it are taken once.
    let event_proof = declared.is_some_and(DeclaredStageLedger::proves_completion);
    let declared_unreported = declared.is_some_and(DeclaredStageLedger::has_unreported);

    while let Some(remaining) = limits.max_wait.checked_sub(started.elapsed()) {
        let Some(m) = source.scrape(remaining).await else {
            if resolved {
                return DrainOutcome::unobserved(started.elapsed());
            }
            tokio::time::sleep(limits.interval).await;
            continue;
        };
        on_scrape(&m);
        let mut pending = pending_write_work(&m);
        busy_workers.clear();
        busy_workers.extend(
            pending_by_worker(&m)
                .into_iter()
                .filter(|(_, value)| *value > 0.0),
        );
        let mut activity_samples = 0;
        for name in gauges::WRITE_ACTIVITY {
            if let Some(value) = m.sum(name) {
                activity_samples += 1;
                *pending.get_or_insert(0.0) += value;
                if value > 0.0 {
                    busy_workers.push((name, value));
                }
            }
        }
        activity_seen |= activity_samples != 0;
        let activity_complete = !activity_seen || activity_samples == gauges::WRITE_ACTIVITY.len();
        if !activity_complete {
            pending = None;
        }
        if resolved {
            counters = (
                m.counter(ITEMS_WRITTEN).value(),
                m.counter(ROWS_EMBEDDED).value(),
            );
            if pending.is_none() && counters == (None, None) {
                return DrainOutcome::unobserved(started.elapsed());
            }
        }
        scrapes_ok += 1;

        let ex = m.sum(ITEMS_WRITTEN).unwrap_or(0.0) as u64;
        let em = m.sum(ROWS_EMBEDDED).unwrap_or(0.0) as u64;
        if !resolved {
            counters = (Some(ex), Some(em));
        }

        // An absent `hype` series reads as 0 and therefore as quiescent: a
        // server that never writes HyPE must not be made to wait for it.
        // Only MOVEMENT resets the counter, so the first observation is
        // never treated as churn.
        hype_written = m.sum_where(ITEMS_WRITTEN, HYPE_ITEM_KIND).unwrap_or(0.0) as u64;
        if hype_last.is_some_and(|prev| prev != hype_written) {
            hype_quiet = 0;
        } else {
            hype_quiet += 1;
        }
        hype_last = Some(hype_written);

        pending_at_end = pending;
        if let Some(pending_total) = pending {
            gauge_seen = true;
            if pending_total == 0.0 {
                stable += 1;
            } else {
                stable = 0;
            }
        } else {
            stable = 0;
        }

        let floor_reached = started.elapsed() >= limits.min_wait;
        let hype_quiescent = hype_quiet >= limits.hype_quiet_polls;
        // What ends the wait on this poll, if anything.
        //
        // The declared-stage ledger decides at the gate rather than ahead of
        // it. A stage a write declared and never reported means the queues
        // going quiet is the work being dropped rather than done, so it
        // overrides a SETTLEMENT — but it never pre-empts a give-up, because
        // "the queues still held work" and "the metrics endpoint never
        // answered" each say more about the run than this does and the
        // report keeps only one verdict.
        let mut ending: Option<DrainVerdict> = None;

        if event_proof {
            // Per-write completion and shared downstream activity cover
            // different portions of the ingest pipeline.
            let activity_quiet = !activity_seen || stable >= limits.stable_polls;
            if floor_reached && hype_quiescent && activity_quiet {
                ending = Some(DrainVerdict::StagesCompleted);
            }
        } else if pending.is_some() {
            if floor_reached && stable >= limits.stable_polls && hype_quiescent {
                ending = Some(if declared_unreported {
                    DrainVerdict::StagesUnreported
                } else {
                    DrainVerdict::QueuesEmpty
                });
            }
        } else if !activity_seen {
            // The gauge is absent, not zero. The counter plateau is the only
            // signal such a poll offers. Progress only accumulates across
            // consecutive gauge-less polls, so a server that publishes the
            // gauge intermittently cannot reach this verdict — it would have
            // to go dark for a full `plateau_window`.
            let cur = ex as i64 + em as i64;
            if cur == plateau_last {
                plateau_stable += 1;
            } else {
                plateau_stable = 0;
                plateau_last = cur;
            }
            if cur > 0 && plateau_stable >= plateau_polls {
                ending = Some(if declared_unreported {
                    DrainVerdict::StagesUnreported
                } else {
                    DrainVerdict::CounterPlateau
                });
            }
        }

        if let Some(verdict) = ending {
            let waited_ms = started.elapsed().as_millis() as u64;
            if verdict.settled() {
                tracing::info!(
                    conversation = %conv,
                    extracted = ex,
                    statement_rows_embedded = em,
                    hype_written,
                    gauge_seen,
                    waited_ms,
                    verdict = verdict.as_str(),
                    "async write pipeline flushed"
                );
            } else {
                let ledger = declared.copied().unwrap_or_default();
                warn!(
                    conversation = %conv,
                    waited_ms,
                    writes = ledger.writes,
                    declared_stages = ledger.declared,
                    completed_stages = ledger.completed(),
                    unreported_stages = ledger.unreported,
                    observation_incomplete = ledger.observation_incomplete,
                    pending = ?pending,
                    busy = %busy_label(&busy_workers),
                    verdict = verdict.as_str(),
                    "the server went quiet with this run's declared stages outstanding"
                );
            }
            return DrainOutcome::new(
                verdict,
                counters,
                waited_ms,
                pending,
                busy_workers,
                hype_written,
            );
        }

        tokio::time::sleep(limits.interval).await;
    }

    // The order matters: an empty queue with HyPE still churning is a
    // different fact from a full queue, and it is the one that invalidated
    // three "repeat" reads of one corpus.
    let queues_empty = pending_at_end.is_some_and(|p| p == 0.0);
    let verdict = if scrapes_ok == 0 {
        if resolved {
            return DrainOutcome::unobserved(started.elapsed());
        }
        DrainVerdict::NeverScraped
    } else if queues_empty && hype_quiet < limits.hype_quiet_polls {
        DrainVerdict::HypeStillRefreshing
    } else if pending_at_end.is_some() {
        DrainVerdict::QueuesNotEmpty
    } else if gauge_seen {
        DrainVerdict::GaugeLost
    } else {
        DrainVerdict::CountersStillMoving
    };
    let waited_ms = started.elapsed().as_millis() as u64;
    warn!(
        conversation = %conv,
        waited_ms,
        verdict = verdict.as_str(),
        pending = ?pending_at_end,
        busy = %busy_label(&busy_workers),
        hype_written,
        hype_quiet_polls = hype_quiet,
        "write-flush wait hit max"
    );
    DrainOutcome::new(
        verdict,
        counters,
        waited_ms,
        pending_at_end,
        busy_workers,
        hype_written,
    )
}
