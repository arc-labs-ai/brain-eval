//! The write-drain barrier: block until Brain's asynchronous write pipeline
//! has settled, so a read sees a fully built graph.
//!
//! This lives in [`crate::client`] — the shared adapter layer — because every
//! surface that writes then reads needs the same barrier: the per-question
//! benchmark runner, the black-box suites, and the live integration tests.
//! Keeping it here is also what keeps the layering honest: `client` is the
//! base layer, so the barrier cannot reach up into `bench::report` for its
//! own result type, and [`DrainBarrierStats`] is defined here and re-exported
//! by the report module that serialises it.
//!
//! # A barrier for some callers, a probe for others
//!
//! The three callers use the same wait for two different purposes, and
//! conflating them is how `flushed: false` came to look harmless:
//!
//! - `bench::probe::staged` and `tests/server_boot` wait BEFORE reading.
//!   There the wait is a barrier: not settling means the read that follows
//!   races extraction, so the verdict must stop the caller.
//! - `bench::runner` waits AFTER its reads, deliberately — per-ENCODE
//!   derived waits already gate each read, and a metrics plateau taken
//!   before reads would only add dead time. There the wait is a health
//!   probe, and its verdict is a caveat on an already-collected number.
//!
//! So the module cannot decide on its own whether a failed wait aborts a
//! run. What it can do is make the failure impossible to mistake for a
//! success: [`drain_write_path`] returns WHY it stopped waiting
//! ([`DrainVerdict`]), and [`DrainOutcome::require_settled`] turns that into
//! a refusal in one call for the callers that are gating a read.
//! [`wait_for_write_flush`] keeps the narrower shape for the report field —
//! narrower, but no longer lossy about the verdict: [`DrainBarrierStats`]
//! carries it, because a reporter handed only `flushed: false` cannot tell
//! a slow extractor from a metrics port that was never listening.
//!
//! Waiting afterwards does not make the verdict cosmetic, and this is worth
//! stating because the ordering invites the opposite conclusion. A give-up
//! AFTER the reads is evidence about the reads: the wait found the queues
//! non-empty for its whole cap, and queue depth only falls, so they were
//! also non-empty while the questions were being answered. Both ingesting
//! LoCoMo runs in `reports/` recorded `flushed: false` that way, and the
//! three read-only runs taken off the second one's corpus returned 0.6281,
//! 0.6482 and 0.6734 — a monotone climb over a store that was still
//! settling. A post-read verdict cannot save the run it belongs to; it can
//! only disqualify it, which is the point.

use std::net::SocketAddr;

use tracing::warn;

use crate::client::metrics::PrometheusMetrics;

mod gauges;
mod verdict;

use gauges::busy_label;

pub use gauges::{pending_by_worker, pending_write_work, DRAIN_WORKERS};
pub use verdict::{
    DrainBarrierStats, DrainLimits, DrainNotSettled, DrainOutcome, DrainVerdict,
    DRAIN_HYPE_QUIET_POLLS, DRAIN_INTERVAL, DRAIN_MAX_WAIT, DRAIN_MIN_WAIT, DRAIN_PLATEAU_WINDOW,
    DRAIN_STABLE_POLLS,
};

/// The metric family every extractor write lands in, including the HyPE
/// question vectors the refresh sweep regenerates.
const ITEMS_WRITTEN: &str = "brain_extractor_items_written_total";

/// The `item_kind` label HyPE question vectors are counted under
/// (`brain-ops/src/metrics/histograms.rs`: `ITEM_KIND_LABELS`).
const HYPE_ITEM_KIND: &str = "item_kind=\"hype\"";

/// Block until Brain's async write pipeline has settled, reporting only the
/// fields the run report serialises.
///
/// A write is two-phase: the synchronous memory record (WAL-acked at ENCODE)
/// and the asynchronous tail (extraction of entities / statements /
/// relations, then statement embedding). Grounded recall depends on that
/// async tail, so a read must not fire until it settles.
///
/// `flushed: false` here is a RECORD, not a refusal: this function returns
/// it and the caller proceeds. That is correct for
/// `bench::runner`, which waits after its reads and wants the field as a
/// caveat, and wrong for anything gating a read — those callers want
/// [`drain_write_path`] and [`DrainOutcome::require_settled`], which also
/// report the wait, the queue depth at the end and which workers were still
/// busy. What the stats returned here no longer drop is WHY the wait ended:
/// [`DrainBarrierStats::verdict`] is the record the report prints from.
pub async fn wait_for_write_flush(metrics_addr: SocketAddr, conv: &str) -> DrainBarrierStats {
    drain_write_path(metrics_addr, conv).await.stats
}

/// Wait for the write pipeline with the production limits, returning the
/// full [`DrainOutcome`].
pub async fn drain_write_path(metrics_addr: SocketAddr, conv: &str) -> DrainOutcome {
    drain_write_path_with(metrics_addr, conv, DrainLimits::DEFAULT).await
}

/// Wait for the write pipeline under an explicit [`DrainLimits`].
///
/// Reads `brain_worker_pending_work` — the scheduler's own queue depth —
/// and returns once every write-path worker reports an empty queue for
/// [`DrainLimits::stable_polls`] consecutive polls AND no HyPE question
/// vector has been written for [`DrainLimits::hype_quiet_polls`] of them.
/// The second condition is not redundant: the HyPE refresh sweep runs
/// inside the extractor's own cycle and leaves no queue depth behind, so
/// queue depth alone reports a corpus settled while its question vectors
/// are still being regenerated under the read path
/// ([`DRAIN_HYPE_QUIET_POLLS`]).
///
/// This used to infer settlement from `brain_extractor_items_written_total`
/// going unchanged for 60 s, polled every 5 s, with a 30 s floor. That is a
/// guess ("nothing has happened lately, so probably nothing will"), and it
/// is an expensive one: a 12-question smoke run spent 139 s of its 142 s
/// wall clock inside this function for ~3 s of actual work. The queue depth
/// answers that part exactly, in about a second; the HyPE quiescence window
/// then adds its 10 s, because the one thing the old 60 s plateau did get
/// right was watching the counter the sweep moves.
///
/// The plateau fallback is kept for a server that does not publish the
/// gauge: `None` from `sum_where` means the family is absent, not that the
/// queue is empty, and treating absence as empty would silently drop the
/// barrier and make every read race the extractor. The fallback also covers
/// a gauge that disappears mid-wait — previously that latched the wait into
/// polling until the cap with no path to any verdict, turning a server
/// restart into ten minutes of dead time and a `flushed: false` that blamed
/// the extractor.
pub async fn drain_write_path_with(
    metrics_addr: SocketAddr,
    conv: &str,
    limits: DrainLimits,
) -> DrainOutcome {
    let started = std::time::Instant::now();
    let mut stable: u32 = 0;
    // `None` until a scrape succeeds. These used to start at zero, which a
    // give-up then reported as a reading — so an unreachable metrics
    // endpoint and a server that wrote nothing left identical stats.
    let mut last_ex: Option<u64> = None;
    let mut last_em: Option<u64> = None;
    let mut scrapes_ok: u64 = 0;
    // Plateau-fallback state, used only on polls where the gauge is absent.
    let mut plateau_last: i64 = -1;
    let mut plateau_stable: u32 = 0;
    let plateau_polls = limits.plateau_polls();
    let mut gauge_seen = false;
    let mut pending_at_end: Option<f64> = None;
    let mut busy_workers: Vec<(&'static str, f64)> = Vec::new();
    // HyPE quiescence, tracked on every poll because the refresh sweep is
    // invisible to the queue gauge.
    let mut hype_last: Option<u64> = None;
    let mut hype_quiet: u32 = 0;
    let mut hype_written: u64 = 0;

    while started.elapsed() < limits.max_wait {
        // A scrape failure is transient: skip the poll without resetting
        // progress, exactly as the previous implementation did.
        let Some(m) = PrometheusMetrics::scrape(metrics_addr).await.ok() else {
            tokio::time::sleep(limits.interval).await;
            continue;
        };
        scrapes_ok += 1;

        let ex = m.sum(ITEMS_WRITTEN).unwrap_or(0.0) as u64;
        let em = m
            .sum("brain_statement_embed_rows_embedded_total")
            .unwrap_or(0.0) as u64;
        last_ex = Some(ex);
        last_em = Some(em);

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

        let pending = pending_write_work(&m);
        pending_at_end = pending;
        busy_workers = if pending.is_some() {
            pending_by_worker(&m)
                .into_iter()
                .filter(|(_, v)| *v > 0.0)
                .collect()
        } else {
            Vec::new()
        };

        if let Some(pending_total) = pending {
            gauge_seen = true;
            if pending_total == 0.0 {
                stable += 1;
            } else {
                stable = 0;
            }
            if started.elapsed() >= limits.min_wait
                && stable >= limits.stable_polls
                && hype_quiet >= limits.hype_quiet_polls
            {
                tracing::info!(
                    conversation = %conv,
                    extracted = ex,
                    statement_rows_embedded = em,
                    hype_written,
                    waited_ms = started.elapsed().as_millis() as u64,
                    "async write pipeline flushed (queue depth + HyPE quiescence)"
                );
                return DrainOutcome {
                    stats: DrainBarrierStats {
                        extractor_items_written: Some(ex),
                        statement_rows_embedded: Some(em),
                        flushed: true,
                        verdict: Some(DrainVerdict::QueuesEmpty),
                    },
                    verdict: DrainVerdict::QueuesEmpty,
                    waited_ms: started.elapsed().as_millis() as u64,
                    pending_at_end: Some(0.0),
                    busy_workers: Vec::new(),
                    hype_written,
                };
            }
        } else {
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
                tracing::info!(
                    conversation = %conv,
                    extracted = ex,
                    statement_rows_embedded = em,
                    gauge_seen,
                    "async write pipeline flushed (counter plateau fallback)"
                );
                return DrainOutcome {
                    stats: DrainBarrierStats {
                        extractor_items_written: Some(ex),
                        statement_rows_embedded: Some(em),
                        flushed: true,
                        verdict: Some(DrainVerdict::CounterPlateau),
                    },
                    verdict: DrainVerdict::CounterPlateau,
                    waited_ms: started.elapsed().as_millis() as u64,
                    pending_at_end: None,
                    busy_workers: Vec::new(),
                    hype_written,
                };
            }
        }

        tokio::time::sleep(limits.interval).await;
    }

    // The order matters: an empty queue with HyPE still churning is a
    // different fact from a full queue, and it is the one that invalidated
    // three "repeat" reads of one corpus.
    let queues_empty = pending_at_end.is_some_and(|p| p == 0.0);
    let verdict = if scrapes_ok == 0 {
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
        "write-flush wait hit max; proceeding"
    );
    DrainOutcome {
        stats: DrainBarrierStats {
            extractor_items_written: last_ex,
            statement_rows_embedded: last_em,
            flushed: false,
            verdict: Some(verdict),
        },
        verdict,
        waited_ms,
        pending_at_end,
        busy_workers,
        hype_written,
    }
}

/// The give-up paths, exercised against a stub `/metrics` listener.
///
/// These are the paths that decide whether a run's numbers mean anything,
/// and before [`super::DrainLimits`] existed none of them was reachable in a
/// test without waiting out a 600 s cap.
#[cfg(test)]
mod drain_verdict_tests {
    use std::net::SocketAddr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::{drain_write_path_with, DrainLimits, DrainVerdict};

    /// Exposition text with an empty queue on every write-path worker and
    /// `hype` HyPE question vectors written so far.
    fn idle_body_with_hype(hype: Option<u64>) -> String {
        let mut body = String::from(
            "brain_extractor_items_written_total{shard=\"0\",item_kind=\"statement\"} 370\n\
             brain_statement_embed_rows_embedded_total{shard=\"0\"} 370\n",
        );
        if let Some(hype) = hype {
            body.push_str(&format!(
                "brain_extractor_items_written_total{{shard=\"0\",item_kind=\"hype\"}} {hype}\n"
            ));
        }
        for w in super::DRAIN_WORKERS {
            body.push_str(&format!(
                "brain_worker_pending_work{{shard=\"0\",worker=\"{w}\"}} 0\n"
            ));
        }
        body
    }

    /// An idle pipeline whose HyPE sweep has also stopped.
    fn idle_body() -> String {
        idle_body_with_hype(Some(1200))
    }

    /// Exposition text with `pending` items queued on a derived-edge worker
    /// and an extractor that has already drained — the shape the LoCoMo
    /// runs most likely held at their cap (`tier_ran_* = 419` says every
    /// extraction tier had completed).
    fn busy_body(pending: u32) -> String {
        format!(
            "brain_extractor_items_written_total{{shard=\"0\"}} 5315\n\
             brain_statement_embed_rows_embedded_total{{shard=\"0\"}} 369\n\
             brain_worker_pending_work{{shard=\"0\",worker=\"extractor\"}} 0\n\
             brain_worker_pending_work{{shard=\"0\",worker=\"causal_edge\"}} {pending}\n"
        )
    }

    /// A server with no `brain_worker_pending_work` family at all.
    fn legacy_body(embedded: u32) -> String {
        format!(
            "brain_extractor_items_written_total{{shard=\"0\"}} 5315\n\
             brain_statement_embed_rows_embedded_total{{shard=\"0\"}} {embedded}\n"
        )
    }

    /// Serve `bodies` to successive scrapes, repeating the last one forever.
    /// Returns the address; the task ends when the test does.
    async fn stub_metrics(bodies: Vec<String>) -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
        let addr = listener.local_addr().expect("stub addr");
        let served = Arc::new(AtomicUsize::new(0));
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let n = served.fetch_add(1, Ordering::SeqCst);
                let body = bodies[n.min(bodies.len() - 1)].clone();
                let mut discard = [0u8; 1024];
                let _ = stream.read(&mut discard).await;
                // No Content-Length: the scraper reads to EOF, so closing
                // the stream delimits the body.
                let _ = stream
                    .write_all(format!("HTTP/1.1 200 OK\r\n\r\n{body}").as_bytes())
                    .await;
                let _ = stream.shutdown().await;
            }
        });
        addr
    }

    /// An address with nothing listening: bind, read the port, drop it.
    async fn dead_addr() -> SocketAddr {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        listener.local_addr().expect("addr")
    }

    fn fast() -> DrainLimits {
        DrainLimits {
            interval: Duration::from_millis(10),
            stable_polls: 2,
            min_wait: Duration::from_millis(0),
            max_wait: Duration::from_millis(400),
            plateau_window: Duration::from_millis(50),
            hype_quiet_polls: 2,
        }
    }

    #[tokio::test]
    async fn an_empty_queue_settles_and_is_proved() {
        let addr = stub_metrics(vec![idle_body()]).await;
        let out = drain_write_path_with(addr, "t", fast()).await;
        assert_eq!(out.verdict, DrainVerdict::QueuesEmpty);
        assert!(out.stats.flushed);
        assert_eq!(out.stats.verdict, Some(DrainVerdict::QueuesEmpty));
        assert!(out.proved(), "queue depth is proof, not inference");
        assert_eq!(out.stats.statement_rows_embedded, Some(370));
        out.require_settled().expect("a settled pipeline must pass");
    }

    #[tokio::test]
    async fn a_queue_that_never_empties_is_a_refusable_failure() {
        let addr = stub_metrics(vec![busy_body(7)]).await;
        let out = drain_write_path_with(addr, "t", fast()).await;
        assert_eq!(out.verdict, DrainVerdict::QueuesNotEmpty);
        assert!(!out.stats.flushed);
        assert_eq!(out.pending_at_end, Some(7.0));
        // The counters still come back, which is why this case is so easy to
        // mistake for a measurement: 5315 / 369 look like results.
        assert_eq!(out.stats.extractor_items_written, Some(5315));
        let err = out.require_settled().unwrap_err();
        assert!(err.to_string().contains("still held work"), "{err}");
        assert!(err.to_string().contains("7 item(s) still queued"), "{err}");
        // Naming the laggard is the difference between "something was slow"
        // and a queue a reader can go and look at.
        assert_eq!(out.busy_workers, vec![("causal_edge", 7.0)]);
        assert!(err.to_string().contains("causal_edge 7"), "{err}");
    }

    /// The distinction `flushed: false` cannot make. A wrong metrics port
    /// produced zero counters and the same `false`, and the report then told
    /// its reader the extractor had been racing.
    #[tokio::test]
    async fn an_unreachable_endpoint_is_never_scraped_not_unsettled() {
        let out = drain_write_path_with(dead_addr().await, "t", fast()).await;
        assert_eq!(out.verdict, DrainVerdict::NeverScraped);
        assert!(!out.stats.flushed);
        assert_eq!(
            out.stats.extractor_items_written, None,
            "a counter no scrape ever read is an absence, not a count of zero"
        );
        assert_eq!(out.stats.statement_rows_embedded, None);
        assert_eq!(out.pending_at_end, None);
        let err = out.require_settled().unwrap_err();
        assert!(err.to_string().contains("never answered"), "{err}");
    }

    /// The run report keeps only [`super::DrainOutcome::stats`], so the two
    /// give-ups a reader most needs to tell apart have to be distinguishable
    /// from that struct alone. They were not: both arrived as `flushed:
    /// false` with two zeroed counters, and the reporter's prose had to
    /// admit it could not say which had happened.
    #[tokio::test]
    async fn the_stats_the_report_keeps_name_the_verdict() {
        let unreachable = drain_write_path_with(dead_addr().await, "t", fast())
            .await
            .stats;
        let busy = drain_write_path_with(stub_metrics(vec![busy_body(7)]).await, "t", fast())
            .await
            .stats;

        assert_eq!(
            unreachable.flushed, busy.flushed,
            "the boolean is what makes the two look alike"
        );
        assert_eq!(unreachable.verdict, Some(DrainVerdict::NeverScraped));
        assert_eq!(busy.verdict, Some(DrainVerdict::QueuesNotEmpty));
        assert_eq!(unreachable.extractor_items_written, None);
        assert_eq!(busy.extractor_items_written, Some(5315));
    }

    /// Reports and corpus manifests under `reports/` were written before the
    /// verdict was recorded, and a later read-only run deserialises them. An
    /// absent verdict has to read as "not recorded" rather than as a parse
    /// error that hides the artifact.
    #[test]
    fn a_drain_block_written_before_the_verdict_still_deserialises() {
        let stats: super::DrainBarrierStats = serde_json::from_str(
            r#"{"extractor_items_written":5315,"statement_rows_embedded":369,"flushed":false}"#,
        )
        .expect("a pre-verdict drain block must still parse");
        assert_eq!(stats.extractor_items_written, Some(5315));
        assert_eq!(stats.verdict, None);
        assert!(!stats.flushed);
    }

    /// The case queue depth alone cannot see. Every write-path queue is
    /// empty, yet the HyPE refresh sweep keeps regenerating question
    /// vectors inside the extractor's own cycle — which is what made three
    /// read-only runs over one corpus drift 0.6281 → 0.6482 → 0.6734.
    #[tokio::test]
    async fn a_refreshing_hype_sweep_blocks_a_settled_verdict() {
        let bodies: Vec<String> = (0..200)
            .map(|i| idle_body_with_hype(Some(1200 + i)))
            .collect();
        let out = drain_write_path_with(stub_metrics(bodies).await, "t", fast()).await;
        assert_eq!(out.verdict, DrainVerdict::HypeStillRefreshing);
        assert!(!out.stats.flushed);
        assert_eq!(out.pending_at_end, Some(0.0), "the queues WERE empty");
        let err = out.require_settled().unwrap_err();
        assert!(err.to_string().contains("HyPE refresh sweep"), "{err}");
    }

    /// A sweep that has converged must not keep the wait open.
    #[tokio::test]
    async fn a_quiescent_hype_counter_settles() {
        let out = drain_write_path_with(stub_metrics(vec![idle_body()]).await, "t", fast()).await;
        assert_eq!(out.verdict, DrainVerdict::QueuesEmpty);
        assert_eq!(out.hype_written, 1200);
    }

    /// An absent `hype` series is a server that writes no HyPE, not a
    /// server whose sweep is busy: waiting for it would hang every drain on
    /// a build without the generator.
    #[tokio::test]
    async fn a_server_that_writes_no_hype_does_not_wait_for_it() {
        let addr = stub_metrics(vec![idle_body_with_hype(None)]).await;
        let out = drain_write_path_with(addr, "t", fast()).await;
        assert_eq!(out.verdict, DrainVerdict::QueuesEmpty);
        assert_eq!(out.hype_written, 0);
    }

    #[tokio::test]
    async fn a_server_without_the_gauge_settles_on_the_counter_plateau() {
        let addr = stub_metrics(vec![legacy_body(369)]).await;
        let out = drain_write_path_with(addr, "t", fast()).await;
        assert_eq!(out.verdict, DrainVerdict::CounterPlateau);
        assert_eq!(
            out.stats.verdict,
            Some(DrainVerdict::CounterPlateau),
            "the report must see an inferred settlement as inferred"
        );
        assert!(out.settled());
        assert!(!out.proved(), "a plateau is inferred, not proved");
    }

    #[tokio::test]
    async fn a_server_without_the_gauge_whose_counters_move_does_not_settle() {
        // Every scrape shows more embedded rows: the pipeline is working.
        let bodies: Vec<String> = (0..200).map(|i| legacy_body(300 + i)).collect();
        let out = drain_write_path_with(stub_metrics(bodies).await, "t", fast()).await;
        assert_eq!(out.verdict, DrainVerdict::CountersStillMoving);
        assert!(!out.stats.flushed);
    }

    /// A gauge that vanishes mid-wait used to latch the wait: `gauge_seen`
    /// disabled the fallback and the queue branch could not run, so the wait
    /// polled to the cap with no path to any verdict. Here it must fall back
    /// and finish well inside the cap.
    #[tokio::test]
    async fn a_gauge_that_disappears_falls_back_instead_of_dead_waiting() {
        let mut bodies = vec![busy_body(5), busy_body(5)];
        bodies.push(legacy_body(369));
        let limits = DrainLimits {
            max_wait: Duration::from_millis(2000),
            ..fast()
        };
        let out = drain_write_path_with(stub_metrics(bodies).await, "t", limits).await;
        assert_eq!(out.verdict, DrainVerdict::CounterPlateau);
        assert!(
            out.waited_ms < 1000,
            "fell through to the cap: {} ms",
            out.waited_ms
        );
    }

    /// A gauge that vanishes while the counters keep moving has no signal
    /// left, and the verdict has to say so: the server restarted, which
    /// makes the corpus suspect rather than merely unproven.
    #[tokio::test]
    async fn a_gauge_that_disappears_while_work_continues_reports_gauge_lost() {
        let mut bodies = vec![busy_body(5)];
        bodies.extend((0..200).map(|i| legacy_body(300 + i)));
        let out = drain_write_path_with(stub_metrics(bodies).await, "t", fast()).await;
        assert_eq!(out.verdict, DrainVerdict::GaugeLost);
        assert!(!out.stats.flushed);
    }

    /// `min_wait` is a floor on a SETTLED verdict: an idle-looking pipeline
    /// that has not started yet must not be accepted before it.
    #[tokio::test]
    async fn the_minimum_wait_floors_a_settled_verdict() {
        let addr = stub_metrics(vec![idle_body()]).await;
        let limits = DrainLimits {
            min_wait: Duration::from_millis(150),
            ..fast()
        };
        let out = drain_write_path_with(addr, "t", limits).await;
        assert_eq!(out.verdict, DrainVerdict::QueuesEmpty);
        assert!(out.waited_ms >= 150, "returned after {} ms", out.waited_ms);
    }

    #[test]
    fn the_plateau_window_is_at_least_one_poll() {
        let degenerate = DrainLimits {
            plateau_window: Duration::from_millis(0),
            ..fast()
        };
        assert_eq!(degenerate.plateau_polls(), 1);
        assert_eq!(DrainLimits::DEFAULT.plateau_polls(), 240);
    }
}
