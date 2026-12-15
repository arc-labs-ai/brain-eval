//! Observe the write pipeline before issuing benchmark reads.
//!
//! A write's acknowledgement names its pending stages. The ledger retains
//! those declarations and the completions seen on its subscription. The
//! metrics scrape observes shared background activity, including write
//! queues and HyPE refreshes. A quiet scrape cannot confirm a declared
//! stage whose completion was never observed.
//!
//! [`DrainOutcome::require_settled`] gates reads on the verdict. The
//! settlement evidence describes the sampled pipeline and the recorded
//! stages. The shared gauges do not identify unpublished work per space.

use std::net::SocketAddr;
use std::time::{Duration, Instant};

use reqwest::{Client, Url};

use tracing::warn;

use crate::client::metrics::PrometheusMetrics;

mod declared;
mod gauges;
mod verdict;

use gauges::busy_label;
use verdict::plateau_polls;

pub use declared::{merge_declared_stages, DeclaredStageLedger};
pub use gauges::{pending_by_worker, pending_write_work, DRAIN_WORKERS};
pub use verdict::{
    DrainBarrierStats, DrainLimits, DrainNotSettled, DrainOutcome, DrainVerdict,
    DRAIN_HYPE_QUIET_POLLS, DRAIN_INTERVAL, DRAIN_MAX_WAIT, DRAIN_MIN_WAIT, DRAIN_PLATEAU_WINDOW,
    DRAIN_STABLE_POLLS,
};

/// The metric family every extractor write lands in, including the HyPE
/// question vectors the refresh sweep regenerates.
const ITEMS_WRITTEN: &str = "brain_extractor_items_written_total";
const ROWS_EMBEDDED: &str = "brain_statement_embed_rows_embedded_total";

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

/// Wait for the write pipeline with the production limits and no
/// declared-stage evidence, returning the full [`DrainOutcome`].
///
/// For callers that did not write through a subscribed harness and so have
/// no [`DeclaredStageLedger`] to offer: the verdict then rests on the
/// metrics path alone. A caller that does have one wants
/// [`drain_write_path_declared`], whose verdict can name the run's own
/// writes instead of a server-wide proxy for them.
pub async fn drain_write_path(metrics_addr: SocketAddr, conv: &str) -> DrainOutcome {
    drain_write_path_with(metrics_addr, conv, DrainLimits::DEFAULT, None).await
}

/// Wait for the write pipeline with the production limits, deciding from the
/// completion events this run's own writes declared where it can.
///
/// `declared` is `None` when no subscription was ever opened, which is an
/// absence of evidence rather than evidence of outstanding work — see
/// [`merge_declared_stages`].
pub async fn drain_write_path_declared(
    metrics_addr: SocketAddr,
    conv: &str,
    declared: Option<&DeclaredStageLedger>,
) -> DrainOutcome {
    drain_write_path_with(metrics_addr, conv, DrainLimits::DEFAULT, declared).await
}

/// Observe the write path using the run's resolved metrics URL.
///
/// Returns settlement evidence for callers that do not collect scrape projections.
pub async fn observe_write_path(
    metrics_url: Option<&Url>,
    conv: &str,
    declared: Option<&DeclaredStageLedger>,
) -> DrainOutcome {
    observe_write_path_with_scrapes(metrics_url, conv, declared, |_| {}).await
}

/// Observe settlement and deliver each parsed scrape before checking its drain inputs.
pub async fn observe_write_path_with_scrapes(
    metrics_url: Option<&Url>,
    conv: &str,
    declared: Option<&DeclaredStageLedger>,
    on_scrape: impl FnMut(&PrometheusMetrics),
) -> DrainOutcome {
    let started = Instant::now();
    let Some(url) = metrics_url else {
        return DrainOutcome::unobserved(started.elapsed());
    };
    let Ok(client) = Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .no_proxy()
        .build()
    else {
        return DrainOutcome::unobserved(started.elapsed());
    };

    observe_write_path_with_limits(client, url, conv, DrainLimits::DEFAULT, declared, on_scrape)
        .await
}

/// Observe parsed metrics with explicit polling limits.
pub async fn observe_write_path_with_limits(
    client: Client,
    url: &Url,
    conv: &str,
    limits: DrainLimits,
    declared: Option<&DeclaredStageLedger>,
    on_scrape: impl FnMut(&PrometheusMetrics),
) -> DrainOutcome {
    drain_with_source(
        MetricsSource::Resolved { client, url },
        conv,
        limits,
        declared,
        on_scrape,
    )
    .await
}

/// Bounded Prometheus scrapes against a resolved endpoint.
pub struct ResolvedMetrics<'a> {
    client: Client,
    url: &'a Url,
}

impl<'a> ResolvedMetrics<'a> {
    /// Build the run's metrics sampler with redirect and proxy forwarding disabled.
    pub fn new(url: &'a Url) -> Option<Self> {
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .ok()?;
        Some(Self { client, url })
    }

    /// Fetch and parse one bounded scrape.
    pub async fn scrape(&self, remaining: Duration) -> Option<PrometheusMetrics> {
        MetricsSource::Resolved {
            client: self.client.clone(),
            url: self.url,
        }
        .scrape(remaining)
        .await
    }
}

enum MetricsSource<'a> {
    Socket(SocketAddr),
    Resolved { client: Client, url: &'a Url },
}

impl MetricsSource<'_> {
    async fn scrape(&self, remaining: Duration) -> Option<PrometheusMetrics> {
        match self {
            Self::Socket(addr) => PrometheusMetrics::scrape(*addr).await.ok(),
            Self::Resolved { client, url } => {
                const MAX_SCRAPE_BYTES: usize = 8 * 1024 * 1024;
                let mut response = client
                    .get((*url).clone())
                    .timeout(remaining.min(Duration::from_secs(5)))
                    .send()
                    .await
                    .ok()?;
                if !response.status().is_success() {
                    return None;
                }
                let mut body = Vec::new();
                while let Some(chunk) = response.chunk().await.ok()? {
                    if chunk.len() > MAX_SCRAPE_BYTES - body.len() {
                        return None;
                    }
                    body.extend_from_slice(&chunk);
                }
                Some(PrometheusMetrics::parse(std::str::from_utf8(&body).ok()?))
            }
        }
    }
}

/// Wait for the write pipeline under an explicit [`DrainLimits`].
///
/// Three ways to stop waiting, and the precedence between them is the
/// design:
///
/// 1. A [`DeclaredStageLedger`] that [`DeclaredStageLedger::proves_completion`]
///    settles as [`DrainVerdict::StagesCompleted`] once the HyPE quiescence
///    window is satisfied, without consulting the queue gauge at all: the
///    declared work is proved finished for the exact memories this run
///    wrote, and queued work no write in this run declared is not this run's
///    barrier.
/// 2. Otherwise the metrics path decides, exactly as it did before there was
///    a ledger. It reads `brain_worker_pending_work` — the scheduler's own
///    queue depth — and settles once every write-path worker reports an
///    empty queue for [`DrainLimits::stable_polls`] consecutive polls AND no
///    HyPE question vector has been written for
///    [`DrainLimits::hype_quiet_polls`] of them. The second condition is not
///    redundant: the HyPE refresh sweep runs inside the extractor's own
///    cycle and leaves no queue depth behind, so queue depth alone reports a
///    corpus settled while its question vectors are still being regenerated
///    under the read path ([`DRAIN_HYPE_QUIET_POLLS`]).
/// 3. At the moment the metrics path would settle — and only then — a ledger
///    that [`DeclaredStageLedger::has_unreported`] turns that settlement
///    into [`DrainVerdict::StagesUnreported`]. The server going quiet with a
///    declared stage still unreported is the work being dropped rather than
///    done, which is the settlement this barrier used to claim and must not.
///
/// The ledger overrides a settlement and never pre-empts a give-up: the
/// report keeps one verdict, and "the queues still held work" or "the
/// metrics endpoint never answered" each say more about a run than an
/// unreported stage does, while disqualifying it just as firmly.
///
/// The HyPE condition gates every settlement, because the sweep belongs to
/// no write and publishes no completion event, so it lies outside what any
/// ledger can prove.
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
    declared: Option<&DeclaredStageLedger>,
) -> DrainOutcome {
    drain_with_source(
        MetricsSource::Socket(metrics_addr),
        conv,
        limits,
        declared,
        |_| {},
    )
    .await
}

async fn drain_with_source(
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

    use super::{
        drain_write_path_with, plateau_polls, DeclaredStageLedger, DrainLimits, DrainVerdict,
    };

    /// A ledger for one write that declared `declared` stages and never saw
    /// `unreported` of them report.
    fn ledger(declared: usize, unreported: usize) -> DeclaredStageLedger {
        let mut ledger = DeclaredStageLedger::default();
        ledger.record_write(declared, unreported);
        ledger
    }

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
        let out = drain_write_path_with(addr, "t", fast(), None).await;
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
        let out = drain_write_path_with(addr, "t", fast(), None).await;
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
        let out = drain_write_path_with(dead_addr().await, "t", fast(), None).await;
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
        let unreachable = drain_write_path_with(dead_addr().await, "t", fast(), None)
            .await
            .stats;
        let busy = drain_write_path_with(stub_metrics(vec![busy_body(7)]).await, "t", fast(), None)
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

    /// The wire names of the two event-path verdicts, which a later
    /// read-only run reads back out of a `reports/*.run.json` written by the
    /// ingest it is reusing.
    #[test]
    fn the_event_path_verdicts_round_trip_through_a_drain_block() {
        for (wire, verdict, flushed) in [
            ("stages_completed", DrainVerdict::StagesCompleted, true),
            ("stages_unreported", DrainVerdict::StagesUnreported, false),
        ] {
            let json = format!(
                r#"{{"extractor_items_written":5315,"statement_rows_embedded":369,"flushed":{flushed},"verdict":"{wire}"}}"#
            );
            let stats: super::DrainBarrierStats =
                serde_json::from_str(&json).expect("a recorded drain block must parse");
            assert_eq!(stats.verdict, Some(verdict));
            assert_eq!(stats.flushed, flushed);
            assert_eq!(
                serde_json::to_value(verdict).expect("serialize"),
                serde_json::Value::String(wire.to_owned()),
                "the wire name an archived artifact carries"
            );
        }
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
        let out = drain_write_path_with(stub_metrics(bodies).await, "t", fast(), None).await;
        assert_eq!(out.verdict, DrainVerdict::HypeStillRefreshing);
        assert!(!out.stats.flushed);
        assert_eq!(out.pending_at_end, Some(0.0), "the queues WERE empty");
        let err = out.require_settled().unwrap_err();
        assert!(err.to_string().contains("HyPE refresh sweep"), "{err}");
    }

    /// A sweep that has converged must not keep the wait open.
    #[tokio::test]
    async fn a_quiescent_hype_counter_settles() {
        let out =
            drain_write_path_with(stub_metrics(vec![idle_body()]).await, "t", fast(), None).await;
        assert_eq!(out.verdict, DrainVerdict::QueuesEmpty);
        assert_eq!(out.hype_written, 1200);
    }

    /// An absent `hype` series is a server that writes no HyPE, not a
    /// server whose sweep is busy: waiting for it would hang every drain on
    /// a build without the generator.
    #[tokio::test]
    async fn a_server_that_writes_no_hype_does_not_wait_for_it() {
        let addr = stub_metrics(vec![idle_body_with_hype(None)]).await;
        let out = drain_write_path_with(addr, "t", fast(), None).await;
        assert_eq!(out.verdict, DrainVerdict::QueuesEmpty);
        assert_eq!(out.hype_written, 0);
    }

    /// `fast()` with a plateau window no wait of this length can reach, so a
    /// settled verdict on a gauge-less server can only have come from the
    /// declared-stage ledger.
    fn no_plateau() -> DrainLimits {
        DrainLimits {
            plateau_window: Duration::from_secs(60),
            ..fast()
        }
    }

    /// The event path in place of the plateau guess: every stage the run's
    /// writes declared reported a completion, so the wait settles on a
    /// server that publishes no queue-depth gauge at all and never has to
    /// infer anything from counters standing still.
    #[tokio::test]
    async fn declared_stage_completions_settle_without_the_queue_gauge() {
        let addr = stub_metrics(vec![legacy_body(369)]).await;
        let out = drain_write_path_with(addr, "t", no_plateau(), Some(&ledger(3, 0))).await;
        assert_eq!(out.verdict, DrainVerdict::StagesCompleted);
        assert!(out.stats.flushed);
        assert_eq!(out.stats.verdict, Some(DrainVerdict::StagesCompleted));
        assert!(out.settled());
        assert!(
            out.proved(),
            "a completion event for the memory that declared the stage is proof, not inference"
        );
        assert!(
            out.waited_ms < 300,
            "waited out the plateau window instead of reading the events: {} ms",
            out.waited_ms
        );
        out.require_settled()
            .expect("every declared stage reported; the wait must pass");
    }

    /// Queued work no write in this run declared is not this run's barrier:
    /// the ledger is keyed to this run's memories, and those stages are done.
    #[tokio::test]
    async fn declared_stage_completions_settle_past_a_queue_holding_other_work() {
        let addr = stub_metrics(vec![busy_body(7)]).await;
        let out = drain_write_path_with(addr, "t", fast(), Some(&ledger(2, 0))).await;
        assert_eq!(out.verdict, DrainVerdict::StagesCompleted);
        assert_eq!(
            out.pending_at_end,
            Some(7.0),
            "the queue depth is still recorded, it just does not decide"
        );
    }

    /// The give-up the plateau heuristic could not make. Every write-path
    /// queue is empty and the HyPE counter is quiescent — the exact shape
    /// that returns `flushed: true` — yet a stage this run's writes declared
    /// never reported, so the declared derivation is not shown to have
    /// finished and the barrier must refuse.
    #[tokio::test]
    async fn an_unreported_declared_stage_refuses_a_settled_verdict() {
        let addr = stub_metrics(vec![idle_body()]).await;
        let out = drain_write_path_with(addr, "t", fast(), Some(&ledger(3, 1))).await;
        assert_eq!(out.verdict, DrainVerdict::StagesUnreported);
        assert!(!out.stats.flushed);
        assert!(!out.settled());
        assert_eq!(out.pending_at_end, Some(0.0), "the queues WERE empty");
        // The counters still come back, so a report of this give-up is not
        // reduced to an unobserved write path.
        assert_eq!(out.stats.statement_rows_embedded, Some(370));
        assert!(out.stats.extractor_items_written.is_some());
        let err = out.require_settled().unwrap_err();
        assert!(
            err.to_string().contains("not reported a completion"),
            "{err}"
        );
    }

    /// A completion stream that dropped cannot prove a completion it may
    /// simply have missed, even with every declared stage apparently
    /// accounted for.
    #[tokio::test]
    async fn a_dropped_completion_stream_refuses_a_settled_verdict() {
        let mut dropped = ledger(2, 0);
        dropped.mark_observation_incomplete();
        let addr = stub_metrics(vec![idle_body()]).await;
        let out = drain_write_path_with(addr, "t", fast(), Some(&dropped)).await;
        assert_eq!(out.verdict, DrainVerdict::StagesUnreported);
        assert!(!out.stats.flushed);
    }

    /// The ledger overrides a settlement, not a give-up. A queue that never
    /// empties says something an unreported stage does not, and the report
    /// keeps one verdict.
    #[tokio::test]
    async fn an_unreported_declared_stage_does_not_displace_a_give_up() {
        let addr = stub_metrics(vec![busy_body(7)]).await;
        let out = drain_write_path_with(addr, "t", fast(), Some(&ledger(3, 1))).await;
        assert_eq!(out.verdict, DrainVerdict::QueuesNotEmpty);
        assert!(!out.stats.flushed);
        assert_eq!(out.busy_workers, vec![("causal_edge", 7.0)]);
    }

    /// The HyPE gap the event path cannot close. Every declared stage
    /// reported, yet the refresh sweep is still regenerating question
    /// vectors — work no write declared, so the completion stream was silent
    /// about it the whole time. The quiescence window is the only bound
    /// there is, and it still applies.
    #[tokio::test]
    async fn a_refreshing_hype_sweep_blocks_the_event_path_too() {
        let bodies: Vec<String> = (0..200)
            .map(|i| idle_body_with_hype(Some(1200 + i)))
            .collect();
        let addr = stub_metrics(bodies).await;
        let out = drain_write_path_with(addr, "t", fast(), Some(&ledger(3, 0))).await;
        assert_eq!(out.verdict, DrainVerdict::HypeStillRefreshing);
        assert!(!out.stats.flushed);
        assert!(!out.settled());
    }

    /// A ledger with nothing declared is no evidence, and must not settle a
    /// wait that the metrics alone cannot settle.
    #[tokio::test]
    async fn a_ledger_with_nothing_declared_does_not_settle_the_wait() {
        let addr = stub_metrics(vec![legacy_body(369)]).await;
        let out = drain_write_path_with(
            addr,
            "t",
            no_plateau(),
            Some(&DeclaredStageLedger::default()),
        )
        .await;
        assert_eq!(out.verdict, DrainVerdict::CountersStillMoving);
        assert!(!out.stats.flushed);
    }

    #[tokio::test]
    async fn a_server_without_the_gauge_settles_on_the_counter_plateau() {
        let addr = stub_metrics(vec![legacy_body(369)]).await;
        let out = drain_write_path_with(addr, "t", fast(), None).await;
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
        let out = drain_write_path_with(stub_metrics(bodies).await, "t", fast(), None).await;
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
        let out = drain_write_path_with(stub_metrics(bodies).await, "t", limits, None).await;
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
        let out = drain_write_path_with(stub_metrics(bodies).await, "t", fast(), None).await;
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
        let out = drain_write_path_with(addr, "t", limits, None).await;
        assert_eq!(out.verdict, DrainVerdict::QueuesEmpty);
        assert!(out.waited_ms >= 150, "returned after {} ms", out.waited_ms);
    }

    #[test]
    fn the_plateau_window_is_at_least_one_poll() {
        let degenerate = DrainLimits {
            plateau_window: Duration::from_millis(0),
            ..fast()
        };
        assert_eq!(plateau_polls(&degenerate), 1);
        assert_eq!(plateau_polls(&DrainLimits::DEFAULT), 240);
        let nonadvancing = DrainLimits {
            interval: Duration::ZERO,
            ..DrainLimits::DEFAULT
        };
        assert_eq!(plateau_polls(&nonadvancing), u32::MAX);
    }
}
