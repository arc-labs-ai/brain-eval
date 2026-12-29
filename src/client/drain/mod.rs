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
use std::time::Instant;

use reqwest::{Client, Url};

use crate::client::metrics::PrometheusMetrics;

mod declared;
mod gauges;
mod poll;
mod source;
mod verdict;

use poll::drain_with_source;
use source::MetricsSource;

pub use declared::{merge_declared_stages, DeclaredStageLedger};
pub use gauges::{pending_by_worker, pending_write_work, DRAIN_WORKERS, PENDING_WORK_GAUGE};
pub use verdict::{
    DrainBarrierStats, DrainLimits, DrainNotSettled, DrainOutcome, DrainVerdict,
    DRAIN_HYPE_QUIET_POLLS, DRAIN_INTERVAL, DRAIN_MAX_WAIT, DRAIN_MIN_WAIT, DRAIN_STABLE_POLLS,
};

pub use source::ResolvedMetrics;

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
/// `engine`, which waits after its reads and wants the field as a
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

/// Wait for the write pipeline under an explicit [`DrainLimits`].
///
/// Every scrape must carry `brain_worker_pending_work` for the write-path
/// workers ([`DRAIN_WORKERS`]); a scrape without it ends the wait at once as
/// [`DrainVerdict::PendingWorkGaugeMissing`], because absence is not an
/// empty queue and nothing else observes settlement. With the gauge, three
/// ways to stop waiting, and the precedence between them is the design:
///
/// 1. A [`DeclaredStageLedger`] that [`DeclaredStageLedger::proves_completion`]
///    settles as [`DrainVerdict::StagesCompleted`] once the HyPE quiescence
///    window is satisfied, without waiting for the queue gauge to empty:
///    the declared work is proved finished for the exact memories this run
///    wrote, and queued work no write in this run declared is not this
///    run's barrier.
/// 2. Otherwise the queue depth decides: the wait settles once every
///    write-path worker reports an empty queue for
///    [`DrainLimits::stable_polls`] consecutive polls AND no HyPE question
///    vector has been written for [`DrainLimits::hype_quiet_polls`] of them.
///    The second condition is not redundant: the HyPE refresh sweep runs
///    inside the extractor's own cycle and leaves no queue depth behind, so
///    queue depth alone reports a corpus settled while its question vectors
///    are still being regenerated under the read path
///    ([`DRAIN_HYPE_QUIET_POLLS`]).
/// 3. At the moment the queue depth would settle — and only then — a ledger
///    that [`DeclaredStageLedger::has_unreported`] turns that settlement
///    into [`DrainVerdict::StagesUnreported`]. The server going quiet with a
///    declared stage still unreported is the work being dropped rather than
///    done.
///
/// The ledger overrides a settlement and never pre-empts a give-up: the
/// report keeps one verdict, and "the queues still held work" or "the
/// metrics endpoint never answered" each say more about a run than an
/// unreported stage does, while disqualifying it just as firmly.
///
/// The HyPE condition gates every settlement, because the sweep belongs to
/// no write and publishes no completion event, so it lies outside what any
/// ledger can prove.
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

/// The give-up paths, exercised against a stub `/metrics` listener.
///
/// These are the paths that decide whether a run's numbers mean anything,
/// and before [`super::DrainLimits`] existed none of them was reachable in a
/// test without waiting out a 600 s cap.
#[cfg(test)]
mod drain_verdict_tests;
