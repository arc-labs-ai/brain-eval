use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use super::{drain_write_path_with, DeclaredStageLedger, DrainLimits, DrainVerdict};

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

/// A server that publishes progress counters but no
/// `brain_worker_pending_work` family at all.
fn body_without_pending_work(embedded: u32) -> String {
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
        hype_quiet_polls: 2,
    }
}

#[tokio::test]
async fn an_empty_queue_settles() {
    let addr = stub_metrics(vec![idle_body()]).await;
    let out = drain_write_path_with(addr, "t", fast(), None).await;
    assert_eq!(out.verdict, DrainVerdict::QueuesEmpty);
    assert!(out.stats.flushed);
    assert_eq!(out.stats.verdict, DrainVerdict::QueuesEmpty);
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
    assert_eq!(unreachable.verdict, DrainVerdict::NeverScraped);
    assert_eq!(busy.verdict, DrainVerdict::QueuesNotEmpty);
    assert_eq!(unreachable.extractor_items_written, None);
    assert_eq!(busy.extractor_items_written, Some(5315));
}

/// The verdict is the record of why the wait ended; a drain block without
/// it cannot say whether its reads raced extraction, so it is refused.
#[test]
fn a_drain_block_without_a_verdict_is_refused() {
    let error = serde_json::from_str::<super::DrainBarrierStats>(
        r#"{"extractor_items_written":5315,"statement_rows_embedded":369,"flushed":false}"#,
    )
    .expect_err("the verdict is required");
    assert!(error.to_string().contains("verdict"), "{error}");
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
        assert_eq!(stats.verdict, verdict);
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
    let out = drain_write_path_with(stub_metrics(vec![idle_body()]).await, "t", fast(), None).await;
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

/// Settlement is read from the pending-work gauge, so a server without it
/// is refused at once — even when every declared stage reported, because a
/// scrape that cannot see the queues cannot bound the HyPE sweep or the
/// shared write activity either.
#[tokio::test]
async fn a_server_without_the_pending_work_gauge_is_refused_at_once() {
    for declared in [None, Some(ledger(3, 0))] {
        let addr = stub_metrics(vec![body_without_pending_work(369)]).await;
        let out = drain_write_path_with(addr, "t", fast(), declared.as_ref()).await;
        assert_eq!(out.verdict, DrainVerdict::PendingWorkGaugeMissing);
        assert!(!out.stats.flushed);
        assert!(!out.settled());
        assert!(
            out.waited_ms < 300,
            "refused after waiting {} ms instead of at the first scrape",
            out.waited_ms
        );
        assert_eq!(out.pending_at_end, None);
        assert_eq!(
            out.stats.statement_rows_embedded,
            Some(369),
            "the counters the scrape did carry are still recorded"
        );
        let err = out.require_settled().unwrap_err().to_string();
        assert!(err.contains(super::PENDING_WORK_GAUGE), "{err}");
        for worker in super::DRAIN_WORKERS {
            assert!(err.contains(worker), "the refusal names {worker}: {err}");
        }
    }
}

/// Housekeeping series of the gauge are not the write path's: a server
/// publishing only those has published nothing the barrier can read.
#[tokio::test]
async fn a_gauge_with_only_housekeeping_workers_is_refused() {
    let body = "brain_worker_pending_work{shard=\"0\",worker=\"decay\"} 0\n".to_owned();
    let out = drain_write_path_with(stub_metrics(vec![body]).await, "t", fast(), None).await;
    assert_eq!(out.verdict, DrainVerdict::PendingWorkGaugeMissing);
}

/// A gauge that vanishes mid-wait (a server restart, a wrong scrape target)
/// is refused on the first scrape without it instead of waiting out the cap.
#[tokio::test]
async fn a_gauge_that_disappears_mid_wait_is_refused_at_once() {
    let bodies = vec![busy_body(5), busy_body(5), body_without_pending_work(369)];
    let limits = DrainLimits {
        max_wait: Duration::from_millis(2000),
        ..fast()
    };
    let out = drain_write_path_with(stub_metrics(bodies).await, "t", limits, None).await;
    assert_eq!(out.verdict, DrainVerdict::PendingWorkGaugeMissing);
    assert!(
        out.waited_ms < 1000,
        "fell through to the cap: {} ms",
        out.waited_ms
    );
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

/// The give-up queue depth alone cannot make. Every write-path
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
/// wait that the queue depth alone cannot settle.
#[tokio::test]
async fn a_ledger_with_nothing_declared_does_not_settle_the_wait() {
    let addr = stub_metrics(vec![busy_body(7)]).await;
    let out = drain_write_path_with(addr, "t", fast(), Some(&DeclaredStageLedger::default())).await;
    assert_eq!(out.verdict, DrainVerdict::QueuesNotEmpty);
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
