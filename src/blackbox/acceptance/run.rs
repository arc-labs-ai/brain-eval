//! The acceptance run: every pillar's outcome folded into gates.

use super::{AcceptanceConfig, AcceptanceReport, Gate};
use crate::blackbox::marker::hex16;
use crate::blackbox::scale::{
    run_concurrent_throughput, run_recall_quality, run_scale, RecallTargets, ScaleReport, Targets,
};
use crate::blackbox::system::{
    kill_during_write, restart_recovery, run_admin_scenarios, run_core_scenarios,
    run_invariant_scenarios, run_typed_graph_scenarios, storage_footprint,
};
use crate::client::server::ServerHandle;

/// The gates a scale run contributes: one per-verb latency gate.
///
/// Sustained ops/s is reported once, by the concurrent probe's `tput:*`
/// gates. The sequential probe contributes no throughput gate: its figure
/// is `1 / mean_latency` by construction, so it restated the latency gates
/// beside it under a floor that disagreed with the concurrent one for the
/// same verb.
pub fn scale_gates(report: &ScaleReport) -> Vec<Gate> {
    report
        .latency
        .iter()
        .map(|l| Gate {
            name: format!("latency:{}", l.verb),
            perf: true,
            passed: l.pass(),
            detail: format!(
                "p50 {:.3}ms (≤{:.0}) p99 {:.3}ms (≤{:.0})",
                l.p50_ms, l.target_p50_ms, l.p99_ms, l.target_p99_ms
            ),
        })
        .collect()
}

/// Run the acceptance suite and return the gated report.
pub async fn run_acceptance(cfg: AcceptanceConfig) -> AcceptanceReport {
    let server = ServerHandle::external(cfg.endpoint, &crate::config::process_environment());
    let mut gates = Vec::new();

    // --- scale: per-verb latency (perf gates) ------------------------
    match server.connect().await {
        Ok(harness) => {
            match run_scale(harness.client(), &cfg.scale, &Targets::default()).await {
                Ok(report) => gates.extend(scale_gates(&report)),
                Err(e) => gates.push(Gate {
                    name: "scale".into(),
                    perf: true,
                    passed: false,
                    detail: format!("scale run errored: {e}"),
                }),
            }

            // --- concurrent throughput (perf ops/s + correctness no-error)
            let minter = server.key_minter();
            match run_concurrent_throughput(&minter, cfg.endpoint, &cfg.concurrent).await {
                Ok(report) => {
                    for r in &report.results {
                        gates.push(Gate {
                            name: format!("tput:{}", r.verb),
                            perf: true,
                            passed: r.meets_floor(),
                            detail: format!(
                                "{:.1} ops/s (≥{:.0}) over {} clients; p50 {:.2}ms p99 {:.2}ms; \
                                 ops={} err={} timeout={}",
                                r.ops_per_sec,
                                r.target_ops_per_sec,
                                r.clients,
                                r.p50_ms,
                                r.p99_ms,
                                r.ops,
                                r.errors,
                                r.timeouts,
                            ),
                        });
                        // Per-verb latency budget (spec §19.02 / acceptance
                        // gate) under concurrency. A verb whose spec bounds
                        // only P50 shows an unbounded (inf) P99 target.
                        let lt = r.latency_target;
                        gates.push(Gate {
                            name: format!("latency:tput:{}", r.verb),
                            perf: true,
                            passed: r.meets_latency(),
                            detail: format!(
                                "p50 {:.2}ms (≤{:.0}) p99 {:.2}ms (≤{:.0})",
                                r.p50_ms, lt.p50_ms, r.p99_ms, lt.p99_ms
                            ),
                        });
                    }
                    // Handling N concurrent clients with zero failed ops is a
                    // correctness property — it must hold on any hardware.
                    gates.push(Gate {
                        name: "concurrent_no_errors".into(),
                        perf: false,
                        passed: report.no_errors(),
                        detail: report.error_summary(),
                    });
                }
                Err(e) => gates.push(Gate {
                    name: "concurrent_no_errors".into(),
                    perf: false,
                    passed: false,
                    detail: format!("concurrent throughput run errored: {e}"),
                }),
            }

            // --- recall quality (correctness gate) -------------------
            let salt = hex16(harness.space_id());
            match run_recall_quality(
                harness.client(),
                cfg.recall_n,
                cfg.recall_top_k,
                &salt,
                &RecallTargets::default(),
            )
            .await
            {
                Ok(rq) => gates.push(Gate {
                    name: "recall_quality".into(),
                    perf: false,
                    passed: rq.pass(),
                    detail: rq.to_text(),
                }),
                Err(e) => gates.push(Gate {
                    name: "recall_quality".into(),
                    perf: false,
                    passed: false,
                    detail: format!("recall probe errored: {e}"),
                }),
            }
            let _ = harness.close().await;
        }
        Err(e) => gates.push(Gate {
            name: "connect".into(),
            perf: false,
            passed: false,
            detail: format!("could not connect to {}: {e}", cfg.endpoint),
        }),
    }

    // --- core scenarios (correctness gates) --------------------------
    for o in run_core_scenarios(&server).await {
        gates.push(Gate {
            name: o.name.to_string(),
            perf: false,
            passed: o.passed,
            detail: o.detail,
        });
    }

    // --- typed-graph "E2" functional suite (correctness gates) -------
    for o in run_typed_graph_scenarios(&server).await {
        gates.push(Gate {
            name: o.name.to_string(),
            perf: false,
            passed: o.passed,
            detail: o.detail,
        });
    }

    // --- core-invariant "E5" suite (correctness gates) --------------
    for o in run_invariant_scenarios(&server).await {
        gates.push(Gate {
            name: o.name.to_string(),
            perf: false,
            passed: o.passed,
            detail: o.detail,
        });
    }

    // --- operator-admin "E7" suite: audit / rebuild / metrics
    //     (correctness gates; drive the admin plane + /metrics) --------
    for o in run_admin_scenarios(&server).await {
        gates.push(Gate {
            name: o.name.to_string(),
            perf: false,
            passed: o.passed,
            detail: o.detail,
        });
    }

    // --- restart-recovery (correctness gate; boots its own server) ---
    if cfg.run_restart_recovery {
        let o = restart_recovery(cfg.recovery_opts.clone()).await;
        gates.push(Gate {
            name: o.name.to_string(),
            perf: false,
            passed: o.passed,
            detail: o.detail,
        });
    }

    // --- kill-during-write chaos (correctness gate; boots its own server) ---
    if cfg.run_chaos {
        let o = kill_during_write(cfg.chaos_opts.clone()).await;
        gates.push(Gate {
            name: o.name.to_string(),
            perf: false,
            passed: o.passed,
            detail: o.detail,
        });
    }

    // --- storage footprint (correctness gate; boots its own server) ---
    if cfg.run_storage {
        let o = storage_footprint(
            cfg.storage_opts.clone(),
            cfg.storage_n,
            cfg.storage_max_bytes_per_memory,
        )
        .await;
        gates.push(Gate {
            name: o.name.to_string(),
            perf: false,
            passed: o.passed,
            detail: o.detail,
        });
    }

    AcceptanceReport { gates }
}
