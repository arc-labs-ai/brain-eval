//! The v1.0 acceptance orchestrator.
//!
//! Composes the pillars into one gated run and a single pass/fail report:
//! per-verb latency + throughput (Phase 2), recall quality (Phase 4), the
//! core black-box scenarios (Phase 3), and restart-recovery (Phase 3b).
//! This is the artifact that closes the acceptance scale-run gate.
//!
//! Two tiers of gate live in the same report:
//! - **Correctness** gates (scenarios, recall@1, restart-recovery) must
//!   pass anywhere, including a slow dev box.
//! - **Performance** gates (latency, throughput) only carry their spec
//!   meaning on quiet reference hardware; under emulation they report
//!   measured-vs-target honestly and will usually FAIL — that's expected.
//!
//! `all_pass()` is the release gate; run it at the spec scale (1M) on
//! reference hardware.

use std::net::SocketAddr;

use crate::blackbox::scale::{
    run_concurrent_throughput, run_recall_quality, run_scale, ConcurrentConfig, RecallTargets,
    ScaleConfig, ScaleReport, Targets,
};
use crate::blackbox::system::{
    kill_during_write, restart_recovery, run_admin_scenarios, run_core_scenarios,
    run_invariant_scenarios, run_typed_graph_scenarios, storage_footprint,
};
use crate::client::auth::KeyMinter;
use crate::client::harness::BrainEvalHarness;
use crate::client::server::DockerServerOpts;

/// One acceptance gate.
#[derive(Debug, Clone)]
pub struct Gate {
    /// Gate name (e.g. `latency:recall`, `restart_recovery`).
    pub name: String,
    /// `true` for performance gates whose verdict is only meaningful on
    /// reference hardware; informational on a dev box.
    pub perf: bool,
    /// Whether this gate passed.
    pub passed: bool,
    /// Human-readable explanation (why it passed / how it failed).
    pub detail: String,
}

/// Full acceptance run result.
#[derive(Debug, Clone)]
pub struct AcceptanceReport {
    /// All gates, in run order.
    pub gates: Vec<Gate>,
}

impl AcceptanceReport {
    /// Every gate passed — the release gate.
    #[must_use]
    pub fn all_pass(&self) -> bool {
        self.gates.iter().all(|g| g.passed)
    }

    /// Only the correctness (non-perf) gates passed — the meaningful
    /// verdict on non-reference hardware.
    #[must_use]
    pub fn correctness_pass(&self) -> bool {
        self.gates.iter().filter(|g| !g.perf).all(|g| g.passed)
    }

    /// Human-readable per-gate report.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut s = String::from("=== v1.0 acceptance report ===\n");
        for g in &self.gates {
            s.push_str(&format!(
                "  [{}]{} {} — {}\n",
                if g.passed { "PASS" } else { "FAIL" },
                if g.perf { " (perf)" } else { "" },
                g.name,
                g.detail,
            ));
        }
        s.push_str(&format!(
            "correctness: {}   overall: {}\n",
            yn(self.correctness_pass()),
            yn(self.all_pass()),
        ));
        s
    }
}

fn yn(b: bool) -> &'static str {
    if b {
        "PASS"
    } else {
        "FAIL"
    }
}

/// What to run.
#[derive(Debug, Clone)]
pub struct AcceptanceConfig {
    /// Server to run scale / recall / scenarios against.
    pub endpoint: SocketAddr,
    /// Load + probe sizes.
    pub scale: ScaleConfig,
    /// Concurrent-throughput run parameters.
    pub concurrent: ConcurrentConfig,
    /// Recall-quality corpus size.
    pub recall_n: usize,
    /// `top_k` for the recall-quality queries.
    pub recall_top_k: u32,
    /// Run the restart-recovery gate (boots its own server on a volume).
    pub run_restart_recovery: bool,
    /// Boot opts for the restart-recovery server (unique ports / volume).
    pub recovery_opts: DockerServerOpts,
    /// Run the kill-during-write chaos gate (boots its own server on a volume).
    pub run_chaos: bool,
    /// Boot opts for the chaos server (unique ports / volume).
    pub chaos_opts: DockerServerOpts,
    /// Run the storage-footprint gate (boots its own server on a volume).
    pub run_storage: bool,
    /// Boot opts for the storage server (unique ports / volume).
    pub storage_opts: DockerServerOpts,
    /// Memories to ingest for the storage-footprint gate.
    pub storage_n: usize,
    /// Disk-budget ceiling (bytes/memory) for the storage gate; `None` =
    /// informational (the dev-box default).
    pub storage_max_bytes_per_memory: Option<f64>,
}

/// Boot opts for a gate that owns its own server: a unique container name,
/// a unique port triple, and a named data volume.
///
/// `restart_recovery`, `kill_during_write` and `storage_footprint` all
/// refuse opts with no `data_volume` — they kill and re-boot a container and
/// have nothing to read back without one. Every config that can reach those
/// gates must therefore name a volume for each; `DockerServerOpts::default`
/// carries `data_volume: None` and makes the gate fail on arrival.
fn gate_opts(
    name: &str,
    data_port: u16,
    metrics_port: u16,
    admin_port: u16,
    volume: &str,
    arena_capacity: &str,
) -> DockerServerOpts {
    DockerServerOpts {
        container_name: name.to_string(),
        data_port,
        metrics_port,
        admin_port,
        data_volume: Some(volume.to_string()),
        arena_capacity: arena_capacity.to_string(),
        ..DockerServerOpts::default()
    }
}

impl AcceptanceConfig {
    /// A small, fast configuration for a dev-box smoke of the orchestrator.
    ///
    /// The three server-owning gates are off by default but fully
    /// configured, so turning one on — `BRAIN_EVAL_RESTART_RECOVERY=1` turns
    /// on restart-recovery — runs it rather than failing a correctness gate
    /// on a missing volume. Ports and container names are distinct from
    /// [`full_scale`](Self::full_scale)'s so a smoke and a reference run can
    /// share a box.
    #[must_use]
    pub fn smoke(endpoint: SocketAddr) -> Self {
        // The dev-box default arena; the smoke gates write hundreds of
        // memories, not a million.
        let arena = DockerServerOpts::default().arena_capacity;
        Self {
            endpoint,
            scale: ScaleConfig {
                ingest_n: 200,
                probe_n: 50,
                top_k: 10,
            },
            concurrent: ConcurrentConfig::smoke(),
            recall_n: 100,
            recall_top_k: 10,
            run_restart_recovery: false,
            recovery_opts: gate_opts(
                "brain-acc-smoke-recovery",
                28085,
                29095,
                29195,
                "brain-acc-smoke-recovery-data",
                &arena,
            ),
            run_chaos: false,
            chaos_opts: gate_opts(
                "brain-acc-smoke-chaos",
                28086,
                29096,
                29196,
                "brain-acc-smoke-chaos-data",
                &arena,
            ),
            run_storage: false,
            storage_opts: gate_opts(
                "brain-acc-smoke-storage",
                28087,
                29097,
                29197,
                "brain-acc-smoke-storage-data",
                &arena,
            ),
            storage_n: 2_000,
            storage_max_bytes_per_memory: None,
        }
    }

    /// The reference-hardware acceptance config at the spec's primary scale
    /// (1M memories + 500K statements, §19/06). The perf gates carry their
    /// spec meaning here; the storage gate enforces the ~10 KB/memory disk
    /// budget. Meant for a quiet 16-core / 64 GiB / NVMe box — it is far too
    /// heavy for an emulated dev container.
    #[must_use]
    pub fn full_scale(endpoint: SocketAddr) -> Self {
        // 1M slots × 1600 B ≈ 1.6 GiB of arena; size with headroom.
        const ARENA: &str = "2GiB";
        Self {
            endpoint,
            scale: ScaleConfig {
                ingest_n: 1_000_000,
                probe_n: 1_000,
                top_k: 10,
            },
            concurrent: ConcurrentConfig::default(),
            recall_n: 10_000,
            recall_top_k: 10,
            run_restart_recovery: true,
            recovery_opts: gate_opts(
                "brain-acc-recovery",
                28080,
                29091,
                29191,
                "brain-acc-recovery-data",
                ARENA,
            ),
            run_chaos: true,
            chaos_opts: gate_opts(
                "brain-acc-chaos",
                28081,
                29092,
                29192,
                "brain-acc-chaos-data",
                ARENA,
            ),
            run_storage: true,
            storage_opts: gate_opts(
                "brain-acc-storage",
                28082,
                29093,
                29193,
                "brain-acc-storage-data",
                ARENA,
            ),
            storage_n: 1_000_000,
            // Spec disk budget: ~8-10 GB per shard at 1M ⇒ ≤ ~10 KiB/memory.
            storage_max_bytes_per_memory: Some(10.0 * 1024.0),
        }
    }
}

/// The gates a scale run contributes: one per-verb latency gate.
///
/// Sustained ops/s is reported once, by the concurrent probe's `tput:*`
/// gates. The sequential probe contributes no throughput gate: its figure
/// is `1 / mean_latency` by construction, so it restated the latency gates
/// beside it under a floor that disagreed with the concurrent one for the
/// same verb.
fn scale_gates(report: &ScaleReport) -> Vec<Gate> {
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
    let mut gates = Vec::new();

    // --- scale: per-verb latency (perf gates) ------------------------
    match BrainEvalHarness::connect(cfg.endpoint).await {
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
            let minter = KeyMinter::from_external_env(cfg.endpoint);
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
    for o in run_core_scenarios(cfg.endpoint).await {
        gates.push(Gate {
            name: o.name.to_string(),
            perf: false,
            passed: o.passed,
            detail: o.detail,
        });
    }

    // --- typed-graph "E2" functional suite (correctness gates) -------
    for o in run_typed_graph_scenarios(cfg.endpoint).await {
        gates.push(Gate {
            name: o.name.to_string(),
            perf: false,
            passed: o.passed,
            detail: o.detail,
        });
    }

    // --- core-invariant "E5" suite (correctness gates) --------------
    for o in run_invariant_scenarios(cfg.endpoint).await {
        gates.push(Gate {
            name: o.name.to_string(),
            perf: false,
            passed: o.passed,
            detail: o.detail,
        });
    }

    // --- operator-admin "E7" suite: audit / rebuild / metrics
    //     (correctness gates; drive the admin plane + /metrics) --------
    for o in run_admin_scenarios(cfg.endpoint).await {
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

/// Lowercase hex of a 16-byte id.
fn hex16(id: [u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in id {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate(name: &str, perf: bool, passed: bool) -> Gate {
        Gate {
            name: name.into(),
            perf,
            passed,
            detail: String::new(),
        }
    }

    #[test]
    fn correctness_pass_ignores_perf_gates() {
        let r = AcceptanceReport {
            gates: vec![
                gate("latency:recall", true, false), // perf fail
                gate("recall_quality", false, true),
                gate("multi_space_isolation", false, true),
            ],
        };
        assert!(r.correctness_pass(), "perf fail must not sink correctness");
        assert!(!r.all_pass(), "a failing perf gate fails overall");
    }

    #[test]
    fn all_pass_requires_everything() {
        let r = AcceptanceReport {
            gates: vec![gate("a", true, true), gate("b", false, true)],
        };
        assert!(r.all_pass());
        assert!(r.correctness_pass());
    }

    /// A reader of the report must see one throughput gate per verb. The
    /// sequential probe's figure is `1 / mean_latency`, and its floors
    /// disagreed with the concurrent probe's for the same verb (encode 100
    /// vs 5000 ops/s), so the scale run contributes latency gates only.
    #[test]
    fn scale_contributes_latency_gates_only() {
        use crate::blackbox::scale::LatencyResult;
        let report = ScaleReport {
            ingested: 200,
            latency: vec![
                LatencyResult {
                    verb: "encode",
                    samples: 50,
                    p50_ms: 1.0,
                    p99_ms: 2.0,
                    target_p50_ms: 12.0,
                    target_p99_ms: 25.0,
                },
                LatencyResult {
                    verb: "recall",
                    samples: 50,
                    p50_ms: 1.0,
                    p99_ms: 2.0,
                    target_p50_ms: 10.0,
                    target_p99_ms: 50.0,
                },
            ],
        };
        let names: Vec<String> = scale_gates(&report).into_iter().map(|g| g.name).collect();
        assert_eq!(names, ["latency:encode", "latency:recall"]);
        assert!(
            !names.iter().any(|n| n.starts_with("throughput:")),
            "the sequential probe must not emit a throughput gate: {names:?}"
        );
    }

    /// `restart_recovery`, `kill_during_write` and `storage_footprint` all
    /// refuse opts without a `data_volume`, and they are correctness gates —
    /// so a config whose opts carry none turns the switch that enables a
    /// gate into a guaranteed `correctness_pass() == false`.
    #[test]
    fn every_server_owning_gate_has_a_volume_in_both_configs() {
        let ep = "127.0.0.1:18080".parse().expect("endpoint literal parses");
        for (label, cfg) in [
            ("smoke", AcceptanceConfig::smoke(ep)),
            ("full_scale", AcceptanceConfig::full_scale(ep)),
        ] {
            for (gate_name, opts) in [
                ("restart_recovery", &cfg.recovery_opts),
                ("kill_during_write", &cfg.chaos_opts),
                ("storage_footprint", &cfg.storage_opts),
            ] {
                assert!(
                    opts.data_volume.is_some(),
                    "{label}'s {gate_name} opts carry no data_volume: the gate \
                     can only fail, and it is a correctness gate"
                );
            }
        }
    }

    /// The three gates each boot their own container concurrently with the
    /// run's own server, so names, ports and volumes must not collide —
    /// within a config or between the two configs.
    #[test]
    fn gate_servers_do_not_collide() {
        let ep = "127.0.0.1:18080".parse().expect("endpoint literal parses");
        let smoke = AcceptanceConfig::smoke(ep);
        let full = AcceptanceConfig::full_scale(ep);
        let mut names = std::collections::HashSet::new();
        let mut ports = std::collections::HashSet::new();
        let mut volumes = std::collections::HashSet::new();
        for cfg in [&smoke, &full] {
            for opts in [&cfg.recovery_opts, &cfg.chaos_opts, &cfg.storage_opts] {
                assert!(
                    names.insert(opts.container_name.clone()),
                    "duplicate container name {}",
                    opts.container_name
                );
                for port in [opts.data_port, opts.metrics_port, opts.admin_port] {
                    assert!(ports.insert(port), "duplicate host port {port}");
                }
                let volume = opts
                    .data_volume
                    .clone()
                    .expect("every gate's opts name a volume");
                assert!(volumes.insert(volume.clone()), "duplicate volume {volume}");
            }
        }
        // The default server's own ports are not stolen by a gate.
        let default = DockerServerOpts::default();
        for port in [default.data_port, default.metrics_port, default.admin_port] {
            assert!(
                !ports.contains(&port),
                "gate port {port} collides with the default server"
            );
        }
    }
}
