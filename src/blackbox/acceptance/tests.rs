use super::run::scale_gates;
use super::*;
use crate::blackbox::scale::ScaleReport;
use crate::client::server::DockerServerOpts;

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
