//! `system acceptance`, `system soak` and `system reclaim-latency`: gated suites against a running server.

use std::io::{self, Write as _};
use std::net::SocketAddr;
use std::process::ExitCode;
use std::time::Duration;

use brain_eval::blackbox::acceptance::{run_acceptance, AcceptanceConfig};
use brain_eval::blackbox::scale::{prepare_reclaim_corpus, run_reclaim_latency};
use brain_eval::blackbox::soak::{run_soak, SoakConfig};
use brain_eval::cli::{AcceptanceArgs, ReclaimLatencyArgs, ReclaimMode, SoakArgs};
use brain_eval::client::metrics::metrics_addr;
use brain_eval::client::{admin::AdminClient, auth::KeyMinter, ServerHandle};
use brain_eval::config::process_environment;

/// Select the acceptance config: `--full` picks the
/// reference-hardware full-scale config (1M memories, with the storage and
/// chaos gates wired on); the default is the dev-box smoke config. Split out
/// so the flag→config mapping is unit-testable without a live server.
pub fn acceptance_config(endpoint: SocketAddr, full: bool) -> AcceptanceConfig {
    if full {
        AcceptanceConfig::full_scale(endpoint)
    } else {
        AcceptanceConfig::smoke(endpoint)
    }
}

/// `brain-eval system acceptance` — run the v1.0 acceptance suite and gate
/// on it. Correctness gates must pass everywhere; performance gates are
/// informational off reference hardware. `--restart-recovery` adds the
/// (slower, docker-booting) restart-recovery gate. `--full` selects the
/// reference-hardware full-scale config, which additionally reaches the
/// storage-footprint and kill-during-write chaos gates — far too heavy for
/// an emulated dev container.
pub async fn acceptance_cmd(args: &AcceptanceArgs) -> ExitCode {
    let (endpoint, full) = (args.endpoint(), args.full());
    println!(
        "brain-eval :: v1.0 acceptance{}",
        if full { " (full-scale)" } else { "" }
    );
    println!("  endpoint : {endpoint}");
    println!();

    let mut cfg = acceptance_config(endpoint, full);
    // The flag opts smoke into the restart-recovery gate; it never turns
    // off the gate that `full_scale` already enables.
    cfg.run_restart_recovery = cfg.run_restart_recovery || args.restart_recovery();

    let report = run_acceptance(cfg).await;
    print!("{}", report.to_text());

    if report.all_pass() {
        println!("acceptance: PASS (all gates, including performance)");
        ExitCode::SUCCESS
    } else if report.correctness_pass() {
        println!(
            "acceptance: correctness PASS; performance gates need reference \
             hardware (16c/64GB/NVMe) to be meaningful — see the report above"
        );
        ExitCode::SUCCESS
    } else {
        eprintln!("acceptance: FAIL — a correctness gate did not pass");
        ExitCode::from(1)
    }
}

/// The `--full` / `--secs` → [`SoakConfig`] mapping. Split out
/// so the selection is unit-testable without a live server, as
/// [`acceptance_config`] is.
///
/// The duration override applies to whichever config was selected and
/// changes nothing else: a shortened reference run keeps the strict
/// thresholds.
pub fn soak_config(reference: bool, secs: Option<u64>) -> SoakConfig {
    let mut cfg = if reference {
        SoakConfig::reference_48h()
    } else {
        SoakConfig::smoke()
    };
    if let Some(secs) = secs {
        cfg.duration = Duration::from_secs(secs);
    }
    cfg
}

/// How many samples a config's duration yields at its sampling interval —
/// what the drift and leak guards have to compare.
pub fn planned_samples(cfg: &SoakConfig) -> u64 {
    cfg.duration.as_secs() / cfg.sample_every.as_secs().max(1)
}

/// `brain-eval system soak` — sustained workload + drift sampling.
///
/// `--full` selects the 48 h reference-hardware
/// config: the committed recall@1 floor, the ≤10%-over-48h RSS target, and
/// 5-minute sampling. The default is the dev-box smoke, whose floor and
/// tolerances are calibrated for a five-second run and gate nothing over a
/// long one.
///
/// `--secs` overrides the selected config's duration, so the
/// strict thresholds can be exercised briefly. The drift and leak guards
/// compare samples against each other and report PASS when a run gave them
/// too few to compare, so a shortened reference run says on stdout how many
/// samples it will take and that a pass is not a stability result.
pub async fn soak_cmd(args: &SoakArgs) -> ExitCode {
    let (endpoint, reference, secs) = (args.endpoint(), args.full(), args.secs());
    let cfg = soak_config(reference, secs);
    let samples = planned_samples(&cfg);

    println!(
        "brain-eval :: soak ({}s{})",
        cfg.duration.as_secs(),
        if reference {
            ", reference thresholds"
        } else {
            ""
        }
    );
    println!("  endpoint : {endpoint}");
    println!(
        "  samples  : {samples} at one per {}s",
        cfg.sample_every.as_secs()
    );
    if reference && secs.is_some() {
        println!(
            "  note     : this run keeps the reference thresholds over {}s, which takes \
             {samples} sample(s). The latency-drift and RSS-leak guards compare samples \
             against each other and report PASS when a run gave them too few, so a pass \
             here is not a stability result — only the recall@1 floor is fully gated.",
            cfg.duration.as_secs()
        );
    }
    println!();

    let server = ServerHandle::external(endpoint, &process_environment());
    match run_soak(&server, &cfg).await {
        Ok(report) => {
            print!("{}", report.to_text());
            if report.healthy() {
                ExitCode::SUCCESS
            } else {
                eprintln!("soak: FAIL — errors or recall drift detected");
                ExitCode::from(1)
            }
        }
        Err(e) => {
            eprintln!("error: soak run failed: {e}");
            ExitCode::from(1)
        }
    }
}

/// `brain-eval system reclaim-latency` — prepare a recall corpus, or measure
/// open-loop latency in one while Brain reclaims space.
pub async fn reclaim_latency_cmd(options: &ReclaimLatencyArgs) -> ExitCode {
    let endpoint = options.endpoint();
    let environment = process_environment();
    let minter = KeyMinter::external(endpoint, &environment);
    let space = match options.mode() {
        ReclaimMode::Prepare { memories, spaces } => {
            let space = uuid::Uuid::new_v4();
            if let Err(error) =
                writeln!(io::stdout(), "recall space {space}").and_then(|()| io::stdout().flush())
            {
                eprintln!("error: could not print recall space: {error}");
                return ExitCode::from(1);
            }
            return match prepare_reclaim_corpus(endpoint, &minter, space, memories, spaces).await {
                Ok(()) => {
                    println!("recall space {space}");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("error: corpus preparation failed: {error}");
                    ExitCode::from(1)
                }
            };
        }
        ReclaimMode::Measure { recall_space } => recall_space,
    };

    let admin = AdminClient::external(endpoint, &environment);
    let json = options.json();
    let config = options.config(metrics_addr(endpoint, &environment));
    match run_reclaim_latency(endpoint, &minter, &admin, space, &config).await {
        Ok(report) => {
            if json {
                match serde_json::to_string_pretty(&report) {
                    Ok(json) => println!("{json}"),
                    Err(error) => {
                        eprintln!("error: could not serialize reclaim latency report: {error}");
                        return ExitCode::from(1);
                    }
                }
            } else {
                print!("{}", report.to_text());
            }
            if report.verdict().is_pass() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(error) => {
            eprintln!("error: reclaim latency run failed: {error}");
            ExitCode::from(1)
        }
    }
}
