//! Write-side extraction yield and the server's extractor health tag.

use crate::bench::probe::export_graph;
use crate::client::harness::BrainEvalHarness;

use super::ProbeError;

/// Scrape the server's extractor metrics and format a one-line health tag
/// for the WRITE row: how many memories each tier RAN on, how many tier runs
/// FAILED, and how many candidates were dropped (apply-skip + schema-filter +
/// generic drops). `failed=0 dropped=0` means every stage completed cleanly.
/// Counters are cumulative server-wide — exact for a fresh single-conversation
/// run; a coarse upper bound across multiple conversations in one process.
pub async fn extraction_health(addr: std::net::SocketAddr) -> String {
    use crate::bench::report::run_report::ExtractionHealth;
    use crate::client::metrics::PrometheusMetrics;
    let Ok(m) = PrometheusMetrics::scrape(addr).await else {
        return String::new();
    };
    ExtractionHealth::from_metrics(&m).health_tag()
}

/// The per-conversation extraction totals (deduped by display string).
pub struct ExtractionYield {
    pub entities: usize,
    pub statements: usize,
    pub relations: usize,
}

/// Count distinct nodes and facts from the space's bounded graph export.
pub async fn count_graph(harness: &BrainEvalHarness) -> Result<ExtractionYield, ProbeError> {
    let graph = export_graph(harness).await?;
    Ok(ExtractionYield {
        entities: graph.entities.len(),
        statements: graph.statements.len(),
        relations: graph.relations.len(),
    })
}
