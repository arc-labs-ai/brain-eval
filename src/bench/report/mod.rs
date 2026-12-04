//! What the eval produces.
//!
//! - [`shape`]      — `BenchmarkReport`, `BenchmarkMeta`, `CompetitorRow`.
//! - [`baselines`]  — published competitor numbers per benchmark.
//! - [`mod@format`]     — writers (`json`, `text`; `html` slots in here).

pub mod baselines;
pub mod category;
pub mod format;
pub mod run_report;
pub mod shape;
mod stability;

pub use baselines::{
    beam_competitor_baselines, dmr_competitor_baselines, lexical_stress_competitor_baselines,
    locomo_competitor_baselines, longmemeval_s_competitor_baselines,
    paraphrase_stress_competitor_baselines, rule_execution_competitor_baselines,
    smoke_competitor_baselines, supersession_stress_competitor_baselines, CompetitorBaselines,
};
pub use category::{aggregate_categories, category_meaning, CategoryMetrics};
pub use format::Reporter;
pub use shape::{
    AssemblyRefusal, AssemblyRefusalReason, BenchmarkMeta, BenchmarkReport, CompetitorRow,
    RepeatedReportError,
};

pub use stability::build_stability_report;
