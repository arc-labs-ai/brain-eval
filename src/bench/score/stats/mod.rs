//! Statistical primitives for trustworthy metric reporting.
//!
//! A bare point estimate ("accuracy = 0.6734") hides how much of the number is
//! signal and how much is noise. There are TWO INDEPENDENT SOURCES of noise in
//! this harness, they need different tools, and confusing them is how a
//! 2-point difference gets quoted as a result:
//!
//! 1. WHICH QUESTIONS LANDED IN THE SAMPLE. The benchmark is a sample of a
//!    population of possible questions; a different 199 would score
//!    differently. Bounded by [`bootstrap_ci`] over the PER-QUESTION scores of
//!    ONE run. Shrinks only by asking more questions.
//! 2. WHICH RUN YOU QUOTED. Repeating the identical protocol over the
//!    identical corpus does not reproduce the identical number, because
//!    retrieval is not deterministic. Bounded by [`metric_stability`] /
//!    [`noise_band`] over the PER-RUN values of several repetitions. Shrinks
//!    only by repeating the run.
//!
//! Neither bounds the other, and they add. Measured on the LoCoMo corpus
//! (`reports/conv26-llmjudge{,2,3}`: 199 questions, same judge, same pinned
//! prompt at temperature 0, three read-only repetitions over one persisted
//! corpus): run-to-run mean 0.6499, sample stddev 0.0227, observed spread
//! 0.0452. Question-sampling bootstrap 95% CI on the best of those three
//! (0.6734) is [0.608, 0.734] — ±0.063, WIDER than the run-to-run spread. The
//! GPT-4 baseline of 0.58 sits outside that interval for the best draw and
//! INSIDE it for the worst (0.6281 → [0.563, 0.699]), so which of the three
//! draws is quoted decides whether the gap exists at all. Publishing one draw
//! as a measurement is the bug these types exist to prevent.
//!
//! The three tools:
//!
//! - [`bootstrap_ci`] — a nonparametric bootstrap 95% confidence interval on
//!   any per-sample metric. Resample the per-question scores with replacement
//!   ~1000× and take the empirical 2.5/97.5 percentiles of the resample means.
//!   No distributional assumption, works for recall / accuracy / judge scores
//!   alike.
//! - [`metric_stability`] — the repeat-and-agree gate over repetition values,
//!   carrying its own [`SpreadBasis`] so a range of two observations can never
//!   be read as an interval.
//! - [`NoiseBand`] + [`regressed`] — a run-to-run noise band (mean ± `z·stddev`
//!   over repeated trunk runs) so a regression gate fires on *delta beyond
//!   noise*, not a bare threshold. This is what stops the gate from either
//!   flapping on jitter or silently absorbing a real drop.
//!
//! Determinism: [`bootstrap_ci_seeded`] takes an explicit seed so a gate is
//! reproducible; [`bootstrap_ci`] seeds from the sample itself (its length and
//! a digest of the values) so the same input always yields the same interval
//! without a caller-supplied seed.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::bench::config::RepeatScope;

mod sampling;
mod spread;
mod stage_latency;

pub use sampling::{
    bootstrap_ci, bootstrap_ci_seeded, bootstrap_ci_with, ConfidenceInterval, DEFAULT_RESAMPLES,
};
pub use spread::{mean, noise_band, regressed, sample_stddev, NoiseBand};
pub use stage_latency::{aggregate_stage_latency, StageLatencySample, StageLatencyStats};

/// Verdict for a repeated metric under the stability tolerance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StabilityVerdict {
    /// The repeated observations are within the configured tolerance.
    Stable,
    /// The repeated observations moved farther than the configured tolerance.
    Unstable,
}

/// Repetitions required before a spread is presented as an interval.
///
/// [`noise_band`] documents `k>=5`, and that is the threshold here. Below it
/// the Bessel-corrected stddev has at most three degrees of freedom, so the
/// band's own half-width carries more sampling error than the quantity it is
/// supposed to bound: a `±2σ` printed from two runs reads like a 95% interval
/// and is not one. Those repetitions report their observed range instead, and
/// [`SpreadBasis`] says which of the two a reader is looking at.
pub const MIN_BAND_REPETITIONS: usize = 5;

/// Band half-width in standard deviations for repetition noise bands.
/// `2.0` ≈ 95% coverage IF run-to-run values are roughly normal — the
/// assumption [`noise_band`] rests on and the reason a band is withheld below
/// [`MIN_BAND_REPETITIONS`], where the assumption cannot be checked at all.
pub const BAND_Z: f64 = 2.0;

/// What a metric's reported spread actually is.
///
/// Exists so no consumer has to infer the strength of a figure from the length
/// of a vector. A spread of `0.0` means "perfectly reproducible" under
/// [`Self::Band`] and "never repeated" under [`Self::Point`]; a formatter that
/// cannot tell them apart will print the second as the first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpreadBasis {
    /// One observation. No spread is measurable; this is a point estimate.
    Point,
    /// Two to [`MIN_BAND_REPETITIONS`]-1 observations. Observed min..max only.
    Range,
    /// At least [`MIN_BAND_REPETITIONS`] observations: a `mean ± z·stddev`
    /// run-to-run band is carried alongside the range.
    Band,
}

impl SpreadBasis {
    /// Classify a repetition count.
    #[must_use]
    pub const fn of(samples: usize) -> Self {
        if samples < 2 {
            Self::Point
        } else if samples < MIN_BAND_REPETITIONS {
            Self::Range
        } else {
            Self::Band
        }
    }

    /// Stable identifier recorded in benchmark reports.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::Range => "range",
            Self::Band => "band",
        }
    }
}

/// Repeated observations and the stability gate's summary for one metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricStability {
    /// The value produced by each repetition that produced one, in order.
    pub repetitions: Vec<f64>,
    /// Repetitions that produced NO value for this figure.
    ///
    /// Counted rather than dropped: a figure observed in two of three
    /// repetitions has a two-sample spread, and silently labelling it with the
    /// run's repetition count overstates the evidence behind it.
    #[serde(default)]
    pub missing: usize,
    /// Maximum minus minimum observed value.
    pub spread: f64,
    /// Median observed value.
    pub median: f64,
    /// Mean observed value — the centre of [`Self::band`].
    #[serde(default)]
    pub mean: f64,
    /// Bessel-corrected (n-1) sample standard deviation across repetitions.
    /// `0.0` for a single observation, where it is undefined.
    #[serde(default)]
    pub stddev: f64,
    /// Run-to-run band, present only at [`MIN_BAND_REPETITIONS`] or more.
    /// `None` is the honest answer below that, NOT a band of width zero.
    #[serde(default)]
    pub band: Option<NoiseBand>,
    /// Which of the two the spread above is.
    #[serde(default = "default_spread_basis")]
    pub basis: SpreadBasis,
    /// Maximum permitted spread.
    pub tolerance: f64,
    /// Whether the metric may be presented as a result.
    pub verdict: StabilityVerdict,
}

/// A figure read from an older report carried no basis; one observation is the
/// conservative reading, since it is the one that claims the least.
fn default_spread_basis() -> SpreadBasis {
    SpreadBasis::Point
}

impl MetricStability {
    /// Repetitions that actually produced a value.
    #[must_use]
    pub fn samples(&self) -> usize {
        self.repetitions.len()
    }

    /// One sentence naming the estimator behind this figure, for a report that
    /// prints the number. Says what the spread IS so a reader cannot mistake a
    /// range of two runs for a confidence interval.
    #[must_use]
    pub fn spread_statement(&self) -> String {
        let missing = if self.missing == 0 {
            String::new()
        } else {
            format!(
                "; {} repetition(s) produced no value for this figure",
                self.missing
            )
        };
        match self.basis {
            SpreadBasis::Point => format!(
                "single observation — point estimate, no spread measured; needs {MIN_BAND_REPETITIONS} repetitions for an interval{missing}"
            ),
            SpreadBasis::Range => format!(
                "observed range over {} repetitions (min..max), NOT a confidence interval; an interval needs {MIN_BAND_REPETITIONS}{missing}",
                self.samples()
            ),
            SpreadBasis::Band => self.band.map_or_else(
                || "band unavailable".to_owned(),
                |band| {
                    format!(
                        "run-to-run band over {} repetitions: {:.4} ± {:.4} (mean ± {}σ, assumes roughly normal run-to-run values){missing}",
                        self.samples(),
                        band.mean,
                        band.z * band.stddev,
                        band.z
                    )
                },
            ),
        }
    }
}

/// Stability details for headline, per-dimension and per-capability figures.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StabilityReport {
    /// Repetition scope: `read` reuses one corpus; `full` includes ingest variance.
    #[serde(default)]
    pub scope: RepeatScope,
    /// Repetitions the figures below were built from.
    ///
    /// AUTHORITATIVE, unlike `Comparability::repetitions`: the report a
    /// stability run publishes is the one its single ingest pass produced, so
    /// that field reads `1` however many times the run actually repeated. Any
    /// consumer stating an N must state this one.
    #[serde(default)]
    pub repetitions: usize,
    /// Stability details keyed by headline metric name.
    pub headline: BTreeMap<String, MetricStability>,
    /// Accuracy stability keyed by evaluation-dimension tag.
    ///
    /// Flat rather than nested like [`Self::per_capability`] because
    /// `DimensionMetrics` carries accuracy and counts only — there is no
    /// second metric to key on, and an extra level would imply one exists.
    #[serde(default)]
    pub per_dimension: BTreeMap<String, MetricStability>,
    /// Stability details keyed by capability id, then metric name.
    pub per_capability: BTreeMap<String, BTreeMap<String, MetricStability>>,
    /// Published figures this gate could NOT bound, and why.
    ///
    /// A figure absent from this report and from the maps above is invisible;
    /// a reader then sees a naked point estimate beside figures carrying a
    /// spread and has no way to tell which is which. Naming the gap is the
    /// whole point of the field.
    #[serde(default)]
    pub unbounded: BTreeMap<String, String>,
    /// Which [`Self::headline`] key holds the benchmark's declared retrieval
    /// signal metric, so a reader knows which spread governs the number the
    /// benchmark asks to be judged on. `None` when that figure is unbounded.
    #[serde(default)]
    pub signal_figure: Option<String>,
    /// Question-sampling 95% CI on the PUBLISHED run's headline accuracy, from
    /// its per-question graded scores.
    ///
    /// This is the OTHER axis of uncertainty and it is usually the larger one:
    /// it bounds "a different 199 questions would have scored differently",
    /// which no number of repetitions reduces. Kept beside the repetition
    /// figures because quoting a headline against a baseline needs both, and
    /// on the measured LoCoMo runs the two are the same order of magnitude.
    #[serde(default)]
    pub accuracy_sampling_ci: Option<ConfidenceInterval>,
}

impl StabilityReport {
    /// Number of repetition observations represented by this summary.
    #[must_use]
    pub const fn repetition_count(&self) -> usize {
        self.repetitions
    }

    /// Returns true when any published figure exceeded the tolerance.
    #[must_use]
    pub fn is_unstable(&self) -> bool {
        self.figures()
            .any(|m| m.verdict == StabilityVerdict::Unstable)
    }

    /// Every figure in the report, across all three breakdowns.
    pub fn figures(&self) -> impl Iterator<Item = &MetricStability> {
        self.headline
            .values()
            .chain(self.per_dimension.values())
            .chain(self.per_capability.values().flat_map(BTreeMap::values))
    }
}

/// Compute the repeat-and-agree gate for one metric.
///
/// Takes one slot PER REPETITION, `None` where that repetition produced no
/// value for the figure, so the result can distinguish "three runs agreed"
/// from "one run reported it and two did not". Returns `None` only when no
/// repetition produced a value at all — the caller records that figure as
/// unbounded rather than omitting it.
///
/// The verdict is a tolerance check on the observed range. A SINGLE
/// observation is forced [`StabilityVerdict::Unstable`] regardless of
/// tolerance: its spread is `0.0` because nothing was repeated, and letting
/// that pass the gate is exactly how an unrepeated draw gets quoted as a
/// reproducible result.
#[must_use]
pub fn metric_stability(observations: &[Option<f64>], tolerance: f64) -> Option<MetricStability> {
    let values: Vec<f64> = observations.iter().copied().flatten().collect();
    if values.is_empty() {
        return None;
    }
    let missing = observations.len() - values.len();
    let mut sorted = values.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let spread = sorted[sorted.len() - 1] - sorted[0];
    let median = if sorted.len().is_multiple_of(2) {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    } else {
        sorted[sorted.len() / 2]
    };
    let mean = mean(&values);
    let basis = SpreadBasis::of(values.len());
    Some(MetricStability {
        missing,
        spread,
        median,
        mean,
        stddev: sample_stddev(&values, mean),
        band: match basis {
            SpreadBasis::Band => noise_band(&values, BAND_Z),
            SpreadBasis::Point | SpreadBasis::Range => None,
        },
        basis,
        tolerance,
        verdict: if values.len() >= 2 && spread <= tolerance {
            StabilityVerdict::Stable
        } else {
            StabilityVerdict::Unstable
        },
        repetitions: values,
    })
}

#[cfg(test)]
mod stability_tests {
    use super::{metric_stability, SpreadBasis, StabilityVerdict, BAND_Z, MIN_BAND_REPETITIONS};

    /// All repetitions produced a value.
    fn seen(values: &[f64]) -> Vec<Option<f64>> {
        values.iter().copied().map(Some).collect()
    }

    #[test]
    fn spread_is_maximum_minus_minimum_and_median_is_reported() {
        let metric = metric_stability(&seen(&[0.8, 0.2, 0.5]), 0.6).expect("non-empty");
        assert!((metric.spread - 0.6).abs() < f64::EPSILON);
        assert!((metric.median - 0.5).abs() < f64::EPSILON);
        assert_eq!(metric.samples(), 3);
        assert_eq!(metric.missing, 0);
    }

    #[test]
    fn verdict_is_stable_at_tolerance_and_unstable_on_either_side() {
        assert_eq!(
            metric_stability(&seen(&[0.2, 0.5]), 0.3)
                .expect("non-empty")
                .verdict,
            StabilityVerdict::Stable
        );
        assert_eq!(
            metric_stability(&seen(&[0.2, 0.5]), 0.299)
                .expect("non-empty")
                .verdict,
            StabilityVerdict::Unstable
        );
        assert_eq!(
            metric_stability(&seen(&[0.2, 0.5]), 0.301)
                .expect("non-empty")
                .verdict,
            StabilityVerdict::Stable
        );
    }

    /// A lone observation has a spread of zero because nothing was repeated,
    /// which must not read as agreement.
    #[test]
    fn one_observation_is_a_point_estimate_and_never_passes_the_gate() {
        let metric = metric_stability(&seen(&[0.73]), 1.0).expect("non-empty");
        assert_eq!(metric.repetitions, vec![0.73]);
        assert_eq!(metric.spread, 0.0);
        assert_eq!(metric.median, 0.73);
        assert_eq!(metric.basis, SpreadBasis::Point);
        assert!(metric.band.is_none());
        assert_eq!(metric.verdict, StabilityVerdict::Unstable);
        assert!(metric.spread_statement().contains("point estimate"));
    }

    #[test]
    fn no_repetition_produced_a_value_means_no_figure() {
        assert!(metric_stability(&[], 0.0).is_none());
        assert!(metric_stability(&[None, None, None], 0.0).is_none());
    }

    /// A figure one run reported and two did not carries two-sample evidence,
    /// not three.
    #[test]
    fn missing_observations_are_counted_not_dropped() {
        let metric =
            metric_stability(&[Some(0.4), None, Some(0.6)], 0.5).expect("some observations");
        assert_eq!(metric.samples(), 2);
        assert_eq!(metric.missing, 1);
        assert!(metric.spread_statement().contains("1 repetition(s)"));
    }

    /// The threshold that separates "range" from "interval".
    #[test]
    fn a_band_appears_only_at_the_minimum_repetition_count() {
        let below = metric_stability(&seen(&[0.60, 0.62, 0.64, 0.66]), 1.0).expect("non-empty");
        assert_eq!(below.samples(), MIN_BAND_REPETITIONS - 1);
        assert_eq!(below.basis, SpreadBasis::Range);
        assert!(below.band.is_none(), "4 runs cannot support an interval");
        assert!(below
            .spread_statement()
            .contains("NOT a confidence interval"));

        let at = metric_stability(&seen(&[0.60, 0.62, 0.64, 0.66, 0.68]), 1.0).expect("non-empty");
        assert_eq!(at.basis, SpreadBasis::Band);
        let band = at.band.expect("5 runs support a band");
        assert!((band.mean - 0.64).abs() < 1e-9);
        assert_eq!(band.samples, MIN_BAND_REPETITIONS);
        assert!((band.z - BAND_Z).abs() < f64::EPSILON);
        assert!(at.spread_statement().contains("run-to-run band"));
    }

    /// The measured LoCoMo spread: three read-only repetitions over one
    /// persisted corpus. Three is below the band threshold, so the figure
    /// reports a range — and the default zero tolerance refuses it.
    #[test]
    fn the_measured_locomo_repetitions_are_a_range_and_fail_the_default_gate() {
        let metric = metric_stability(
            &seen(&[
                0.628_140_703_517_588,
                0.648_241_206_030_150_8,
                0.673_366_834_170_854_3,
            ]),
            0.0,
        )
        .expect("non-empty");
        assert!((metric.spread - 0.045_226).abs() < 1e-5, "{metric:?}");
        assert!((metric.mean - 0.649_916).abs() < 1e-5, "{metric:?}");
        assert!((metric.stddev - 0.022_660).abs() < 1e-5, "{metric:?}");
        assert_eq!(metric.basis, SpreadBasis::Range);
        assert_eq!(metric.verdict, StabilityVerdict::Unstable);
    }

    /// Every breakdown gates the run, not just the headline.
    #[test]
    fn an_unstable_dimension_fails_the_gate_on_its_own() {
        let mut report = super::StabilityReport::default();
        report.headline.insert(
            "accuracy".to_owned(),
            metric_stability(&seen(&[0.5, 0.5]), 0.0).expect("non-empty"),
        );
        assert!(!report.is_unstable(), "a stable headline alone passes");
        assert_eq!(report.figures().count(), 1);

        report.per_dimension.insert(
            "multi_hop".to_owned(),
            metric_stability(&seen(&[0.4, 0.6]), 0.0).expect("non-empty"),
        );
        assert!(report.is_unstable(), "per-dimension movement must gate");
        assert_eq!(report.figures().count(), 2);
    }
}
