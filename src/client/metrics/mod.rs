//! Minimal Prometheus `/metrics` scraper.
//!
//! The soak and storage gates read the server's own gauges
//! (`process_memory_resident_bytes`, `brain_wal_size_bytes`,
//! `brain_metadata_size_bytes`, the arena gauges) rather than reaching into
//! the container. brain-eval has no HTTP client dependency, so this issues a
//! bare `GET /metrics` over a TCP socket and parses the exposition text.
//!
//! The parser is deliberately tiny: it strips comments, takes the sample
//! value before an optional timestamp, and the family name as the
//! text before `{` (labels) or the first space. Multiple shard-labeled
//! lines of the same family are summed by [`PrometheusMetrics::sum`].

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::ops::Range;

use crate::client::Environment;

mod labels;
mod parse;

use labels::{decode_label_value, label_value};

/// Environment variable overriding the Prometheus `/metrics` listener port
/// for an external server. Defaults to [`DEFAULT_METRICS_PORT`].
pub const ENV_METRICS_PORT: &str = "BRAIN_EVAL_METRICS_PORT";
/// Default `/metrics` listener port (matches the server's `metrics_addr`
/// port in the standard three-port layout: data / metrics / admin).
pub const DEFAULT_METRICS_PORT: u16 = 9091;

/// Resolve the `/metrics` address for an external server: the data-plane IP
/// plus [`ENV_METRICS_PORT`] in `env` (default [`DEFAULT_METRICS_PORT`]).
#[must_use]
pub fn metrics_addr(data_plane: SocketAddr, env: &Environment) -> SocketAddr {
    let port = env
        .var(ENV_METRICS_PORT)
        .and_then(|p| p.parse::<u16>().ok())
        .unwrap_or(DEFAULT_METRICS_PORT);
    SocketAddr::new(data_plane.ip(), port)
}

/// A parsed `/metrics` scrape — one private `Sample` per exposition line.
#[derive(Debug, Clone, Default)]
pub struct PrometheusMetrics {
    text: Box<str>,
    samples: Vec<Sample>,
    labels: Vec<LabelSpan>,
}

/// One exposition line: family name, its raw `{...}` label body (empty when
/// unlabeled), and the value. The label body is kept so callers can sum a
/// single tier/status series, not just the whole family.
#[derive(Debug, Clone)]
struct Sample {
    name: Range<usize>,
    raw_labels: Range<usize>,
    labels: Option<Range<usize>>,
    value: Option<f64>,
    counter: CounterObservation,
}

impl Sample {
    fn name<'a>(&self, text: &'a str) -> &'a str {
        &text[self.name.clone()]
    }

    fn raw_labels<'a>(&self, text: &'a str) -> &'a str {
        &text[self.raw_labels.clone()]
    }

    fn parsed_labels<'a>(&self, labels: &'a [LabelSpan]) -> Option<&'a [LabelSpan]> {
        self.labels.as_ref().map(|range| &labels[range.clone()])
    }
}

#[derive(Debug, Clone)]
struct LabelSpan {
    name: Range<usize>,
    value: Range<usize>,
}

impl PrometheusMetrics {
    /// Sum every sample of `family` (e.g. all per-shard lines of
    /// `brain_wal_size_bytes`). `None` if the family is absent.
    #[must_use]
    pub fn sum(&self, family: &str) -> Option<f64> {
        let mut found = false;
        let mut total = 0.0;
        for s in self.family_samples(family) {
            if let Some(value) = s.value {
                found = true;
                total += value;
            }
        }
        found.then_some(total)
    }

    /// Sum every sample of `family` whose label body contains
    /// `label_contains` (a raw substring like `tier="llm",status="ran"`).
    /// `None` if no such sample exists — lets a caller read one tier/status
    /// series out of a multi-labeled counter.
    #[must_use]
    pub fn sum_where(&self, family: &str, label_contains: &str) -> Option<f64> {
        let mut found = false;
        let mut total = 0.0;
        for s in self
            .family_samples(family)
            .filter(|sample| sample.raw_labels(&self.text).contains(label_contains))
        {
            if let Some(value) = s.value {
                found = true;
                total += value;
            }
        }
        found.then_some(total)
    }

    /// Sum every sample of `family`, grouped by the value of one label.
    ///
    /// For a counter the server deliberately keeps low-cardinality on a
    /// `reason`-style label, the breakdown is the whole value of the metric: a
    /// scalar total says 65 items were dropped, while the grouping says which
    /// rule dropped them. Collapsing the label at scrape time threw that away
    /// and made one real investigation reconstruct it from the graph rows.
    ///
    /// Samples whose labels do not carry `label` are grouped under the empty
    /// string rather than discarded, so a total computed from this map still
    /// matches [`Self::sum`].
    #[must_use]
    pub fn sum_by_label(&self, family: &str, label: &str) -> BTreeMap<String, f64> {
        let mut out: BTreeMap<String, f64> = BTreeMap::new();
        let needle = format!("{label}=\"");
        for s in self.family_samples(family) {
            if let Some(value) = s.value {
                let key = label_value(s.raw_labels(&self.text), &needle).unwrap_or_default();
                *out.entry(key).or_insert(0.0) += value;
            }
        }
        out
    }

    /// Observe a counter family, validating each constituent before checked reduction.
    #[must_use]
    pub fn counter(&self, family: &str) -> CounterObservation {
        self.counter_where(family, &[])
    }

    /// Observe exact label pairs, independent of label ordering and unrelated labels.
    /// Malformed labels in the family make selection uncertain and invalidate it.
    #[must_use]
    pub fn counter_where(&self, family: &str, labels: &[(&str, &str)]) -> CounterObservation {
        self.family_samples(family)
            .fold(CounterObservation::Unobserved, |total, sample| {
                let Some(spans) = sample.parsed_labels(&self.labels) else {
                    return total.merge(CounterObservation::Invalid(CounterInvalid::Labels));
                };
                if labels.iter().all(|(key, value)| {
                    self.label_in(spans, key)
                        .is_some_and(|raw| decode_label_value(raw).as_ref() == *value)
                }) {
                    total.merge(sample.counter)
                } else {
                    total
                }
            })
    }

    /// Observe each label group independently; invalid groups remain explicit.
    /// Missing label values use the empty key. Malformed label sets invalidate that key.
    #[must_use]
    pub fn counter_by_label(
        &self,
        family: &str,
        label: &str,
    ) -> BTreeMap<String, CounterObservation> {
        let mut groups: BTreeMap<String, CounterObservation> = BTreeMap::new();
        for sample in self.family_samples(family) {
            let (key, observation) = match sample.parsed_labels(&self.labels) {
                Some(spans) => (
                    decode_label_value(self.label_in(spans, label).unwrap_or("")),
                    sample.counter,
                ),
                None => (
                    Cow::Borrowed(""),
                    CounterObservation::Invalid(CounterInvalid::Labels),
                ),
            };
            if let Some(total) = groups.get_mut(key.as_ref()) {
                *total = total.merge(observation);
            } else {
                groups.insert(key.into_owned(), observation);
            }
        }
        groups
    }

    /// The first sample of `family` (for scalar, unlabeled gauges).
    #[must_use]
    pub fn get(&self, family: &str) -> Option<f64> {
        self.family_samples(family).find_map(|s| s.value)
    }

    /// Whether a family with a numeric observation begins with `prefix` (e.g.
    /// `brain_worker_`). Used by the metrics-completeness gate to assert a
    /// whole metric family emits (`worker_*` / `extractor_*` / …).
    #[must_use]
    pub fn has_prefix(&self, prefix: &str) -> bool {
        self.samples
            .iter()
            .any(|s| s.value.is_some() && s.name(&self.text).starts_with(prefix))
    }

    /// The distinct observed family names beginning with `prefix`, sorted — for a
    /// human-readable report of what a prefix covered.
    #[must_use]
    pub fn families_with_prefix(&self, prefix: &str) -> Vec<String> {
        let mut names: Vec<String> = self
            .samples
            .iter()
            .filter(|s| s.value.is_some())
            .map(|s| s.name(&self.text))
            .filter(|name| name.starts_with(prefix))
            .map(str::to_owned)
            .collect();
        names.sort();
        names.dedup();
        names
    }

    fn family_samples<'a>(&'a self, family: &'a str) -> impl Iterator<Item = &'a Sample> + 'a {
        self.samples
            .iter()
            .filter(move |sample| sample.name(&self.text) == family)
    }

    fn label_in(&self, labels: &[LabelSpan], name: &str) -> Option<&str> {
        labels
            .iter()
            .find(|label| &self.text[label.name.clone()] == name)
            .map(|label| &self.text[label.value.clone()])
    }
}

/// A counter observation whose selected samples all satisfy the integer domain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CounterObservation {
    /// No selected sample was present.
    Unobserved,
    /// At least one constituent or the checked reduction was invalid.
    Invalid(CounterInvalid),
    /// Exact nonnegative integer total, including explicitly measured zero.
    Measured(u64),
}

/// Refusal category for a counter observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CounterInvalid {
    /// A sample is not an exact representable nonnegative integer or has invalid syntax.
    Sample,
    /// The selected family contains malformed or duplicate labels.
    Labels,
    /// Valid individual counts exceed the aggregate integer range.
    Overflow,
}

impl CounterObservation {
    /// Return a measured integer; absence and invalid observations remain unknown.
    #[must_use]
    pub fn value(self) -> Option<u64> {
        match self {
            Self::Measured(value) => Some(value),
            _ => None,
        }
    }

    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Invalid(cause), _) | (_, Self::Invalid(cause)) => Self::Invalid(cause),
            (Self::Unobserved, value) | (value, Self::Unobserved) => value,
            (Self::Measured(a), Self::Measured(b)) => a
                .checked_add(b)
                .map_or(Self::Invalid(CounterInvalid::Overflow), Self::Measured),
        }
    }
}

#[cfg(test)]
mod tests;
