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
use std::collections::{BTreeMap, HashSet};
use std::net::SocketAddr;
use std::ops::Range;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::client::Environment;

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
    /// Scrape `http://addr/metrics` and parse it.
    pub async fn scrape(addr: SocketAddr) -> Result<Self, String> {
        let mut stream = TcpStream::connect(addr)
            .await
            .map_err(|e| format!("connect {addr}: {e}"))?;
        let req = format!("GET /metrics HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
        stream
            .write_all(req.as_bytes())
            .await
            .map_err(|e| format!("write: {e}"))?;
        let mut buf = Vec::with_capacity(16 * 1024);
        stream
            .read_to_end(&mut buf)
            .await
            .map_err(|e| format!("read: {e}"))?;
        Ok(Self::parse(&String::from_utf8_lossy(&buf)))
    }

    /// Parse exposition text (also the body of an HTTP response; non-metric
    /// lines such as headers and `#` comments are ignored).
    #[must_use]
    pub fn parse(text: &str) -> Self {
        let mut samples = Vec::new();
        let mut labels = Vec::new();
        let mut offset = 0;
        for raw_line in text.split_inclusive('\n') {
            let start = raw_line.trim_start();
            let line_offset = offset + raw_line.len() - start.len();
            offset += raw_line.len();
            let line = start.trim_end();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let end = line
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == ':'))
                .unwrap_or(line.len());
            let name = &line[..end];
            if name.is_empty() || name.as_bytes()[0].is_ascii_digit() {
                continue;
            }
            let tail = &line[end..];
            let name_end = line_offset + end;
            let label_tail = tail.trim_start();
            let first_label = labels.len();
            let (raw_labels, values, labels_valid) =
                if let Some(body) = label_tail.strip_prefix('{') {
                    let label_offset = name_end + tail.len() - label_tail.len();
                    let body_offset = label_offset + 1;
                    if let Some(values) = parse_label_spans(body, body_offset, &mut labels) {
                        (
                            body_offset..body_offset + body.len() - values.len(),
                            values,
                            true,
                        )
                    } else {
                        labels.truncate(first_label);
                        let (raw_end, values) = label_end(label_tail)
                            .map_or((label_tail.len(), ""), |end| {
                                (end + 1, &label_tail[end + 1..])
                            });
                        (body_offset..label_offset + raw_end, values, false)
                    }
                } else if tail.is_empty() || tail.starts_with(char::is_whitespace) {
                    (name_end..name_end, tail, true)
                } else {
                    continue;
                };
            let mut tokens = values.split_whitespace();
            let raw = tokens.next().unwrap_or("");
            let timestamp = tokens.next();
            let syntax_valid = values.starts_with(char::is_whitespace)
                && !raw.is_empty()
                && timestamp.is_none_or(|timestamp| timestamp.parse::<i64>().is_ok())
                && tokens.next().is_none();
            let (value, counter) = if syntax_valid {
                (raw.parse::<f64>().ok(), exact_counter(raw))
            } else {
                (None, CounterObservation::Invalid(CounterInvalid::Sample))
            };
            samples.push(Sample {
                name: line_offset..name_end,
                raw_labels,
                labels: labels_valid.then_some(first_label..labels.len()),
                value,
                counter,
            });
        }
        Self {
            text: text.into(),
            samples,
            labels,
        }
    }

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

fn exact_counter(raw: &str) -> CounterObservation {
    if let Ok(value) = raw.parse::<u64>() {
        return CounterObservation::Measured(value);
    }
    let invalid = CounterObservation::Invalid(CounterInvalid::Sample);
    let raw = raw.strip_prefix('+').unwrap_or(raw);
    let (mantissa, exponent) = match raw.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => match exponent.parse::<i32>() {
            Ok(exponent) => (mantissa, exponent),
            Err(_) => return invalid,
        },
        None => (raw, 0),
    };
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if (whole.is_empty() && fraction.is_empty())
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|c| c.is_ascii_digit())
    {
        return invalid;
    }
    let Ok(fraction_len) = i64::try_from(fraction.len()) else {
        return invalid;
    };
    let shift = i64::from(exponent) - fraction_len;
    let mut digits = whole.bytes().chain(fraction.bytes());
    if digits.clone().all(|c| c == b'0') {
        return CounterObservation::Measured(0);
    }
    let remove = if shift < 0 {
        usize::try_from(-shift).unwrap_or(usize::MAX)
    } else {
        0
    };
    let total_len = whole.len() + fraction.len();
    if remove > total_len {
        return invalid;
    }
    let keep = total_len - remove;
    let mut value = 0_u64;
    for (index, digit) in digits.by_ref().enumerate() {
        if index >= keep {
            if digit != b'0' {
                return invalid;
            }
        } else {
            let Some(next) = value
                .checked_mul(10)
                .and_then(|value| value.checked_add(u64::from(digit - b'0')))
            else {
                return invalid;
            };
            value = next;
        }
    }
    if shift > 20 {
        return invalid;
    }
    for _ in 0..shift.max(0) {
        let Some(next) = value.checked_mul(10) else {
            return invalid;
        };
        value = next;
    }
    CounterObservation::Measured(value)
}

fn label_end(text: &str) -> Option<usize> {
    let mut quoted = false;
    let mut escaped = false;
    for (index, c) in text.char_indices().skip(1) {
        if escaped {
            escaped = false;
            continue;
        }
        if quoted && c == '\\' {
            escaped = true;
        } else if c == '"' {
            quoted = !quoted;
        } else if c == '}' && !quoted {
            return Some(index);
        }
    }
    None
}

fn read_label_value(text: &str) -> Option<(&str, &str)> {
    let bytes = text.as_bytes();
    let mut end = 0;
    loop {
        match bytes.get(end)? {
            b'"' => return Some((&text[..end], &text[end + 1..])),
            b'\\' => {
                end += 1;
                if !matches!(bytes.get(end), Some(b'\\' | b'"' | b'n')) {
                    return None;
                }
            }
            b'\n' => return None,
            _ => {}
        }
        end += 1;
    }
}

fn decode_label_value(raw: &str) -> Cow<'_, str> {
    if !raw.contains('\\') {
        return Cow::Borrowed(raw);
    }
    let mut decoded = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some((head, tail)) = rest.split_once('\\') {
        decoded.push_str(head);
        let (escape, tail) = tail.split_at(1);
        decoded.push_str(if escape == "n" { "\n" } else { escape });
        rest = tail;
    }
    decoded.push_str(rest);
    Cow::Owned(decoded)
}

fn parse_label_spans<'a>(
    mut text: &'a str,
    body_offset: usize,
    labels: &mut Vec<LabelSpan>,
) -> Option<&'a str> {
    let body_end = body_offset + text.len();
    let mut inline = [""; 4];
    let mut inline_len = 0;
    let mut overflow: Option<HashSet<&str>> = None;
    loop {
        text = text.trim_start();
        if let Some(values) = text.strip_prefix('}') {
            return Some(values);
        }
        let end = text
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(text.len());
        let key = &text[..end];
        if key.is_empty() || key.as_bytes()[0].is_ascii_digit() {
            return None;
        }
        let rest = &text[end..];
        let value_start = rest.strip_prefix("=\"").or_else(|| {
            rest.trim_start()
                .strip_prefix('=')?
                .trim_start()
                .strip_prefix('"')
        })?;
        let (value, remaining) = read_label_value(value_start)?;
        if let Some(seen) = &mut overflow {
            if !seen.insert(key) {
                return None;
            }
        } else if inline[..inline_len].contains(&key) {
            return None;
        } else if let Some(slot) = inline.get_mut(inline_len) {
            *slot = key;
            inline_len += 1;
        } else {
            overflow = Some(inline.into_iter().chain([key]).collect());
        }
        let key_offset = body_end - text.len();
        let value_offset = body_end - value_start.len();
        labels.push(LabelSpan {
            name: key_offset..key_offset + key.len(),
            value: value_offset..value_offset + value.len(),
        });
        text = remaining.trim_start();
        if let Some(values) = text.strip_prefix('}') {
            return Some(values);
        }
        text = text.strip_prefix(',')?;
    }
}

/// Value of the label whose `name="` prefix is `needle`, matched only where a
/// label name may legally begin: at the start of the label text, or directly
/// after a comma. `None` when the sample carries no such label.
fn label_value(labels: &str, needle: &str) -> Option<String> {
    let mut from = 0usize;
    while let Some(rel) = labels[from..].find(needle) {
        let at = from + rel;
        if at == 0 || labels.as_bytes()[at - 1] == b',' {
            let rest = &labels[at + needle.len()..];
            return Some(
                rest.find('"')
                    .map_or(String::new(), |end| rest[..end].to_owned()),
            );
        }
        from = at + needle.len();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counter_samples_validate_before_reduction() {
        for values in [
            "-1\nfam 1",
            "0.5\nfam 0.5",
            "NaN",
            "+Inf",
            "-Inf",
            "18446744073709551616",
            "not-a-number",
            "18446744073709551615\nfam 1",
        ] {
            let metrics = PrometheusMetrics::parse(&format!("fam {values}\n"));
            assert!(
                matches!(metrics.counter("fam"), CounterObservation::Invalid(_)),
                "{values}"
            );
        }
        for (raw, expected) in [
            ("0", 0),
            ("1.0", 1),
            ("1e3", 1000),
            ("9007199254740993", 9007199254740993),
            ("18446744073709551615", u64::MAX),
            ("1.8446744073709551615e19", u64::MAX),
        ] {
            assert_eq!(
                PrometheusMetrics::parse(&format!("fam {raw}\n")).counter("fam"),
                CounterObservation::Measured(expected)
            );
        }
        assert_eq!(
            PrometheusMetrics::parse("fam 0\nfam 3\n").counter("fam"),
            CounterObservation::Measured(3)
        );
        assert_eq!(
            PrometheusMetrics::default().counter("fam"),
            CounterObservation::Unobserved
        );
        assert_eq!(
            PrometheusMetrics::parse("gauge -1\ngauge 0.5\n").sum("gauge"),
            Some(-0.5)
        );
    }

    #[test]
    fn counter_selection_uses_exact_labels_and_optional_timestamp() {
        let metrics = PrometheusMetrics::parse(
            r#"fam{status="ran",shard="0",tier="llm"} 3 123456
fam{tier="llm-extra",status="ran"} -1
fam{note="tier=\"llm\",status=\"ran\"",status="other"} -1
fam{tier="llm",status="failed"} 5
reason{reason="quote\" slash\\ newline\n"} 2
"#,
        );
        assert_eq!(
            metrics.counter_where("fam", &[("tier", "llm"), ("status", "ran")]),
            CounterObservation::Measured(3)
        );
        assert_eq!(metrics.sum_where("fam", "shard=\"0\""), Some(3.0));
        assert_eq!(
            metrics
                .counter_by_label("reason", "reason")
                .get("quote\" slash\\ newline\n"),
            Some(&CounterObservation::Measured(2))
        );
        let metrics = PrometheusMetrics::parse(concat!(
            "\u{2003}",
            r#"wide{a="1",b="2",c="3",d="4",zone="東京",reason="café } \"group\""} 4"#,
            "\r\n",
        ));
        assert_eq!(
            metrics.counter_where("wide", &[("zone", "東京"), ("reason", "café } \"group\"")]),
            CounterObservation::Measured(4)
        );
        assert_eq!(
            metrics.counter_by_label("wide", "reason")["café } \"group\""],
            CounterObservation::Measured(4)
        );
        assert_eq!(
            metrics.sum_where("wide", r#"reason="café } \"group\""}"#),
            Some(4.0)
        );
        for raw in [
            r#"wide{reason="matched",b="2",c="3",d="4",e="5",b="6"} 4"#,
            r#"wide{reason="matched",b="2",c="3",d="4",e="5",f="bad\q"} 4"#,
        ] {
            let metrics = PrometheusMetrics::parse(&format!("{raw}\ncontrol{{reason=\"ok\"}} 2"));
            let invalid = CounterObservation::Invalid(CounterInvalid::Labels);
            assert_eq!(
                metrics.counter_where("wide", &[("reason", "matched")]),
                invalid
            );
            assert_eq!(
                metrics.counter_by_label("wide", "reason"),
                BTreeMap::from([(String::new(), invalid)])
            );
            assert_eq!(metrics.sum("wide"), Some(4.0));
            assert_eq!(
                metrics.counter_where("control", &[("reason", "ok")]),
                CounterObservation::Measured(2)
            );
        }
        for raw in [
            r#"fam{tier="llm",tier="other"} 0"#,
            r#"fam{tier="llm} 0"#,
            r#"fam{tier="llm"}0"#,
            r#"fam{tier="llm"} nope 123"#,
        ] {
            assert!(
                matches!(
                    PrometheusMetrics::parse(raw).counter_where("fam", &[("tier", "llm")]),
                    CounterObservation::Invalid(_)
                ),
                "{raw}"
            );
        }
    }

    #[test]
    fn counter_reason_groups_preserve_invalid_members() {
        let metrics = PrometheusMetrics::parse("fam{reason=\"bad\",shard=\"0\"} -1\nfam{reason=\"bad\",shard=\"1\"} 1\nfam{reason=\"good\"} 4\nfam{reason=\"fraction\"} 0.5\nfam{reason=\"fraction\"} 0.5\n");
        let groups = metrics.counter_by_label("fam", "reason");
        assert!(matches!(groups["bad"], CounterObservation::Invalid(_)));
        assert!(matches!(groups["fraction"], CounterObservation::Invalid(_)));
        assert_eq!(groups["good"], CounterObservation::Measured(4));
    }

    const SAMPLE: &str = "\
# HELP brain_wal_size_bytes Total bytes across the shard's WAL segment files.
# TYPE brain_wal_size_bytes gauge
brain_wal_size_bytes{shard=\"0\"} 268435456
brain_wal_size_bytes{shard=\"1\"} 1024
# TYPE process_memory_resident_bytes gauge
process_memory_resident_bytes 524288000
brain_arena_slots_used{shard=\"0\"} 25
";

    #[test]
    fn sums_labeled_family_across_shards() {
        let m = PrometheusMetrics::parse(SAMPLE);
        assert_eq!(m.sum("brain_wal_size_bytes"), Some(268_435_456.0 + 1024.0));
        assert_eq!(m.sum("brain_arena_slots_used"), Some(25.0));
    }

    #[test]
    fn reads_scalar_gauge() {
        let m = PrometheusMetrics::parse(SAMPLE);
        assert_eq!(m.get("process_memory_resident_bytes"), Some(524_288_000.0));
    }

    #[test]
    fn absent_family_is_none() {
        let m = PrometheusMetrics::parse(SAMPLE);
        assert_eq!(m.sum("brain_nonexistent"), None);
        assert_eq!(m.get("brain_nonexistent"), None);
    }

    #[test]
    fn ignores_comments_and_headers() {
        let m = PrometheusMetrics::parse("HTTP/1.1 200 OK\r\n# a comment\nfoo 1\n");
        assert_eq!(m.get("foo"), Some(1.0));
    }

    #[test]
    fn has_prefix_matches_family_prefix() {
        let m = PrometheusMetrics::parse(SAMPLE);
        assert!(m.has_prefix("brain_wal_"));
        assert!(m.has_prefix("brain_arena_"));
        assert!(!m.has_prefix("brain_worker_"));
        let fams = m.families_with_prefix("brain_");
        assert!(fams.contains(&"brain_wal_size_bytes".to_string()));
        assert!(fams.contains(&"brain_arena_slots_used".to_string()));
    }

    #[test]
    fn gauge_queries_and_family_presence_share_sample_validity() {
        let family = "brain_worker_pending_work";
        let prefix = "brain_worker_";
        let selector = r#"class="ingest""#;
        let invalid_sample = CounterObservation::Invalid(CounterInvalid::Sample);
        let invalid_labels = CounterObservation::Invalid(CounterInvalid::Labels);
        for (suffix, gauge, counter) in [
            ("", None, invalid_sample),
            (r#"{class="ingest"} broken"#, None, invalid_sample),
            (r#"{class="ingest"} 2 broken"#, None, invalid_sample),
            (
                r#"{class="ingest"} 2 1700000000000 trailing"#,
                None,
                invalid_sample,
            ),
            (r#" {class="ingest"}"#, None, invalid_sample),
            (r#" {class="ingest"} broken"#, None, invalid_sample),
            (r#" {class="ingest"} 4 broken"#, None, invalid_sample),
            (
                r#" {class="ingest"} 4"#,
                Some(4.0),
                CounterObservation::Measured(4),
            ),
            (
                "\t\u{2003}{class=\"ingest\"} 5",
                Some(5.0),
                CounterObservation::Measured(5),
            ),
            (r#"{class="ingest"}0"#, None, invalid_sample),
            (
                r#"{class="ingest"} 0"#,
                Some(0.0),
                CounterObservation::Measured(0),
            ),
            (
                r#"{class="ingest"} 2 1700000000000"#,
                Some(2.0),
                CounterObservation::Measured(2),
            ),
            (r#"{class="ingest"} -2.5"#, Some(-2.5), invalid_sample),
            (
                r#"{class="ingest",class="other"} 4"#,
                Some(4.0),
                invalid_labels,
            ),
        ] {
            let metrics = PrometheusMetrics::parse(&format!("{family}{suffix}"));
            let groups = gauge
                .map(|value| BTreeMap::from([("ingest".to_owned(), value)]))
                .unwrap_or_default();
            let families = if gauge.is_some() {
                vec![family.to_owned()]
            } else {
                Vec::new()
            };
            assert_eq!(metrics.get(family), gauge, "{suffix}");
            assert_eq!(metrics.sum(family), gauge, "{suffix}");
            assert_eq!(metrics.sum_where(family, selector), gauge, "{suffix}");
            assert_eq!(metrics.sum_by_label(family, "class"), groups, "{suffix}");
            assert_eq!(metrics.has_prefix(prefix), gauge.is_some(), "{suffix}");
            assert_eq!(metrics.families_with_prefix(prefix), families, "{suffix}");
            assert_eq!(metrics.counter(family), counter, "{suffix}");
            if let CounterObservation::Measured(_) = counter {
                assert_eq!(
                    metrics.counter_where(family, &[("class", "ingest")]),
                    counter,
                    "{suffix}"
                );
                assert_eq!(
                    metrics.counter_by_label(family, "class").get("ingest"),
                    Some(&counter),
                    "{suffix}"
                );
            }
        }
    }

    #[test]
    fn metrics_addr_uses_env_port_default() {
        // No env set: default metrics port applies.
        let a = metrics_addr("127.0.0.1:9090".parse().unwrap(), &Environment::empty());
        assert_eq!(a.port(), DEFAULT_METRICS_PORT);
        assert_eq!(a.ip().to_string(), "127.0.0.1");
    }

    /// A label name must match at a boundary. `reason` and `drop_reason` share
    /// a suffix, and keying a breakdown off whichever appears first in the
    /// label text yields groups that look plausible and are wrong.
    #[test]
    fn a_label_name_does_not_match_inside_a_longer_name() {
        let m = PrometheusMetrics::parse(
            "fam{drop_reason=\"wrong\",reason=\"right\"} 3\nfam{drop_reason=\"only\"} 5\n",
        );
        let by = m.sum_by_label("fam", "reason");
        assert_eq!(by.get("right"), Some(&3.0), "{by:?}");
        assert_eq!(
            by.get("wrong"),
            None,
            "matched inside `drop_reason`: {by:?}"
        );
        // The second sample carries no `reason` at all, so it groups under the
        // empty string and a total over the map still reconciles with `sum`.
        assert_eq!(by.get(""), Some(&5.0), "{by:?}");
        assert_eq!(by.values().sum::<f64>(), m.sum("fam").unwrap());
    }
}
