//! Scraping `/metrics` over a bare socket and parsing exposition text.

use std::net::SocketAddr;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use super::labels::{label_end, parse_label_spans};
use super::{CounterInvalid, CounterObservation, PrometheusMetrics, Sample};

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
