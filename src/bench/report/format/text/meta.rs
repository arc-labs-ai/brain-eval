//! The identity and methodology header: which benchmark ran, when, and under
//! which judge.

use std::fs::File;
use std::io::Write;

use crate::bench::report::format::format_judge_temperature;
use crate::bench::report::shape::BenchmarkReport;

pub fn meta_block(f: &mut File, report: &BenchmarkReport) -> std::io::Result<()> {
    writeln!(
        f,
        "benchmark   : {} ({})",
        report.meta.benchmark_name, report.meta.benchmark_id
    )?;
    writeln!(f, "url         : {}", report.meta.benchmark_url)?;
    // The artifacts are named by the nanosecond epoch below and the
    // directory they land in is whatever the operator typed, so the
    // only trustworthy "when" is this one.
    writeln!(
        f,
        "run started : {}",
        utc_timestamp(report.meta.run_started_unix_nanos)
    )?;
    writeln!(f, "judge       : {}", report.meta.judge_type)?;
    if report.meta.judge_heuristic_fallbacks > 0 {
        writeln!(
            f,
            "  WARNING   : {} question(s) fell back to the HEURISTIC judge \
             (failed/unparseable LLM call) — accuracy is NOT fully LLM-judged",
            report.meta.judge_heuristic_fallbacks,
        )?;
    }
    writeln!(
        f,
        "judge prompt: {} (sha256 {}, temp {})",
        report.meta.judge_prompt_version,
        &report.meta.judge_prompt_sha256[..report.meta.judge_prompt_sha256.len().min(12)],
        format_judge_temperature(report.meta.judge_temperature),
    )?;
    writeln!(f, "instances   : {}", report.meta.instance_count)?;
    writeln!(f, "server      : {}", report.meta.server_version)?;
    writeln!(f, "brain-eval   : {}", report.meta.brain_eval_version)?;
    // Latency below was measured under this much concurrent load, so
    // say so next to the methodology rather than leaving a reader to
    // assume a quiet server.
    writeln!(
        f,
        "concurrency : {}{}",
        report.meta.concurrency,
        if report.meta.concurrency > 1 {
            "  (latency measured under concurrent load)"
        } else {
            "  (sequential)"
        }
    )?;
    writeln!(f)?;
    Ok(())
}

/// A run's start time as a human-readable UTC instant, with the nanosecond
/// epoch that names its artifacts.
///
/// A zero is the "not recorded" sentinel the meta block stores when the
/// wall clock could not be read, not midnight 1970, so it says so.
fn utc_timestamp(unix_nanos: u128) -> String {
    if unix_nanos == 0 {
        return "unavailable (the run start time was not recorded)".to_owned();
    }
    let secs = i64::try_from(unix_nanos / 1_000_000_000).unwrap_or(i64::MAX);
    let (year, month, day) = civil_from_days(secs.div_euclid(86_400));
    let tod = secs.rem_euclid(86_400);
    let (hour, minute, second) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z \
         (unix nanos {unix_nanos}, the suffix in this run's artifact filenames)"
    )
}

/// Proleptic-Gregorian year / month / day from a day count since the unix
/// epoch, via Howard Hinnant's `civil_from_days` algorithm. The inverse of
/// the `days_from_civil` the LoCoMo loader uses; no date crate is in the
/// dependency set.
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let day = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let month = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (if month <= 2 { year + 1 } else { year }, month, day)
}

#[cfg(test)]
mod tests {
    use super::utc_timestamp;

    #[test]
    fn run_start_renders_as_utc_beside_its_epoch() {
        let stamp = utc_timestamp(1_783_469_918_256_338_000);
        assert!(stamp.starts_with("2026-07-08T00:18:38Z"), "{stamp}");
        assert!(stamp.contains("1783469918256338000"), "{stamp}");
    }

    #[test]
    fn run_start_handles_the_epoch_boundary() {
        assert!(utc_timestamp(1_000_000_000).starts_with("1970-01-01T00:00:01Z"));
        assert!(utc_timestamp(951_782_400_000_000_000).starts_with("2000-02-29T00:00:00Z"));
    }

    /// Zero is the "clock unreadable" sentinel the meta block stores, not a
    /// 1970 run.
    #[test]
    fn unrecorded_run_start_is_not_printed_as_1970() {
        let stamp = utc_timestamp(0);
        assert!(stamp.contains("unavailable"), "{stamp}");
        assert!(!stamp.contains("1970"), "{stamp}");
    }
}
