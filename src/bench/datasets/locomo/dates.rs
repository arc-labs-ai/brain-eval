//! LoCoMo timestamp parsing and the civil-date arithmetic behind it.

/// Parse a LoCoMo timestamp string into unix **nanoseconds** at midnight
/// UTC of the date it names.
///
/// LoCoMo dates look like `"1:56 pm on 8 May, 2023"` — a clock time, the
/// literal `" on "`, then a `"D Month, YYYY"` (or `"D Month YYYY"`) date.
/// Some rows drop the clock time and carry only the date. We anchor to the
/// **date** (midnight UTC); the clock time, when present, is ignored — the
/// date is what the server's temporal extractor needs to resolve relative
/// references in the utterance.
///
/// Returns `None` for anything that doesn't parse. Never panics.
///
/// # Examples
///
/// ```
/// # use brain_eval::bench::datasets::locomo::parse_locomo_datetime;
/// let nanos = parse_locomo_datetime("1:56 pm on 8 May, 2023").unwrap();
/// assert_eq!(nanos, 1_683_504_000_000_000_000);
/// ```
#[must_use]
pub fn parse_locomo_datetime(s: &str) -> Option<u64> {
    // Take the date part: everything after the last " on " if present,
    // otherwise the whole (trimmed) string.
    let date_part = match s.rfind(" on ") {
        Some(idx) => &s[idx + 4..],
        None => s,
    }
    .trim();

    // Expect "<day> <month>[,] <year>": split on whitespace, drop a trailing
    // comma on the month token.
    let mut it = date_part.split_whitespace();
    let day: u32 = it.next()?.parse().ok()?;
    let month_tok = it.next()?.trim_end_matches(',');
    let month = month_from_name(month_tok)?;
    let year: i64 = it.next()?.parse().ok()?;
    // Reject trailing garbage ("8 May 2023 extra").
    if it.next().is_some() {
        return None;
    }

    if !(1..=days_in_month(year, month)?).contains(&day) {
        return None;
    }

    let days = days_from_civil(year, month, day);
    let secs = days.checked_mul(86_400)?;
    let nanos = secs.checked_mul(1_000_000_000)?;
    let nanos = i64::try_from(nanos).ok()?;
    u64::try_from(nanos).ok()
}

/// Number of days in a Gregorian month for the given year.
fn days_in_month(year: i64, month: u32) -> Option<u32> {
    match month {
        2 => Some(if year % 400 == 0 || (year % 4 == 0 && year % 100 != 0) {
            29
        } else {
            28
        }),
        4 | 6 | 9 | 11 => Some(30),
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        _ => None,
    }
}

/// Month number (1..=12) from a full or 3-letter English month name,
/// case-insensitive. `None` for anything else.
fn month_from_name(name: &str) -> Option<u32> {
    let n = name.to_ascii_lowercase();
    let m = match n.as_str() {
        "january" | "jan" => 1,
        "february" | "feb" => 2,
        "march" | "mar" => 3,
        "april" | "apr" => 4,
        "may" => 5,
        "june" | "jun" => 6,
        "july" | "jul" => 7,
        "august" | "aug" => 8,
        "september" | "sep" | "sept" => 9,
        "october" | "oct" => 10,
        "november" | "nov" => 11,
        "december" | "dec" => 12,
        _ => return None,
    };
    Some(m)
}

/// Days since the unix epoch (1970-01-01) for a proleptic-Gregorian date,
/// via Howard Hinnant's `days_from_civil` algorithm. Requires a valid date;
/// returns a negative count for dates before the epoch.
fn days_from_civil(year: i64, month: u32, day: u32) -> i128 {
    let year = i128::from(year);
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let m = i128::from(month);
    let d = i128::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_datetime_with_clock_time() {
        // 2023-05-08 00:00:00 UTC = 1_683_504_000 s.
        let nanos = parse_locomo_datetime("1:56 pm on 8 May, 2023").expect("parse");
        assert_eq!(nanos, 1_683_504_000_000_000_000);
    }

    #[test]
    fn parses_bare_date_without_time() {
        // No clock time / no " on " prefix — the date alone must parse to the
        // same midnight-UTC instant as the timestamped form.
        let nanos = parse_locomo_datetime("8 May, 2023").expect("parse");
        assert_eq!(nanos, 1_683_504_000_000_000_000);
    }

    #[test]
    fn parses_date_without_comma() {
        let nanos = parse_locomo_datetime("8 May 2023").expect("parse");
        assert_eq!(nanos, 1_683_504_000_000_000_000);
    }

    #[test]
    fn impossible_gregorian_dates_are_undated() {
        for date in [
            "30 February 2024",
            "31 February 2024",
            "29 February 2023",
            "31 April 2024",
            "0 May 2024",
        ] {
            assert_eq!(parse_locomo_datetime(date), None, "{date}");
        }
    }

    #[test]
    fn gregorian_leap_centuries_and_valid_epochs() {
        assert_eq!(days_in_month(1900, 2), Some(28));
        assert_eq!(days_in_month(2000, 2), Some(29));
        assert_eq!(days_in_month(2024, 2), Some(29));
        assert_eq!(days_in_month(2100, 2), Some(28));
        assert_eq!(days_in_month(2024, 0), None);
        assert_eq!(days_in_month(2024, 13), None);
        assert_eq!(parse_locomo_datetime("29 February 1900"), None);
        assert_eq!(
            parse_locomo_datetime("29 February 2000"),
            Some(951_782_400_000_000_000)
        );
        assert_eq!(
            parse_locomo_datetime("29 February 2024"),
            Some(1_709_164_800_000_000_000)
        );
    }

    #[test]
    fn extreme_years_are_undated_without_panicking() {
        for year in [
            i64::MIN,
            i64::MIN + 1,
            i64::MIN + 400,
            i64::MAX - 400,
            i64::MAX - 1,
            i64::MAX,
        ] {
            for month in ["January", "March", "December"] {
                let date = format!("1 {month} {year}");
                assert_eq!(parse_locomo_datetime(&date), None, "{date}");
            }
        }
        for date in [
            "1 January -9223372036854775809",
            "1 March 9223372036854775808",
        ] {
            assert_eq!(parse_locomo_datetime(date), None, "{date}");
        }
    }

    #[test]
    fn timestamp_domain_keeps_epoch_and_signed_midnight_boundary() {
        assert_eq!(parse_locomo_datetime("1 January 1970"), Some(0));
        assert_eq!(parse_locomo_datetime("31 December 1969"), None);
        assert_eq!(
            parse_locomo_datetime("11 April 2262"),
            Some(9_223_286_400_000_000_000)
        );
        assert_eq!(parse_locomo_datetime("12 April 2262"), None);
        assert_eq!(parse_locomo_datetime("1 January 2500"), None);
    }

    #[test]
    fn malformed_datetime_returns_none() {
        assert_eq!(parse_locomo_datetime("not a date"), None);
        assert_eq!(parse_locomo_datetime(""), None);
        assert_eq!(parse_locomo_datetime("8 Smarch, 2023"), None);
        assert_eq!(parse_locomo_datetime("32 May, 2023"), None);
        assert_eq!(parse_locomo_datetime("8 May, 2023 extra"), None);
    }
}
