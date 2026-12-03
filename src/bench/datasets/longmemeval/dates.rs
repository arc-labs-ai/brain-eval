//! LongMemEval timestamp parsing.

use crate::bench::datasets::locomo::parse_locomo_datetime;

/// Parse a LongMemEval session timestamp into unix **nanoseconds**.
///
/// The release writes them as `"2023/05/20 (Sat) 02:21"`: a `YYYY/MM/DD`
/// date, a parenthesised weekday that is redundant with it, then a 24-hour
/// `HH:MM`. All 23,867 timestamps in `longmemeval_s.json` match that shape.
/// The weekday is optional here and the clock time is kept — unlike LoCoMo,
/// where the dataset's own dates are day-grained.
///
/// Returns `None` for anything that doesn't parse. Never panics.
///
/// # Examples
///
/// ```
/// # use brain_eval::bench::datasets::longmemeval::parse_longmemeval_date;
/// // 2023-05-20 00:00 UTC is 1_684_540_800 s; the clock adds 2h21m.
/// let nanos = parse_longmemeval_date("2023/05/20 (Sat) 02:21").unwrap();
/// assert_eq!(nanos, 1_684_549_260_000_000_000);
/// ```
#[must_use]
pub fn parse_longmemeval_date(s: &str) -> Option<u64> {
    let mut fields = s.split_whitespace();
    let date = fields.next()?;
    let mut clock = fields.next()?;
    if clock.starts_with('(') {
        clock = fields.next()?;
    }
    // Reject trailing garbage ("2023/05/20 (Sat) 02:21 extra").
    if fields.next().is_some() {
        return None;
    }

    let mut ymd = date.split('/');
    let year: i64 = ymd.next()?.parse().ok()?;
    let month: u32 = ymd.next()?.parse().ok()?;
    let day: u32 = ymd.next()?.parse().ok()?;
    if ymd.next().is_some() {
        return None;
    }

    let (hours, minutes) = clock.split_once(':')?;
    let hours: u64 = hours.parse().ok()?;
    let minutes: u64 = minutes.parse().ok()?;
    if hours > 23 || minutes > 59 {
        return None;
    }

    // LongMemEval rolls an in-range day beyond the named month's end.
    // Anchor the month at its valid first day, then add the day and clock offsets.
    if !(1..=31).contains(&day) {
        return None;
    }
    let month_start = parse_locomo_datetime(&format!("1 {} {year}", month_name(month)?))?;
    let day_offset = i64::from(day - 1).checked_mul(86_400_000_000_000)?;
    let midnight = i64::try_from(month_start).ok()?.checked_add(day_offset)?;
    let midnight = u64::try_from(midnight).ok()?;
    midnight.checked_add((hours * 3_600 + minutes * 60) * 1_000_000_000)
}

/// English month name for 1..=12; `None` otherwise.
fn month_name(month: u32) -> Option<&'static str> {
    const NAMES: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    NAMES
        .get(usize::try_from(month.checked_sub(1)?).ok()?)
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_release_timestamp_shape() {
        // 2023-05-20 00:00 UTC = 1_684_540_800 s; + 2h21m = 8_460 s.
        assert_eq!(
            parse_longmemeval_date("2023/05/20 (Sat) 02:21"),
            Some(1_684_549_260_000_000_000)
        );
        // The weekday is redundant with the date, so it is optional.
        assert_eq!(
            parse_longmemeval_date("2023/05/20 02:21"),
            Some(1_684_549_260_000_000_000)
        );
        // Midnight is the bare date's instant.
        assert_eq!(
            parse_longmemeval_date("2023/05/20 (Sat) 00:00"),
            Some(1_684_540_800_000_000_000)
        );
    }

    #[test]
    fn malformed_timestamp_returns_none() {
        for bad in [
            "",
            "not a date",
            "2023/05/20",                   // no clock time
            "2023/05/20 (Sat)",             // weekday but no clock time
            "2023/05/20 (Sat) 02:21 extra", // trailing garbage
            "2023/05/20 (Sat) 24:00",       // hour out of range
            "2023/05/20 (Sat) 02:60",       // minute out of range
            "2023/13/20 (Sat) 02:21",       // month out of range
            "2023/05/32 (Sat) 02:21",       // day out of range
            "2023/05/20/01 (Sat) 02:21",    // too many date fields
            "2023-05-20 (Sat) 02:21",       // wrong date separator
            "2023/05/20 (Sat) 0221",        // no clock separator
        ] {
            assert_eq!(parse_longmemeval_date(bad), None, "{bad:?} must not parse");
        }
    }

    #[test]
    fn rollover_keeps_clock_and_epoch_boundaries() {
        assert_eq!(
            parse_longmemeval_date("2023/02/30 (Thu) 12:34"),
            parse_longmemeval_date("2023/03/02 (Thu) 12:34"),
        );
        assert_eq!(parse_longmemeval_date("1970/01/01 00:00"), Some(0));
        assert_eq!(parse_longmemeval_date("1969/12/31 23:59"), None);
        assert_eq!(parse_longmemeval_date("2263/01/01 00:00"), None);
        assert_eq!(parse_longmemeval_date("2262/04/12 00:00"), None);
        assert_eq!(parse_longmemeval_date("2024/02/00 00:00"), None);
        assert_eq!(parse_longmemeval_date("2024/02/32 00:00"), None);
    }

    /// The day check is a RANGE check, not a calendar check, so an in-range
    /// date that never existed is converted instead of rejected. Pinned
    /// because the docs now say so and no dataset exercises it: every
    /// timestamp the release ships is a real date, so only a hand-written
    /// input reaches this path.
    #[test]
    fn an_in_range_but_impossible_date_rolls_forward() {
        assert_eq!(
            parse_longmemeval_date("2023/02/30 (Thu) 00:00"),
            parse_longmemeval_date("2023/03/02 (Thu) 00:00"),
            "February 30th is accepted and lands two days past the month's end",
        );
    }
}
