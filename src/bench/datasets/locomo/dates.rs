//! Decode LoCoMo source timestamps at their supplied precision.

use brain_db_sdk::wire::types::{
    CivilDateTime, CreatedAt, TimePoint, TimePrecision, Zone as SourceZone,
};

use crate::bench::core::AskedAt;

/// How LoCoMo writes a `session_<N>_date_time`: `1:56 pm on 8 May, 2023`.
const SESSION_DATE_TIME: &str = "%I:%M %p on %d %B, %Y";

/// The instant a LoCoMo `session_<N>_date_time` names, its civil time read as
/// UTC. `None` for text in any other shape or naming no valid time.
#[must_use]
pub fn session_instant(s: &str) -> Option<AskedAt> {
    AskedAt::parse_civil(SESSION_DATE_TIME, s)
}

/// Read a date or a minute clock followed by ` on ` and a date.
/// A known offset preserves both the instant and the supplied local offset.
/// A date or a clock without a known offset remains civil.
#[must_use]
pub fn parse_locomo_datetime(s: &str) -> Option<CreatedAt> {
    let s = s.trim();
    let (clock, date) = match s.split_once(" on ") {
        Some((clock, date)) => (Some(clock), date),
        None => (None, s),
    };
    let (year, month, day, date_zone) = parse_date(date)?;
    if !(1..=days_in_month(year, month)?).contains(&day) {
        return None;
    }

    let (hour, minute, precision, zone) = if let Some(clock) = clock {
        let mut fields = clock.split_whitespace();
        let (hour, minute) = fields.next()?.split_once(':')?;
        let hour: u8 = hour.parse().ok()?;
        let minute: u8 = minute.parse().ok()?;
        let meridiem = fields.next()?;
        let clock_zone = fields.next();
        if !(1..=12).contains(&hour)
            || minute >= 60
            || fields.next().is_some()
            || (date_zone.is_some() && clock_zone.is_some())
        {
            return None;
        }
        let hour = match meridiem {
            value if value.eq_ignore_ascii_case("am") => hour % 12,
            value if value.eq_ignore_ascii_case("pm") => hour % 12 + 12,
            _ => return None,
        };
        (
            hour,
            minute,
            TimePrecision::Minute,
            clock_zone.or(date_zone),
        )
    } else {
        (0, 0, TimePrecision::Day, date_zone)
    };

    let civil = TimePoint::Civil(CivilDateTime {
        year,
        month,
        day,
        hour,
        minute,
        second: 0,
        nanosecond: 0,
    });
    let (value, zone) = match zone {
        None => (civil, None),
        Some(zone) => match parse_zone(zone, precision)? {
            Zone::Floating => (civil, Some(SourceZone::Floating)),
            Zone::Named(name) => (civil, Some(SourceZone::Iana(name.into()))),
            Zone::Offset(seconds) => {
                let value = if precision == TimePrecision::Minute {
                    let local_seconds = days_from_civil(year, month, day) * 86_400
                        + i64::from(hour) * 3_600
                        + i64::from(minute) * 60;
                    TimePoint::Instant(
                        i128::from(local_seconds - i64::from(seconds)) * 1_000_000_000,
                    )
                } else {
                    civil
                };
                (value, Some(SourceZone::Offset(seconds.try_into().ok()?)))
            }
        },
    };
    Some(CreatedAt {
        value,
        precision,
        zone,
    })
}

fn parse_date(date: &str) -> Option<(i32, u8, u8, Option<&str>)> {
    let mut fields = date.split_whitespace();
    let first = fields.next()?;
    if let Some((year_month, day)) = first.rsplit_once('-') {
        let (year, month) = year_month.rsplit_once('-')?;
        let zone = fields.next();
        return fields.next().is_none().then_some((
            year.parse().ok()?,
            month.parse().ok()?,
            day.parse().ok()?,
            zone,
        ));
    }

    if let Some(month) = fields.next() {
        let day = first.parse().ok()?;
        let month = month_from_name(month.trim_end_matches(','))?;
        let year = fields.next()?.parse().ok()?;
        let zone = fields.next();
        return fields.next().is_none().then_some((year, month, day, zone));
    }

    None
}

enum Zone<'a> {
    Floating,
    Named(&'a str),
    Offset(i32),
}

fn parse_zone(zone: &str, precision: TimePrecision) -> Option<Zone<'_>> {
    if zone == "Z" || zone == "UTC" {
        return Some(Zone::Offset(0));
    }
    if zone == "-00:00" {
        return Some(Zone::Floating);
    }
    if zone.contains('/') {
        return (zone.len() < 256
            && zone.split('/').all(|part| {
                part.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
                    && part
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || b"._+-".contains(&byte))
            }))
        .then_some(Zone::Named(zone));
    }
    let sign = match zone.as_bytes().first()? {
        b'+' => 1,
        b'-' => -1,
        _ if precision == TimePrecision::Minute
            && zone.bytes().all(|byte| byte.is_ascii_alphabetic()) =>
        {
            return Some(Zone::Floating);
        }
        _ => return None,
    };
    let (hours, minutes) = zone.get(1..)?.split_once(':')?;
    if hours.len() != 2
        || minutes.len() != 2
        || !hours
            .bytes()
            .chain(minutes.bytes())
            .all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let hours: i32 = hours.parse().ok()?;
    let minutes: i32 = minutes.parse().ok()?;
    (hours < 24 && minutes < 60).then_some(Zone::Offset(sign * (hours * 3_600 + minutes * 60)))
}

/// Number of days in a Gregorian month for the given year.
fn days_in_month(year: i32, month: u8) -> Option<u8> {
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
fn month_from_name(name: &str) -> Option<u8> {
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
fn days_from_civil(year: i32, month: u8, day: u8) -> i64 {
    let year = i64::from(year);
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let m = i64::from(month);
    let d = i64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    fn civil(
        year: i32,
        month: u8,
        day: u8,
        hour: u8,
        minute: u8,
        precision: TimePrecision,
    ) -> CreatedAt {
        CreatedAt {
            value: TimePoint::Civil(CivilDateTime {
                year,
                month,
                day,
                hour,
                minute,
                second: 0,
                nanosecond: 0,
            }),
            precision,
            zone: None,
        }
    }

    #[test]
    fn locomo_source_context_clock_precision_and_offset() {
        assert_eq!(
            parse_locomo_datetime("12:06 am on 11 November, 2022"),
            Some(civil(2022, 11, 11, 0, 6, TimePrecision::Minute))
        );
        assert_eq!(
            parse_locomo_datetime("12:06 pm on 11 November, 2022"),
            Some(civil(2022, 11, 11, 12, 6, TimePrecision::Minute))
        );
        assert_eq!(
            parse_locomo_datetime("1:56 pm on 8 May, 2023"),
            Some(civil(2023, 5, 8, 13, 56, TimePrecision::Minute))
        );
        assert_eq!(
            parse_locomo_datetime("12:06 am +05:30 on 11 November, 2022"),
            Some(CreatedAt {
                value: TimePoint::Instant(1_668_105_360_000_000_000),
                precision: TimePrecision::Minute,
                zone: Some(SourceZone::Offset(19_800_i32.try_into().unwrap())),
            })
        );
        assert_eq!(
            parse_locomo_datetime("12:06 am on 11 November, 2022 -00:00"),
            Some(CreatedAt {
                zone: Some(SourceZone::Floating),
                ..civil(2022, 11, 11, 0, 6, TimePrecision::Minute)
            })
        );
        assert_eq!(
            parse_locomo_datetime("12:06 am EST on 11 November, 2022"),
            Some(CreatedAt {
                zone: Some(SourceZone::Floating),
                ..civil(2022, 11, 11, 0, 6, TimePrecision::Minute)
            })
        );
        assert_eq!(
            parse_locomo_datetime("12:06 am America/New_York on 11 November, 2022"),
            Some(CreatedAt {
                zone: Some(SourceZone::Iana("America/New_York".into())),
                ..civil(2022, 11, 11, 0, 6, TimePrecision::Minute)
            })
        );
        assert_eq!(
            parse_locomo_datetime("2023-05-08 +05:30"),
            Some(CreatedAt {
                zone: Some(SourceZone::Offset(19_800_i32.try_into().unwrap())),
                ..civil(2023, 5, 8, 0, 0, TimePrecision::Day)
            })
        );
    }

    #[test]
    fn parses_bare_dates_at_day_precision() {
        for date in ["8 May, 2023", "8 May 2023", "2023-05-08"] {
            assert_eq!(
                parse_locomo_datetime(date),
                Some(civil(2023, 5, 8, 0, 0, TimePrecision::Day))
            );
        }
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
    fn gregorian_leap_centuries() {
        assert_eq!(parse_locomo_datetime("29 February 1900"), None);
        assert_eq!(parse_locomo_datetime("29 February 2100"), None);
        for year in [2000, 2024] {
            assert_eq!(
                parse_locomo_datetime(&format!("29 February {year}")),
                Some(civil(year, 2, 29, 0, 0, TimePrecision::Day))
            );
        }
    }

    #[test]
    fn extreme_years_are_undated_without_panicking() {
        for year in [i64::MIN, i64::MIN + 1, i64::MAX - 1, i64::MAX] {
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
    fn civil_dates_span_the_unix_epoch_without_instant_bounds() {
        for (date, year, month, day) in [
            ("31 December 1969", 1969, 12, 31),
            ("1 January 1970", 1970, 1, 1),
            ("11 April 2262", 2262, 4, 11),
            ("12 April 2262", 2262, 4, 12),
            ("1 January 2500", 2500, 1, 1),
        ] {
            assert_eq!(
                parse_locomo_datetime(date),
                Some(civil(year, month, day, 0, 0, TimePrecision::Day))
            );
        }
    }

    #[test]
    fn locomo_source_context_malformed_time_is_undated() {
        for date in [
            "not a date",
            "",
            "8 Smarch, 2023",
            "32 May, 2023",
            "8 May, 2023 extra",
            "00:06 am on 11 November, 2022",
            "13:06 pm on 11 November, 2022",
            "12:60 am on 11 November, 2022",
            "12:06 am +24:00 on 11 November, 2022",
            "12:06 am +05:60 on 11 November, 2022",
            "12:06 am +05:3 on 11 November, 2022",
            "12:06 am +05:+3 on 11 November, 2022",
            "12:06 am +05:30 on 11 November, 2022 Z",
        ] {
            assert_eq!(parse_locomo_datetime(date), None, "{date}");
        }
    }

    #[test]
    fn a_session_date_time_in_locomo_format_names_its_civil_instant_as_utc() {
        for (text, unix_nanos) in [
            ("1:56 pm on 8 May, 2023", 1_683_554_160_000_000_000),
            ("12:06 am on 11 November, 2022", 1_668_125_160_000_000_000),
            ("10:55 am on 24 June, 2022", 1_656_068_100_000_000_000),
        ] {
            assert_eq!(
                session_instant(text).map(AskedAt::unix_nanos),
                Some(unix_nanos),
                "{text}"
            );
        }
    }

    #[test]
    fn a_session_date_time_in_another_shape_names_no_instant() {
        for text in [
            "",
            "day two",
            "2024-02-02",
            "13:56 pm on 8 May, 2023",
            "1:56 pm on 31 June, 2023",
            "1:56 pm on 8 Smarch, 2023",
        ] {
            assert_eq!(session_instant(text), None, "{text}");
        }
    }
}
