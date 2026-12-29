//! The instant a question is asked, which a RECALL carries as its reference.

use brain_db_sdk::wire::types::RecallTimeWindowWire;
use jiff::civil::DateTime;
use jiff::fmt::strtime;
use jiff::tz::TimeZone;
use serde::{Deserialize, Serialize};

/// When a question is asked, in signed Unix nanoseconds.
///
/// A dataset defines it from its own clock, never from a question's answer or
/// evidence. A civil time with no zone is read as UTC, as Brain reads a civil
/// said-at time with no zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AskedAt(i64);

impl AskedAt {
    /// The instant `unix_nanos` nanoseconds after the Unix epoch.
    #[must_use]
    pub const fn from_unix_nanos(unix_nanos: i64) -> Self {
        Self(unix_nanos)
    }

    /// The civil `time` read as UTC; `None` outside signed 64-bit nanoseconds.
    #[must_use]
    pub fn from_civil(time: DateTime) -> Option<Self> {
        let timestamp = TimeZone::UTC.to_timestamp(time).ok()?;
        i64::try_from(timestamp.as_nanosecond()).ok().map(Self)
    }

    /// The civil time `text` spells in the strtime `format`, read as UTC.
    /// `None` when `text` does not match `format` or names no valid time.
    #[must_use]
    pub fn parse_civil(format: &str, text: &str) -> Option<Self> {
        let time = strtime::parse(format, text.trim())
            .ok()?
            .to_datetime()
            .ok()?;
        Self::from_civil(time)
    }

    /// Signed Unix nanoseconds.
    #[must_use]
    pub const fn unix_nanos(self) -> i64 {
        self.0
    }

    /// The RECALL window that reads the cue's dates as asked at this instant.
    #[must_use]
    pub const fn time_window(self) -> RecallTimeWindowWire {
        RecallTimeWindowWire::reference(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_civil_time_is_read_as_utc() {
        let asked =
            AskedAt::from_civil(jiff::civil::date(2023, 5, 8).at(13, 56, 0, 0)).expect("in range");
        assert_eq!(asked.unix_nanos(), 1_683_554_160_000_000_000);
    }

    #[test]
    fn the_window_is_a_reference_instant_alone() {
        let window = AskedAt::from_unix_nanos(7).time_window();
        assert_eq!(window.reference_unix_nanos, Some(7));
        assert_eq!(window.from_unix_nanos, None);
        assert_eq!(window.until_unix_nanos, None);
    }

    #[test]
    fn text_that_does_not_match_the_format_names_no_instant() {
        assert_eq!(AskedAt::parse_civil("%Y-%m-%d %H:%M", "yesterday"), None);
        assert_eq!(
            AskedAt::parse_civil("%Y-%m-%d %H:%M", "2023-02-30 10:00"),
            None
        );
    }
}
