//! A UTC timestamp that needs no dependency.
//!
//! A project file records when it was created and last written. That is the
//! whole requirement, and it is not worth pulling `chrono` (plus its `iana-time-zone`
//! and `num-traits` chain) into a crate whose entire job is to be readable by
//! both front ends. What is needed is small enough to own: store the value as
//! whole seconds since the Unix epoch, and format it with Howard Hinnant's
//! `civil_from_days` algorithm.
//!
//! The trade-off is explicit: **no time zones and no sub-second precision**.
//! A project file is a build artefact, not a calendar entry -- "when did this
//! run" only ever needs second resolution and UTC, and storing UTC means two
//! people in different zones comparing timestamps are not silently off by
//! hours.

use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A point in time, as whole seconds since `1970-01-01T00:00:00Z`.
///
/// Ordered, so a `Vec<Timestamp>` sorts chronologically.
///
/// # On the wire
///
/// Serialises as `"2026-09-25T03:23:16Z"` rather than as the underlying integer.
/// A project file is meant to be read, diffed and occasionally hand-edited, and
/// `"created": 1787012596` makes a reader stop and do arithmetic. Deserialising
/// additionally accepts a bare integer, so a hand-edited file that got the
/// format "wrong" still opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Timestamp(u64);

impl Timestamp {
    /// The current time, read from the system clock.
    ///
    /// A clock set before 1970 (or a platform that cannot read the clock at all)
    /// yields [`Timestamp::EPOCH`] rather than an error. Refusing to open a
    /// project because the machine's clock is wrong would be a poor trade.
    pub fn now() -> Self {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| Timestamp(d.as_secs()))
            .unwrap_or(Timestamp::EPOCH)
    }

    /// `1970-01-01T00:00:00Z`.
    pub const EPOCH: Timestamp = Timestamp(0);

    /// Build one from raw seconds since the epoch.
    #[inline]
    pub const fn from_unix_secs(secs: u64) -> Self {
        Timestamp(secs)
    }

    /// Raw seconds since the epoch.
    #[inline]
    pub const fn unix_secs(self) -> u64 {
        self.0
    }

    /// Render as `YYYY-MM-DDTHH:MM:SSZ`.
    ///
    /// Always 20 characters wide, so timestamps line up in a log panel and in
    /// a diff without padding tricks at the call site.
    pub fn to_iso8601(self) -> String {
        let secs = self.0 as i64;
        // `div_euclid`/`rem_euclid` rather than `/`/`%`: for a pre-epoch value
        // those would truncate towards zero and put the time-of-day on the
        // wrong side of midnight. The field is unsigned so it cannot happen
        // today, but the arithmetic is free either way and this way it stays
        // correct if the representation ever widens.
        let days = secs.div_euclid(86_400);
        let rem = secs.rem_euclid(86_400);
        let (year, month, day) = civil_from_days(days);
        let (h, m, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
        format!("{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{s:02}Z")
    }

    /// Parse the format [`Timestamp::to_iso8601`] produces.
    ///
    /// Deliberately forgiving about the things a hand-edit gets wrong, and
    /// strict about everything else:
    ///
    /// * `T` or a space may separate the date and the time.
    /// * The trailing `Z` may be absent, as may `+00:00`.
    /// * Fractional seconds are accepted and truncated -- the type has no
    ///   sub-second resolution, and refusing to open a file over `.000` would
    ///   be pedantic.
    /// * Offsets other than UTC are **rejected** rather than guessed at. An
    ///   unqualified local time in a project file is ambiguous, and silently
    ///   picking a zone is how two machines end up disagreeing about which run
    ///   came first.
    ///
    /// Returns `None` for anything else, including pre-epoch dates.
    pub fn from_iso8601(s: &str) -> Option<Self> {
        let s = s.trim();
        // Split the date from the time. The `Z` is checked before the split so
        // that a trailing offset is not mistaken for part of the seconds.
        let s = s.strip_suffix('Z').unwrap_or(s);
        let s = s.strip_suffix("+00:00").unwrap_or(s);

        let (date, time) = s.split_once(['T', ' '])?;

        let mut date_parts = date.split('-');
        let year: i64 = date_parts.next()?.parse().ok()?;
        let month: u32 = date_parts.next()?.parse().ok()?;
        let day: u32 = date_parts.next()?.parse().ok()?;
        if date_parts.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
            return None;
        }

        let mut time_parts = time.split(':');
        let hour: u32 = time_parts.next()?.parse().ok()?;
        let minute: u32 = time_parts.next()?.parse().ok()?;
        let second: u32 = time_parts.next()?.split('.').next()?.parse().ok()?;
        if time_parts.next().is_some() || hour > 23 || minute > 59 || second > 59 {
            return None;
        }

        let days = days_from_civil(year, month, day);
        let secs = days
            .checked_mul(86_400)?
            .checked_add(i64::from(hour) * 3600 + i64::from(minute) * 60 + i64::from(second))?;
        u64::try_from(secs).ok().map(Timestamp)
    }
}

impl Serialize for Timestamp {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_iso8601())
    }
}

impl<'de> Deserialize<'de> for Timestamp {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::{Error, Unexpected, Visitor};
        use std::fmt as stdfmt;

        struct TimestampVisitor;

        impl<'de> Visitor<'de> for TimestampVisitor {
            type Value = Timestamp;

            fn expecting(&self, f: &mut stdfmt::Formatter<'_>) -> stdfmt::Result {
                f.write_str("an ISO-8601 timestamp such as \"2026-09-25T03:23:16Z\", or seconds since the epoch")
            }

            fn visit_str<E: Error>(self, v: &str) -> Result<Timestamp, E> {
                Timestamp::from_iso8601(v).ok_or_else(|| {
                    E::invalid_value(
                        Unexpected::Str(v),
                        &"an ISO-8601 timestamp such as \"2026-09-25T03:23:16Z\"",
                    )
                })
            }

            fn visit_u64<E: Error>(self, v: u64) -> Result<Timestamp, E> {
                Ok(Timestamp::from_unix_secs(v))
            }

            fn visit_i64<E: Error>(self, v: i64) -> Result<Timestamp, E> {
                u64::try_from(v)
                    .map(Timestamp::from_unix_secs)
                    .map_err(|_| {
                        E::invalid_value(
                            Unexpected::Signed(v),
                            &"seconds since the epoch, not before it",
                        )
                    })
            }
        }

        deserializer.deserialize_any(TimestampVisitor)
    }
}

impl fmt::Display for Timestamp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_iso8601())
    }
}

/// Convert a day count since `1970-01-01` into `(year, month, day)`.
///
/// Howard Hinnant's `civil_from_days`: the era arithmetic keeps every division
/// exact, so there is no leap-year table and no loop -- the whole conversion is
/// branch-free apart from one comparison.
///
/// # Panics
///
/// Never in practice: `u64` seconds since the epoch cover the years 1970 to
/// roughly 584 billion, and the intermediate products stay far inside `i64`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    // Shift the epoch to 0000-03-01 so that the leap day is the *last* day of
    // the year and the month arithmetic below can be a single linear map.
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // day of era, [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // day of year, [0, 365]
    let mp = (5 * doy + 2) / 153; // month, shifted so March is 0
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

/// Convert `(year, month, day)` into a day count since `1970-01-01`.
///
/// Howard Hinnant's `days_from_civil`, the exact inverse of
/// [`civil_from_days`]. The two are tested against each other over a wide range
/// rather than trusted: an off-by-one in either direction would make every
/// timestamp in every project file wrong by a day, which is the kind of bug that
/// survives a long time because nothing crashes.
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    // January and February belong to the *previous* year in this calendar, so
    // that the leap day lands at the end and `mp` below is a linear map.
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400; // [0, 399]
    let mp = if m > 2 { m - 3 } else { m + 9 } as i64; // [0, 11]
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_renders_as_the_epoch() {
        assert_eq!(Timestamp::EPOCH.to_iso8601(), "1970-01-01T00:00:00Z");
    }

    #[test]
    fn leap_day_is_not_skipped() {
        // 2000-02-29 was a leap day in a century year, the case a naive
        // "every fourth year" rule gets wrong.
        let ts = Timestamp::from_unix_secs(951_782_400);
        assert_eq!(ts.to_iso8601(), "2000-02-29T00:00:00Z");
    }

    #[test]
    fn time_of_day_carries() {
        let ts = Timestamp::from_unix_secs(1_700_000_000);
        assert_eq!(ts.to_iso8601(), "2023-11-14T22:13:20Z");
    }

    #[test]
    fn end_of_year_rolls_over() {
        // 1999-12-31T23:59:59Z
        assert_eq!(
            Timestamp::from_unix_secs(946_684_799).to_iso8601(),
            "1999-12-31T23:59:59Z"
        );
        // ...and one second later is the next year.
        assert_eq!(
            Timestamp::from_unix_secs(946_684_800).to_iso8601(),
            "2000-01-01T00:00:00Z"
        );
    }

    #[test]
    fn round_trips_through_unix_secs() {
        let ts = Timestamp::now();
        assert_eq!(Timestamp::from_unix_secs(ts.unix_secs()), ts);
    }

    #[test]
    fn ordering_is_chronological() {
        let a = Timestamp::from_unix_secs(100);
        let b = Timestamp::from_unix_secs(200);
        assert!(a < b);
    }

    #[test]
    fn iso_parsing_is_the_inverse_of_formatting() {
        // Both directions over a stretch that crosses leap years, century
        // boundaries and month lengths.
        let mut secs = 0u64;
        while secs < 2_000_000_000 {
            let ts = Timestamp::from_unix_secs(secs);
            let text = ts.to_iso8601();
            let back = Timestamp::from_iso8601(&text)
                .unwrap_or_else(|| panic!("cannot parse back `{text}`"));
            assert_eq!(back, ts, "round trip failed at {secs} (`{text}`)");
            // One day plus an odd number of seconds, so the hour/minute/second
            // fields all change between iterations.
            secs += 86_400 + 7_919;
        }
    }

    #[test]
    fn iso_parsing_tolerates_a_hand_edit() {
        let expected = Timestamp::from_unix_secs(1_700_000_000);
        for text in [
            "2023-11-14T22:13:20Z",
            "2023-11-14 22:13:20Z",
            "2023-11-14T22:13:20",
            "2023-11-14T22:13:20+00:00",
            "2023-11-14T22:13:20.000Z",
            "  2023-11-14T22:13:20Z  ",
        ] {
            assert_eq!(
                Timestamp::from_iso8601(text),
                Some(expected),
                "failed on `{text}`"
            );
        }
    }

    #[test]
    fn iso_parsing_refuses_what_it_cannot_be_sure_of() {
        for text in [
            "",
            "not a date",
            "2023-11-14",
            "2023-13-01T00:00:00Z",
            "2023-11-14T24:00:00Z",
            "2023-11-14T22:13:60Z",
            // A non-UTC offset is ambiguous, so it is rejected rather than
            // silently reinterpreted.
            "2023-11-14T22:13:20+08:00",
            // Pre-epoch: the type has no way to represent it.
            "1969-12-31T23:59:59Z",
        ] {
            assert_eq!(Timestamp::from_iso8601(text), None, "accepted `{text}`");
        }
    }

    #[test]
    fn serialises_as_a_readable_string() {
        let ts = Timestamp::from_unix_secs(1_700_000_000);
        let json = serde_json::to_string(&ts).expect("serialise");
        assert_eq!(json, "\"2023-11-14T22:13:20Z\"");
        assert_eq!(serde_json::from_str::<Timestamp>(&json).unwrap(), ts);
    }

    #[test]
    fn deserialises_a_bare_integer_too() {
        assert_eq!(
            serde_json::from_str::<Timestamp>("1700000000").unwrap(),
            Timestamp::from_unix_secs(1_700_000_000)
        );
        assert!(serde_json::from_str::<Timestamp>("-1").is_err());
        assert!(serde_json::from_str::<Timestamp>("\"nope\"").is_err());
    }
}
