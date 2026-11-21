//! Per-run values a black-box scenario stamps on what it writes.
//!
//! Typed-graph, schema and memory state is additive and persists across
//! runs, so every name a scenario writes carries a suffix derived from a
//! fresh space id, and every statement carries the wall clock at write time
//! as its validity start. Two runs against the same server therefore never
//! collide on a name and never read each other's rows.

/// Lowercase hex of a 16-byte id, 32 chars. Used whole as a namespace or
/// space label, and as the unique, collision-free suffix on a marker name.
pub(super) fn hex16(id: [u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for b in id {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// First 12 hex chars of a 16-byte id — a compact, collision-free marker,
/// unique per run.
pub(super) fn short_hex(id: [u8; 16]) -> String {
    let mut s = String::with_capacity(12);
    for b in id.iter().take(6) {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Wall-clock now in unix nanoseconds, saturating at `u64::MAX`; 0 if the
/// clock is before the unix epoch. The stamp a scenario puts on a
/// statement's `valid_from`.
pub(super) fn unix_nanos_now() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The body every collapsed `hex16` but `namespace_wide`'s carried, kept
    /// here so the merged helper is checked against what it replaced rather
    /// than against a restatement of itself.
    fn hex16_via_push_str(id: [u8; 16]) -> String {
        let mut s = String::with_capacity(32);
        for b in id {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    /// The body `namespace_wide`'s `hex16` carried — a different
    /// implementation of the same mapping.
    fn hex16_via_write(b: [u8; 16]) -> String {
        let mut s = String::with_capacity(32);
        for x in b {
            use std::fmt::Write as _;
            let _ = write!(s, "{x:02x}");
        }
        s
    }

    /// The body both collapsed `short_hex` copies carried.
    fn short_hex_via_push_str(id: [u8; 16]) -> String {
        let mut s = String::with_capacity(12);
        for b in id.iter().take(6) {
            s.push_str(&format!("{b:02x}"));
        }
        s
    }

    /// Ids that between them put every byte value in every position.
    fn probe_ids() -> Vec<[u8; 16]> {
        let mut ids = vec![[0x00; 16], [0xff; 16], [0xab; 16]];
        for v in u8::MIN..=u8::MAX {
            for pos in 0..16 {
                let mut id = [0x5a; 16];
                id[pos] = v;
                ids.push(id);
            }
        }
        ids
    }

    #[test]
    fn hex16_agrees_with_every_body_it_replaced() {
        for id in probe_ids() {
            let merged = hex16(id);
            assert_eq!(merged, hex16_via_push_str(id), "push_str body, id {id:?}");
            assert_eq!(merged, hex16_via_write(id), "write! body, id {id:?}");
        }
    }

    #[test]
    fn hex16_is_32_lowercase_hex_chars() {
        assert_eq!(hex16([0xab; 16]).len(), 32);
        assert_eq!(hex16([0x00; 16]), "0".repeat(32));
        assert_eq!(hex16([0xff; 16]), "f".repeat(32));
        // Byte order is preserved, and a byte below 0x10 keeps its leading 0.
        let id = [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54,
            0x32, 0x10,
        ];
        assert_eq!(hex16(id), "0123456789abcdeffedcba9876543210");
        assert!(hex16(id)
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    }

    #[test]
    fn short_hex_agrees_with_the_body_it_replaced() {
        for id in probe_ids() {
            assert_eq!(short_hex(id), short_hex_via_push_str(id), "id {id:?}");
        }
    }

    #[test]
    fn short_hex_is_the_first_12_chars_of_hex16() {
        for id in probe_ids() {
            let s = short_hex(id);
            assert_eq!(s.len(), 12, "id {id:?}");
            assert_eq!(s, &hex16(id)[..12], "id {id:?}");
        }
    }

    #[test]
    fn unix_nanos_now_is_nanoseconds_since_the_epoch() {
        // 2020-01-01T00:00:00Z and 2200-01-01T00:00:00Z in unix nanos. A
        // stamp in seconds, millis or micros falls below the lower bound.
        const Y2020_NANOS: u64 = 1_577_836_800_000_000_000;
        const Y2200_NANOS: u64 = 7_258_118_400_000_000_000;
        let now = unix_nanos_now();
        assert!(
            now > Y2020_NANOS,
            "{now} is not nanoseconds since the unix epoch"
        );
        assert!(now < Y2200_NANOS, "{now} is implausibly far in the future");
    }

    #[test]
    fn unix_nanos_now_does_not_go_backwards() {
        let first = unix_nanos_now();
        let second = unix_nanos_now();
        assert!(second >= first, "{second} < {first}");
    }
}
