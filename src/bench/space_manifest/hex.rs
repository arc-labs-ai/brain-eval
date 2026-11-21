//! Space ids on disk: the manifest stores each one as 32 lowercase hex
//! chars, and a malformed entry must be recognisable as malformed.

use brain_db_sdk::wire::types::WireUuid;

/// 16 bytes → 32-char lowercase hex.
pub(super) fn hex16(b: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for x in b {
        s.push_str(&format!("{x:02x}"));
    }
    s
}

/// 32-char hex → 16 bytes, or `None` on bad length / non-hex.
pub(super) fn unhex16(s: &str) -> Option<WireUuid> {
    if s.len() != 32 {
        return None;
    }
    let mut out = [0u8; 16];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u8::from_str_radix(s.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_round_trips() {
        let id: WireUuid = [
            0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54,
            0x32, 0x10,
        ];
        let h = hex16(&id);
        assert_eq!(h.len(), 32);
        assert_eq!(unhex16(&h), Some(id));
    }

    #[test]
    fn unhex_rejects_malformed() {
        assert_eq!(unhex16("abc"), None); // wrong length
        assert_eq!(unhex16(&"zz".repeat(16)), None); // non-hex
    }
}
