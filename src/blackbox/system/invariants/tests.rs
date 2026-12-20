use super::idempotency::IDEMPOTENCY;
use super::slot_version::SLOT_VERSION;
use super::tombstone::TOMBSTONE;
use super::*;

#[test]
fn version_bump_changes_only_the_version_field() {
    // Base id with shard/slot set, version 0, reserved 0.
    let shard: u128 = 0x0007 << 112;
    let slot: u128 = 0x0000_0000_002A << 64;
    let base = shard | slot;
    let bumped = base.wrapping_add(VERSION_UNIT);
    // Version field (bits 32..64) went 0 → 1.
    assert_eq!((bumped >> 32) & 0xFFFF_FFFF, 1);
    // Shard, slot, and reserved are untouched.
    assert_eq!(bumped >> 112, 0x0007);
    assert_eq!((bumped >> 64) & 0xFFFF_FFFF_FFFF, 0x2A);
    assert_eq!(bumped & 0xFFFF_FFFF, 0);
    assert_ne!(base, bumped);
}

#[test]
fn scenario_names_are_distinct() {
    let names = [IDEMPOTENCY, TOMBSTONE, SLOT_VERSION];
    let mut sorted: Vec<&str> = names.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), names.len());
}
