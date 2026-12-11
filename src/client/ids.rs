/// Generate a UUID v7 in its wire byte representation.
#[must_use]
pub fn new_id() -> [u8; 16] {
    *uuid::Uuid::now_v7().as_bytes()
}
