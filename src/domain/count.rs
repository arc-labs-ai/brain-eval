//! Positive counts as a selector spells them.

use std::num::NonZeroUsize;

/// A positive count in its canonical decimal spelling: ASCII digits, no sign
/// and no leading zero, so the text is exactly what the count displays as.
pub fn canonical_count(text: &str) -> Option<NonZeroUsize> {
    let count: NonZeroUsize = text.parse().ok()?;
    (count.to_string() == text).then_some(count)
}
