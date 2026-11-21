//! Wire ceilings the server imposes, mirrored so a caller does not label a
//! request with a value the server silently replaced.

/// Server-side ceiling on RECALL `max_results`, mirroring brain-db's
/// `MAX_RECALL_RESULTS`.
///
/// The server CLAMPS an over-cap `max_results` to this value rather than
/// refusing the request — the refusal (`TopKOutOfRange`) was deleted. A
/// clamp is invisible to the client, so a caller that asks for more than the
/// ceiling is served a narrower query than it believes, and any `k` it
/// records — a run report's configured cap, a `recall@K` label — is then a
/// number the server never honoured.
pub const MAX_RECALL_RESULTS: u32 = 1000;

/// Clamp a requested RECALL cap to [`MAX_RECALL_RESULTS`], warning when it
/// has to. `0` means "server default" and passes through untouched.
///
/// Warn rather than fail: the request is still valid, just at a smaller cap
/// than asked for. Silence would be the bug — the server clamps without
/// saying so, which is precisely what makes an unclamped request a wrong
/// *reported* number rather than an error.
pub(crate) fn clamp_top_k(requested: u32) -> u32 {
    if requested > MAX_RECALL_RESULTS {
        tracing::warn!(
            requested,
            ceiling = MAX_RECALL_RESULTS,
            "requested RECALL max_results exceeds the server's ceiling; clamping \
             (the server would clamp silently)"
        );
        return MAX_RECALL_RESULTS;
    }
    requested
}

#[cfg(test)]
mod tests {
    use super::{clamp_top_k, MAX_RECALL_RESULTS};

    #[test]
    fn an_over_cap_top_k_is_clamped_to_the_ceiling() {
        // The server clamps instead of refusing (`TopKOutOfRange` was
        // deleted), so an unclamped value would reach the run report as a
        // `k` that was never served.
        assert_eq!(clamp_top_k(MAX_RECALL_RESULTS + 1), MAX_RECALL_RESULTS);
        assert_eq!(clamp_top_k(50_000), MAX_RECALL_RESULTS);
    }

    #[test]
    fn a_within_cap_top_k_is_passed_through_unchanged() {
        assert_eq!(clamp_top_k(0), 0);
        assert_eq!(clamp_top_k(50), 50);
        assert_eq!(clamp_top_k(MAX_RECALL_RESULTS), MAX_RECALL_RESULTS);
    }
}
