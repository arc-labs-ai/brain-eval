//! Retrieval quality: the headline context recall, the deprecated substring
//! diagnostic, and what the NDCG denominator is.

use std::fs::File;
use std::io::Write;

use super::values::format_ndcg;
use crate::bench::report::shape::BenchmarkReport;

pub(super) fn retrieval_block(f: &mut File, report: &BenchmarkReport) -> std::io::Result<()> {
    let m = &report.metrics;
    writeln!(f, "Retrieval quality")?;
    writeln!(f, "  Signal metric: {}", report.meta.signal_metric.label())?;
    // Headline: answer-supporting context recall (semantic, LLM-judged).
    match &m.context_recall {
        Some(c) => writeln!(
            f,
            "  Context recall (headline) : {:.4}  ({}/{} answer-supporting)",
            c.supported_rate, c.n_supported, c.n_judged
        )?,
        None => writeln!(
            f,
            "  Context recall (headline) : n/a  (no LLM judge; run with --features live-llm)"
        )?,
    }
    // Deprecated diagnostic: substring recall@k. Rewards lexical
    // overlap (Kamalloo 2023 / NoLiMa); kept only to contrast.
    if let Some(r) = &m.retrieval {
        writeln!(
            f,
            "  Substring recall@k (DEPRECATED diagnostic — Kamalloo 2023 / NoLiMa):"
        )?;
        writeln!(f, "    Recall@1  : {:.4}", r.recall_at_1)?;
        writeln!(
            f,
            "    Recall@5  : {:.4}    Recall@10 : {:.4}",
            r.recall_at_5, r.recall_at_10
        )?;
        writeln!(
            f,
            "    NDCG@5    : {} ({}/{} queries)    NDCG@10   : {} ({}/{} queries)",
            format_ndcg(r.ndcg_at_5),
            r.ndcg_at_5_count,
            r.query_count,
            format_ndcg(r.ndcg_at_10),
            r.ndcg_at_10_count,
            r.query_count
        )?;
        // NDCG is conditional on a query having a relevant item at all,
        // so its denominator is not the recall@k denominator. Printing
        // the figures side by side without that fact is how a 0.88
        // ends up next to a recall@1 of 0.065.
        writeln!(
            f,
            "      {}",
            ndcg_population_note(r.ndcg_at_5, r.ndcg_at_5_count, r.query_count)
        )?;
        // Not deprecated: MRR reads rank, not lexical overlap, so it
        // still separates runs once recall@10 saturates.
        writeln!(f, "    MRR       : {:.4}", r.mrr)?;
    }
    writeln!(f)?;
    Ok(())
}

/// What the NDCG denominator is, since it is not the recall@k denominator.
///
/// ONE COUNT COVERS BOTH CUTS. `mean_ndcg_at_k` excludes a query only when
/// `ndcg_at_k` returns `None`, and its two exits are `relevant.is_empty()` —
/// k-independent, since `relevant` is collected over the whole retrieved list
/// — and `idcg == 0.0`, which cannot happen for `k >= 1` because the ideal
/// gain's first term is `1/log2(2) = 1`. So `ndcg_at_5_count` and
/// `ndcg_at_10_count` are always equal, and printing them as two figures sent
/// the reader looking for a difference that cannot exist.
///
/// `ndcg` is passed so the note explains what is actually printed beside it:
/// `compute_retrieval_stats` withholds both figures when recall@10 is zero
/// while leaving the counts non-zero, and the closing clause about NDCG
/// reading high is nonsense above two `n/a`s.
fn ndcg_population_note(ndcg: Option<f64>, ndcg_count: usize, queries: usize) -> String {
    if queries == 0 {
        return "NDCG has no population: no query was scored.".to_owned();
    }
    if ndcg_count == 0 {
        return format!(
            "NDCG is conditional on a query having a relevant item; none of the {queries} queries did, \
             so there is no NDCG figure to read."
        );
    }
    if ndcg.is_none() {
        return format!(
            "NDCG is withheld: {ndcg_count} of {queries} queries had a relevant item somewhere in the \
             list, but none of them retrieved it within rank 10, so there is no ranking quality to \
             report."
        );
    }
    let excluded = queries.saturating_sub(ndcg_count);
    format!(
        "NDCG is conditional: only the {ndcg_count} of {queries} queries with a relevant item are scored, \
         the same population at both cuts. The other {excluded} are excluded, not scored zero, which is \
         why NDCG can read high beside a low recall@1."
    )
}

#[cfg(test)]
mod tests {
    use super::ndcg_population_note;

    /// This is why NDCG 0.88 can sit beside recall@1 0.065: the two are
    /// not measured over the same queries.
    ///
    /// The population is stated once, because it is one population: the only
    /// exclusion `mean_ndcg_at_k` applies is "this query has no relevant
    /// item", which does not depend on k. The note used to print a separate
    /// `@10` count that was arithmetically incapable of differing.
    #[test]
    fn ndcg_note_names_the_contributing_population_once() {
        let note = ndcg_population_note(Some(0.8757), 13, 199);
        assert!(note.contains("only the 13 of 199 queries"), "{note}");
        assert!(note.contains("the same population at both cuts"), "{note}");
        assert!(note.contains("The other 186 are excluded, not"), "{note}");
        assert!(
            !note.contains("toward NDCG@10"),
            "a second count invites a comparison that cannot differ: {note}"
        );
    }

    #[test]
    fn ndcg_note_says_when_no_query_qualified() {
        let note = ndcg_population_note(None, 0, 199);
        assert!(note.contains("none of the 199 queries"), "{note}");
        assert!(note.contains("no NDCG figure to read"), "{note}");
    }

    /// `compute_retrieval_stats` nulls both NDCG figures when recall@10 is
    /// zero but leaves the counts alone, so the note has to explain an `n/a`
    /// rather than explain why a figure that is not printed reads high.
    #[test]
    fn ndcg_note_explains_a_withheld_figure_instead_of_a_high_one() {
        let note = ndcg_population_note(None, 13, 199);
        assert!(note.contains("NDCG is withheld"), "{note}");
        assert!(note.contains("within rank 10"), "{note}");
        assert!(
            !note.contains("can read high beside a low recall@1"),
            "there is no figure to read: {note}"
        );
    }

    #[test]
    fn ndcg_note_handles_an_empty_population() {
        assert!(ndcg_population_note(None, 0, 0).contains("no query was scored"));
    }
}
