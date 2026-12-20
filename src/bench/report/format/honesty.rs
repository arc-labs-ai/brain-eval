//! The judgement about a run that every reporter has to state, as facts
//! rather than as rendered prose.
//!
//! Four things decide what a figure in a report may be used for: the scoring
//! regime that produced it, the run-level gates that decide whether it may be
//! set beside a published number, whether the write path was proven settled
//! before the first read, and what has to sit above a competitor table so the
//! table is not read as apples-to-apples. None of them is a property of a
//! medium, and each reporter renders them in its own.
//!
//! WHAT STAYS WITH THE RENDERER. Markup, indentation, and the label a medium
//! puts on a refusal — the text report writes `WARNING:` inline where the HTML
//! page writes a toned tag, and a line identifier the text report quotes in
//! backticks is a `<code>` element on the page. So this module states the
//! claim and names the line; it never spells one in the other's markup.
//!
//! WHAT IS NOT HERE.
//! [`Comparability::verdict`](crate::bench::report::shape::Comparability::verdict)
//! is already a complete sentence naming every condition a run failed, and
//! both reporters print it verbatim; it needs no structure around it. The
//! blockers below point at it rather than restating it.

mod comparison;
mod publication;
mod regime;

pub use comparison::{quotation_refusal, Blocker, BlockerDetail, CompetitorComparison};
pub use publication::{drain_caveat, publication_bar_refusal};
pub use regime::{scored_points, ScoringRegime};

#[cfg(test)]
mod tests;

/// The one check that the two reporters have not drifted apart.
///
/// Every test beside each renderer pins that renderer's own bytes, and all of
/// them passed while the honesty logic had two homes. What none of them can
/// see is the two homes DISAGREEING: the same run quotable on the page and
/// refused in the file, or a figure the text report calls a floor and the page
/// calls unattested. This drives both reporters over one report and asserts
/// each states the judgement this module reached.
#[cfg(test)]
mod shared_judgement_tests;
