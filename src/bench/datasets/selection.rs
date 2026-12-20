//! Selection over normalized rows in source order.
//!
//! Filters (conversation, types, ids) come first, then answerability against
//! the turns the run ingests, then the window (offset, limit) over what is
//! left. Answerability precedes the window so a limit counts questions that
//! can be scored.
//!
//! A turn cap ingests the first N encode-eligible turns of each conversation
//! in ingest order. A question is answerable under the cap when its evidence
//! reaches no further than those N turns. A question that cites no evidence,
//! or cites a turn or session its conversation lacks, has no prefix that
//! provably holds its answer, so it is answerable only when the whole
//! conversation is ingested. With no cap every question is answerable.

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroUsize;
use std::path::Path;

use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::EvalInstance;
use crate::bench::report::shape::DatasetBundle;
use crate::bench::space_manifest::CorpusSelector;
use crate::domain::{Answerability, TurnCap};

use super::evidence::{Evidence, EvidenceKind, Reach};

/// Which filter-matched questions a run scores, given the turns it ingests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Admission {
    cap: TurnCap,
    answerable: Answerability,
}

impl Admission {
    /// Every matching question, with every turn ingested.
    pub const EVERY: Self = Self {
        cap: TurnCap::All,
        answerable: Answerability::Any,
    };

    /// Ingest up to `cap`; score per `answerable`.
    #[must_use]
    pub const fn new(cap: TurnCap, answerable: Answerability) -> Self {
        Self { cap, answerable }
    }

    /// Whether a question with this evidence is scored.
    #[must_use]
    pub fn admits(self, evidence: &Evidence) -> bool {
        match self.answerable {
            Answerability::Any => true,
            Answerability::FromIngested => answerable_under(evidence, self.cap),
        }
    }

    /// Refuses answerability on a benchmark that records no evidence.
    ///
    /// # Errors
    /// [`EvalError::NotAResult`] naming the benchmark.
    pub fn check(self, benchmark: &dyn Benchmark) -> Result<(), EvalError> {
        if self.answerable == Answerability::FromIngested
            && benchmark.evidence() == EvidenceKind::Unknown
        {
            return Err(EvalError::NotAResult(format!(
                "{} records no evidence, so the questions the ingested turns answer cannot be chosen",
                benchmark.id()
            )));
        }
        Ok(())
    }
}

/// Whether ingesting up to `cap` ingests everything the evidence names.
#[must_use]
pub fn answerable_under(evidence: &Evidence, cap: TurnCap) -> bool {
    match cap {
        TurnCap::All => true,
        TurnCap::First(turns) => {
            matches!(evidence.reach(), Some(Reach::Through(reach)) if reach <= turns.get())
        }
    }
}

/// The smallest turn cap under which this evidence is answerable, when one
/// short of the whole conversation exists.
#[must_use]
pub fn smallest_cap(evidence: &Evidence) -> Option<NonZeroUsize> {
    match evidence.reach()? {
        Reach::Through(reach) => NonZeroUsize::new(reach.max(1)),
        Reach::Uncited | Reach::Dangling => None,
    }
}

/// What a selection holds, counted over the whole dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SelectionSurvey {
    /// Questions in the dataset.
    pub full_count: usize,
    /// Questions that pass the filters and answerability, before the window.
    pub matched_count: usize,
    /// Questions that pass the filters but are not answerable from the
    /// ingested turns.
    pub unanswerable_count: usize,
    /// The smallest turn cap that makes one filter-matched question
    /// answerable; `None` when no question can be placed in its conversation.
    pub smallest_cap: Option<NonZeroUsize>,
}

/// The questions a run scores, grouped by the conversation they share.
pub struct SelectedInstances {
    /// The selected questions in source order.
    pub instances: Vec<EvalInstance>,
    /// Indexes into `instances`, keyed by conversation (or question, when it
    /// shares none).
    pub groups: BTreeMap<String, Vec<usize>>,
    /// The counts behind the selection.
    pub survey: SelectionSurvey,
}

/// Count what a selection would hold without requiring it to hold anything:
/// the plan's view of a selection.
///
/// # Errors
/// A refused admission, or a dataset that cannot be read.
pub fn survey(
    benchmark: &dyn Benchmark,
    path: &Path,
    selection: CorpusSelector<'_>,
    admission: Admission,
) -> Result<SelectionSurvey, EvalError> {
    admission.check(benchmark)?;
    Ok(scan(benchmark, path, selection, admission)?.survey)
}

struct Scan {
    instances: Vec<EvalInstance>,
    bundles: Vec<DatasetBundle>,
    survey: SelectionSurvey,
    missing_id: Option<String>,
}

fn scan(
    benchmark: &dyn Benchmark,
    path: &Path,
    selection: CorpusSelector<'_>,
    admission: Admission,
) -> Result<Scan, EvalError> {
    let mut ids = selection.question_ids.map(|ids| {
        ids.iter()
            .map(|id| (id.as_str(), false))
            .collect::<HashMap<_, _>>()
    });
    let mut survey = SelectionSurvey::default();
    let mut instances = Vec::new();
    let bundles = benchmark.visit_instances(path, &mut |instance| {
        survey.full_count += 1;
        if !selection
            .only_conversation
            .is_none_or(|conversation| instance.conversation_id.as_deref() == Some(conversation))
            || !selection
                .question_types
                .is_none_or(|types| types.iter().any(|tag| tag == instance.question_type.tag()))
        {
            return;
        }
        let requested = ids
            .as_mut()
            .map(|ids| ids.get_mut(instance.question_id.as_str()));
        if matches!(requested, Some(None)) {
            return;
        }
        survey.smallest_cap = match (survey.smallest_cap, smallest_cap(&instance.evidence)) {
            (Some(known), Some(found)) => Some(known.min(found)),
            (known, found) => known.or(found),
        };
        if !admission.admits(&instance.evidence) {
            survey.unanswerable_count += 1;
            return;
        }
        if let Some(Some(found)) = requested {
            *found = true;
        }
        survey.matched_count += 1;
        if survey.matched_count > selection.offset
            && selection
                .max_questions
                .is_none_or(|limit| instances.len() < limit)
        {
            instances.push(instance);
        }
    })?;
    let missing_id = selection.question_ids.into_iter().flatten().find(|id| {
        ids.as_ref()
            .is_some_and(|ids| ids.get(id.as_str()) == Some(&false))
    });
    Ok(Scan {
        instances,
        bundles,
        survey,
        missing_id: missing_id.cloned(),
    })
}

impl SelectedInstances {
    /// Select the questions a run scores.
    ///
    /// # Errors
    /// Refuses a requested id the filters exclude, an empty selection, a
    /// standalone question sharing a conversation's key, and answerability
    /// on a benchmark without evidence.
    pub fn load(
        benchmark: &dyn Benchmark,
        path: &Path,
        selection: CorpusSelector<'_>,
        admission: Admission,
    ) -> Result<(Self, Vec<DatasetBundle>), EvalError> {
        admission.check(benchmark)?;
        let Scan {
            instances,
            bundles,
            survey,
            missing_id,
        } = scan(benchmark, path, selection, admission)?;
        if let Some(missing) = missing_id {
            return Err(EvalError::NotAResult(format!(
                "question ID {missing:?} was not found within the dataset and active filters"
            )));
        }
        if instances.is_empty() {
            return Err(empty_selection(&survey));
        }
        let groups = group_by_conversation(&instances)?;
        Ok((
            Self {
                instances,
                groups,
                survey,
            },
            bundles,
        ))
    }

    /// Selected conversations that can run at once, at most `requested`.
    #[must_use]
    pub fn concurrency(&self, requested: usize) -> usize {
        requested.max(1).min(self.groups.len())
    }
}

fn empty_selection(survey: &SelectionSurvey) -> EvalError {
    let mut reason = format!(
        "no questions selected from {} dataset questions after filters, offset and limit ({} matched before pagination)",
        survey.full_count, survey.matched_count
    );
    if survey.unanswerable_count > 0 {
        reason.push_str(&format!(
            "; {} are not answerable from the ingested turns",
            survey.unanswerable_count
        ));
        if let Some(cap) = survey.smallest_cap {
            reason.push_str(&format!(
                "; the smallest turn cap that answers one is turns:{cap}"
            ));
        }
    }
    EvalError::NotAResult(reason)
}

fn group_by_conversation(
    instances: &[EvalInstance],
) -> Result<BTreeMap<String, Vec<usize>>, EvalError> {
    let mut groups = BTreeMap::<String, Vec<usize>>::new();
    for (index, instance) in instances.iter().enumerate() {
        let key = instance
            .conversation_id
            .as_ref()
            .unwrap_or(&instance.question_id);
        if let Some(group) = groups.get_mut(key) {
            let first = &instances[group[0]];
            if first.conversation_id.is_some() != instance.conversation_id.is_some() {
                return Err(EvalError::NotAResult(format!(
                    "selected conversation and standalone question share the key {key:?}"
                )));
            }
            group.push(index);
        } else {
            groups.insert(key.clone(), vec![index]);
        }
    }
    Ok(groups)
}

#[cfg(test)]
mod tests;
