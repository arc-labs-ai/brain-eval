use serde::Serialize;
use thiserror::Error;

use crate::bench::report::run_report::QuestionRecord;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Pending,
    CheckingAccess,
    Ingesting,
    AwaitingRead,
    Reading,
    Completed,
    Failed,
}

#[derive(Default, Serialize)]
pub struct Counts {
    selected: usize,
    pending: usize,
    active: usize,
    completed: usize,
    failed: usize,
    done: usize,
    graded: usize,
    ungraded: usize,
    ingest_failed: usize,
    retrieval_failed: usize,
    accuracy: Option<f64>,
}

impl Counts {
    fn bucket(&mut self, state: State) -> &mut usize {
        match state {
            State::Pending | State::AwaitingRead => &mut self.pending,
            State::CheckingAccess | State::Ingesting | State::Reading => &mut self.active,
            State::Completed => &mut self.completed,
            State::Failed => &mut self.failed,
        }
    }

    fn move_between(&mut self, from: State, to: State) {
        *self.bucket(from) -= 1;
        *self.bucket(to) += 1;
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum TransitionError {
    #[error("unknown selected index {0}")]
    Unknown(usize),
    #[error("invalid state transition for selected index {0}")]
    Invalid(usize),
    #[error("question identity mismatch for selected index {0}")]
    Identity(usize),
}

pub struct Model {
    ids: Vec<String>,
    states: Vec<State>,
    counts: Counts,
    score_sum: f64,
    #[cfg(test)]
    slot_lookups: usize,
}

impl Model {
    pub fn new(ids: Vec<String>) -> Self {
        let selected = ids.len();
        Self {
            ids,
            states: vec![State::Pending; selected],
            counts: Counts {
                selected,
                pending: selected,
                ..Counts::default()
            },
            score_sum: 0.0,
            #[cfg(test)]
            slot_lookups: 0,
        }
    }

    pub fn question_ids(&self) -> &[String] {
        &self.ids
    }

    pub fn counts(&self) -> &Counts {
        &self.counts
    }

    #[cfg(test)]
    pub fn slot_lookups(&self) -> usize {
        self.slot_lookups
    }

    fn state(&mut self, index: usize) -> Result<&mut State, TransitionError> {
        #[cfg(test)]
        {
            self.slot_lookups += 1;
        }
        self.states
            .get_mut(index)
            .ok_or(TransitionError::Unknown(index))
    }

    pub fn advance(&mut self, index: usize, to: State) -> Result<State, TransitionError> {
        use State::*;

        let state = self.state(index)?;
        let from = *state;
        if !matches!(
            (from, to),
            (Pending, CheckingAccess | Ingesting)
                | (CheckingAccess | Ingesting, AwaitingRead)
                | (AwaitingRead, Reading)
        ) {
            return Err(TransitionError::Invalid(index));
        }
        *state = to;
        self.counts.move_between(from, to);
        Ok(to)
    }

    pub fn finish(
        &mut self,
        index: usize,
        record: &QuestionRecord,
    ) -> Result<State, TransitionError> {
        use State::*;

        #[cfg(test)]
        {
            self.slot_lookups += 1;
        }
        let result = &record.result;
        let id = self.ids.get(index).ok_or(TransitionError::Unknown(index))?;
        if id != &result.question_id {
            return Err(TransitionError::Identity(index));
        }
        let state = self.state(index)?;
        let from = *state;
        let admissible = match from {
            CheckingAccess | Ingesting => result.ingestion_failed || result.retrieval_failed,
            Reading => true,
            _ => false,
        };
        if !admissible {
            return Err(TransitionError::Invalid(index));
        }
        let to = if result.ingestion_failed || result.retrieval_failed {
            Failed
        } else {
            Completed
        };
        *state = to;
        self.counts.move_between(from, to);
        self.counts.done += 1;
        self.counts.ingest_failed += usize::from(result.ingestion_failed);
        self.counts.retrieval_failed += usize::from(result.retrieval_failed);
        if result.verdict.is_graded() {
            self.counts.graded += 1;
            self.score_sum += result.score;
            #[allow(clippy::cast_precision_loss)]
            let accuracy = self.score_sum / self.counts.graded as f64;
            self.counts.accuracy = Some(accuracy);
        } else {
            self.counts.ungraded += 1;
        }
        Ok(to)
    }
}
