//! Journal replay: the state machine each recorded event advances.

use std::collections::BTreeMap;
use std::io;

use super::measures::{SpaceProgress, SpaceState};
use super::{Event, JournalRecord, Phase, RunState, SpaceKey, Unit, UnitState};
use super::{MAX_CATEGORIES, MAX_SPACES, MAX_UNITS};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

impl RunState {
    fn space(&mut self, key: &SpaceKey) -> io::Result<&mut SpaceState> {
        self.spaces
            .get_mut(key)
            .ok_or_else(|| invalid("event refers to an unselected space"))
    }

    fn transition(&mut self, space: &SpaceKey, unit: Unit, state: UnitState) -> io::Result<()> {
        match self.unit(space, unit) {
            Some(UnitState::Done | UnitState::Failed(_)) => {
                return Err(invalid("unit already terminal"))
            }
            Some(UnitState::Running) if state == UnitState::Running => {
                return Err(invalid("unit already running"))
            }
            Some(UnitState::Acknowledged(_) | UnitState::TimedOut)
                if matches!(state, UnitState::Acknowledged(_) | UnitState::Running) =>
            {
                return Err(invalid("write already acknowledged"));
            }
            None if self.units == MAX_UNITS => return Err(invalid("run unit limit exceeded")),
            None => {
                self.units += 1;
            }
            _ => {}
        }
        self.space(space)?.units.insert(unit, state);
        Ok(())
    }

    fn finish_acknowledged(
        &mut self,
        space: &SpaceKey,
        unit: Unit,
        terminal: UnitState,
    ) -> io::Result<()> {
        let active = match self.unit(space, unit) {
            Some(UnitState::Acknowledged(_)) => true,
            Some(UnitState::TimedOut) => false,
            _ => return Err(invalid("write terminal without acknowledgement")),
        };
        self.transition(space, unit, terminal)?;
        let counts = &mut self.space(space)?.counts;
        if counts.write_window.is_some() {
            counts.writes_in_window -= usize::from(active);
        }
        Ok(())
    }

    /// Apply the next complete journal record.
    pub fn apply(&mut self, record: &JournalRecord) -> io::Result<()> {
        let resuming = matches!(record.event(), Event::RunResumed);
        let deleting = matches!(record.event(), Event::SpaceDeleted { .. });
        if (self.phase.is_terminal() && !deleting && (!resuming || self.phase == Phase::Completed))
            || record.sequence() != self.sequence + 1
            || record.at_ms() < self.last_ms
        {
            return Err(invalid("invalid journal order"));
        }
        let at = record.at_ms();
        match record.event() {
            Event::RunResumed => {
                self.prepare_resume();
            }
            Event::PhaseChanged { phase } => self.phase = *phase,
            Event::SpaceSelected {
                space,
                questions,
                writes,
            } => {
                if self.spaces.len() == MAX_SPACES || self.spaces.contains_key(space) {
                    return Err(invalid("too many spaces or duplicate space selection"));
                }
                let counts = SpaceProgress {
                    space: space.clone(),
                    planned_writes: *writes,
                    planned_questions: *questions,
                    writes: 0,
                    settled: 0,
                    write_failures: 0,
                    space_settled: false,
                    write_window: None,
                    writes_in_window: 0,
                    writes_timed_out: 0,
                    reads: 0,
                    judged: 0,
                    finished: 0,
                };
                self.spaces.insert(
                    space.clone(),
                    SpaceState {
                        counts,
                        units: BTreeMap::new(),
                        failed_questions: BTreeMap::new(),
                    },
                );
            }
            Event::UnitStarted { space, unit } => {
                if matches!(unit, Unit::Read(_))
                    && self.unit(space, Unit::Settle) != Some(UnitState::Done)
                {
                    return Err(invalid("read started before space settlement"));
                }
                if let Unit::Judge(question) = unit {
                    if self.unit(space, Unit::Answer(*question)) != Some(UnitState::Done) {
                        return Err(invalid("judge started before its answer"));
                    }
                }
                self.transition(space, *unit, UnitState::Running)?
            }
            Event::UnitDone { space, unit } => {
                self.transition(space, *unit, UnitState::Done)?;
            }
            Event::UnitFailed { space, unit, cause } => {
                self.transition(space, *unit, UnitState::Failed(*cause))?;
                if matches!(unit, Unit::Write { .. }) {
                    self.space(space)?.counts.write_failures += 1;
                }
                *self.failures.entry(*cause).or_default() += 1;
            }
            Event::WriteWindowOpened { space, capacity } => {
                let counts = &mut self.space(space)?.counts;
                if *capacity == 0 || counts.write_window.is_some() || counts.writes != 0 {
                    return Err(invalid("invalid write window"));
                }
                counts.write_window = Some(*capacity);
            }
            Event::WriteAcked {
                space,
                session,
                turn,
                lsn,
            } => {
                let state = if *lsn == 0 {
                    UnitState::Done
                } else {
                    UnitState::Acknowledged(*lsn)
                };
                self.transition(
                    space,
                    Unit::Write {
                        session: *session,
                        turn: *turn,
                    },
                    state,
                )?;
                let counts = &mut self.space(space)?.counts;
                counts.writes += 1;
                if *lsn == 0 {
                    counts.settled += 1;
                } else if counts.write_window.is_some() {
                    counts.writes_in_window += 1;
                }
                self.activity.at(at).writes += 1;
            }
            Event::WriteTimedOut {
                space,
                session,
                turn,
                ..
            } => {
                let unit = Unit::Write {
                    session: *session,
                    turn: *turn,
                };
                if !matches!(self.unit(space, unit), Some(UnitState::Acknowledged(_))) {
                    return Err(invalid("timeout without active write acknowledgement"));
                }
                self.transition(space, unit, UnitState::TimedOut)?;
                let counts = &mut self.space(space)?.counts;
                counts.writes_in_window -= 1;
                counts.writes_timed_out += 1;
            }
            Event::MemorySettled {
                space,
                session,
                turn,
                lag_ms,
            } => {
                let unit = Unit::Write {
                    session: *session,
                    turn: *turn,
                };
                self.finish_acknowledged(space, unit, UnitState::Done)?;
                self.space(space)?.counts.settled += 1;
                self.settle_sum_ms = self.settle_sum_ms.saturating_add(*lag_ms);
                self.settle_count += 1;
            }
            Event::ExtractionFailed {
                space,
                session,
                turn,
                cause,
            } => {
                let unit = Unit::Write {
                    session: *session,
                    turn: *turn,
                };
                self.finish_acknowledged(space, unit, UnitState::Failed(*cause))?;
                self.space(space)?.counts.write_failures += 1;
                *self.failures.entry(*cause).or_default() += 1;
            }
            Event::SpaceSettled { space } => {
                let state = self.space(space)?;
                if state.counts.write_window.is_some()
                    && state.units.values().any(|unit| {
                        matches!(unit, UnitState::Acknowledged(_) | UnitState::TimedOut)
                    })
                {
                    return Err(invalid("space settlement before all write terminals"));
                }
                self.transition(space, Unit::Settle, UnitState::Done)?;
                self.space(space)?.counts.space_settled = true;
            }
            Event::DiagnosticSpaceDrained { space } => {
                self.transition(space, Unit::Settle, UnitState::Done)?;
            }
            Event::RecallDone {
                space, question, ..
            } => {
                if self.unit(space, Unit::Settle) != Some(UnitState::Done) {
                    return Err(invalid("read completed before space settlement"));
                }
                self.transition(space, Unit::Read(*question), UnitState::Done)?;
                self.space(space)?.counts.reads += 1;
                self.activity.at(at).reads += 1;
            }
            Event::QuestionJudged {
                space,
                question,
                category,
                verdict,
            }
            | Event::QuestionFailed {
                space,
                question,
                category,
                verdict,
                ..
            } => {
                if verdict.is_graded()
                    && self.categories.len() == MAX_CATEGORIES
                    && !self.categories.contains_key(category)
                {
                    return Err(invalid("too many question categories"));
                }
                let failure = match record.event() {
                    Event::QuestionFailed { cause, .. } => Some(*cause),
                    _ => None,
                };
                // The report counts scored failures as zero credit.
                let state = failure.map_or(UnitState::Done, UnitState::Failed);
                self.transition(space, Unit::FinishQuestion(*question), state)?;
                if verdict.is_graded() || failure.is_some() {
                    self.transition(space, Unit::Judge(*question), state)?;
                }
                let current = self.space(space)?;
                if failure.is_some() {
                    current
                        .failed_questions
                        .insert(*question, (category.clone(), *verdict));
                }
                current.counts.finished += 1;
                self.activity.at(at).finished += 1;
                if verdict.is_graded() {
                    if failure.is_none() {
                        self.space(space)?.counts.judged += 1;
                        self.activity.at(at).judged += 1;
                    }
                    self.grades.push(*verdict);
                    self.categories
                        .entry(category.clone())
                        .or_default()
                        .push(*verdict);
                }
            }
            Event::ProviderThrottled | Event::ProviderRetried => self.provider_retries += 1,
            Event::BrainMetrics {
                extraction_queue,
                llm_in_flight,
            } => {
                self.brain_metrics = Some((*extraction_queue, *llm_in_flight));
            }
            Event::SpaceCreated { created, .. } => {
                if self.spaces_left.len() == MAX_SPACES {
                    return Err(invalid("too many created spaces"));
                }
                if !self
                    .spaces_left
                    .iter()
                    .any(|known| known.selector() == created.selector())
                {
                    self.spaces_left.push(created.clone());
                }
            }
            Event::SpaceDeleted { selector } => {
                self.spaces_left
                    .retain(|known| known.selector() != selector.as_str());
            }
            Event::RunFailed { unit, cause } => {
                if let Some((space, unit)) = unit {
                    self.transition(space, *unit, UnitState::Failed(*cause))?;
                }
                *self.failures.entry(*cause).or_default() += 1;
                self.phase = Phase::Failed;
            }
        }
        self.started_ms.get_or_insert(at);
        self.sequence = record.sequence();
        self.last_ms = at;
        Ok(())
    }
}
