//! Staged multi-item run — the dataset-scale sibling of the single-pair
//! [`super::run_probe`].
//!
//! Where the single probe drives one controlled write + read with a known
//! answer, this drives a whole benchmark and, for **each** write and
//! **each** read, records a per-stage "want vs got" so a failure is
//! attributable to a specific stage rather than lost in an aggregate
//! accuracy number.
//!
//! - **Write** (internal benchmark): a real dataset has no per-turn
//!   extraction gold, so write health is measured two ways — *durability*
//!   per turn (the encode ack proves WAL + persist) and *extraction yield*
//!   per conversation (how many entities / statements / relations the
//!   async pipeline produced from the ingested turns).
//! - **Read** (publishable report): graded against the dataset's gold
//!   answer via the heuristic judge, with the failing stage attributed —
//!   a miss at R2–R4 (retrieval), an abstention at R8 (shaping), or an
//!   answer that surfaced the wrong memory.
//!
//! Deep per-stage internals (S4 HyPE counts, S8 resolver tier, R6 rerank)
//! remain in the server's `brain_debug::stage` journal; this runner is a
//! pure wire client and reports the wire-observable stages.

use crate::bench::Judge;
use crate::client::Environment;

use super::ProbeError;

mod extraction;
mod read;
mod rollup;
mod run;
#[cfg(test)]
mod tests;

pub use run::run_prepared_staged;

/// Number of top memories `synthesize_answer` folds into the answer.
const EPISODIC_CAP: usize = 10;

/// A staged probe's judge and environment, resolved before benchmark or
/// server work.
pub struct PreparedStagedProbe {
    judge: Judge,
    /// The one question whose every read stage is dumped
    /// (`BRAIN_EVAL_FOCUS_QID`).
    focus_qid: Option<String>,
    /// Where the report text is written (`BRAIN_EVAL_OUTPUT_DIR`, default
    /// `./reports`).
    output_dir: String,
    env: Environment,
}

impl PreparedStagedProbe {
    /// Resolve the judge, the focus question and the report directory from
    /// `env`, refusing an invalid judge configuration.
    pub fn from_environment(env: &Environment) -> Result<Self, ProbeError> {
        let judge = Judge::from_environment(env).map_err(ProbeError::JudgeConfiguration)?;
        Ok(Self {
            judge,
            focus_qid: env.var("BRAIN_EVAL_FOCUS_QID"),
            output_dir: env
                .var("BRAIN_EVAL_OUTPUT_DIR")
                .unwrap_or_else(|| "./reports".to_string()),
            env: env.clone(),
        })
    }
}
