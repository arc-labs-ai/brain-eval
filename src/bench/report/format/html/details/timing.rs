//! Per-record write and read timings, and the reason a timing is unavailable.

use std::fmt;

use crate::bench::core::outcome::{AnswerKind, QuestionResult};
use crate::bench::report::run_report::RunMode;

pub const SKIPPED_WRITES: &str = "Unavailable (read-only run skipped writes)";

pub enum Timing {
    Measured(u64),
    Partial(u64),
    Unavailable(&'static str),
}

impl Timing {
    pub fn is_measured(&self) -> bool {
        matches!(self, Self::Measured(_))
    }
}

impl fmt::Display for Timing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Measured(ms) => write!(f, "{ms}"),
            Self::Partial(ms) => write!(f, "{ms} (partial: successful-session timings only)"),
            Self::Unavailable(label) => f.write_str(label),
        }
    }
}

pub fn read_latency(result: &QuestionResult) -> Timing {
    if result.retrieval_failed {
        Timing::Unavailable("Unavailable (read failed or was skipped)")
    } else if result.answer_kind == AnswerKind::Error {
        Timing::Unavailable("Unavailable (no completed read)")
    } else {
        Timing::Measured(result.read_latency_ms)
    }
}

pub fn ingest_latency(
    mode: RunMode,
    latency_ms: u64,
    ingest_failed: bool,
    attempted: u64,
    stored: u64,
) -> Timing {
    if mode == RunMode::ReadOnly {
        Timing::Unavailable(SKIPPED_WRITES)
    } else {
        let session_confirmed = latency_ms != 0 || attempted != 0 || stored != 0;
        match (ingest_failed, session_confirmed) {
            (true, true) => Timing::Partial(latency_ms),
            (true, false) => Timing::Unavailable("Unavailable (no successful session confirmed)"),
            (false, true) => Timing::Measured(latency_ms),
            (false, false) => {
                Timing::Unavailable("Unavailable (zero duration or write timing unconfirmed)")
            }
        }
    }
}
