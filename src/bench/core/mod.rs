//! Foundational types every other module depends on.
//!
//! - [`asked_at`] — the instant a question is asked.
//! - [`benchmark`] — the `Benchmark` trait and `EvalError`.
//! - [`instance`] — the `EvalInstance` shape every loader normalizes to.
//! - [`outcome`] — per-question results + judge verdicts.

pub mod asked_at;
pub mod benchmark;
pub mod instance;
pub mod outcome;

pub use asked_at::AskedAt;
pub use benchmark::{Benchmark, EvalError};
pub use instance::{EvalInstance, Session};
pub use outcome::{JudgeResult, QuestionResult, Verdict};
