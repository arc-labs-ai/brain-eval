//! The run's mode vocabulary (report formats, ingest wait, retrieval arms,
//! repetition scope), the answer token budget, ingest-time estimates and
//! the pipeline-code provenance a report records.

mod estimate;
mod limits;
mod modes;
mod provenance;

pub use estimate::{
    estimate_ingest_minutes, MEASURED_INGEST_THROUGHPUT_MEMORIES_PER_MINUTE,
    MEASURED_SEQUENTIAL_INGEST_RATE_MEMORIES_PER_MINUTE,
};
pub use limits::{
    ANSWER_INPUT_BUDGET_TOKENS, ANSWER_OUTPUT_RESERVED_TOKENS, ANSWER_SAFETY_RESERVED_TOKENS,
    ANSWER_WINDOW_TOKENS,
};
pub use modes::{EvalArm, IngestWaitMode, RepeatScope, ReporterKind};
pub use provenance::{pipeline_code_provenance, PipelineCodeProvenance};
