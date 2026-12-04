//! Partial results on disk and a running tally on stdout while the run is
//! still going.

use std::path::{Path, PathBuf};

use tracing::warn;

use crate::bench::core::outcome::QuestionResult;
use crate::bench::report::shape::BenchmarkMeta;

/// Streams per-question results to a JSONL sidecar as the run progresses
/// and prints a running tally. The point is durability of *partial*
/// results: if the run is interrupted (crash, Ctrl-C, server death) the
/// `.partial.jsonl` file still holds every question graded so far, so the
/// metrics aren't all-or-nothing on the final report write.
pub struct IncrementalTracker {
    /// `<output_dir>/<benchmark_id>-<run_started_unix_nanos>.partial.jsonl`.
    path: PathBuf,
    /// Instances loaded for this run (denominator for progress).
    total: usize,
    /// Questions recorded so far.
    done: usize,
    /// Running sum of judge scores (numerator for running accuracy).
    score_sum: f64,
}

impl IncrementalTracker {
    /// The partial-result sidecar this tracker appends to.
    pub fn path(&self) -> &Path {
        &self.path
    }
    /// Loaded instance count used as the progress denominator.
    pub fn total(&self) -> usize {
        self.total
    }

    pub fn new(output_dir: &Path, meta: &BenchmarkMeta) -> Self {
        let path = output_dir.join(format!(
            "{}-{}.partial.jsonl",
            meta.benchmark_id, meta.run_started_unix_nanos
        ));
        Self {
            path,
            total: meta.instance_count,
            done: 0,
            score_sum: 0.0,
        }
    }

    /// Append one result as a JSON line and print a progress line. Both
    /// are best-effort: a write failure warns but never aborts the run.
    pub fn record(&mut self, result: &QuestionResult) {
        self.done += 1;
        self.score_sum += result.score;
        #[allow(clippy::cast_precision_loss)]
        let running_acc = self.score_sum / self.done as f64;

        if let Err(e) = self.append_line(result) {
            warn!(path = %self.path.display(), error = %e, "incremental result append failed");
        }

        let flag = if result.ingestion_failed {
            " INGEST-FAIL"
        } else if result.retrieval_failed {
            " RETRIEVAL-FAIL"
        } else {
            ""
        };
        println!(
            "[{:>4}/{}] {:<9} {:<10} acc={:.3} q={}{}",
            self.done,
            self.total,
            format!("{:?}", result.verdict),
            result.answer_kind,
            running_acc,
            result.question_id,
            flag,
        );
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
    }

    fn append_line(&self, result: &QuestionResult) -> std::io::Result<()> {
        use std::io::Write;
        let line = serde_json::to_string(result)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        writeln!(f, "{line}")?;
        f.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::instance::{EvalInstance, QuestionType};
    use crate::bench::runner::ingest::failed_question_result;

    struct Scratch(PathBuf);
    impl Scratch {
        fn new() -> Self {
            let root = Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .join(".work/scratchpad/080-brain-eval-pr-14-integration")
                .join(format!("progress-test-{}", uuid::Uuid::now_v7()));
            std::fs::create_dir_all(&root).unwrap();
            Self(root)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn result() -> QuestionResult {
        failed_question_result(
            &EvalInstance {
                question_id: "q1".into(),
                question: "where".into(),
                answer: "here".into(),
                question_type: QuestionType::SingleHop,
                dataset_category: None,
                conversation_id: None,
                sessions: Vec::new().into(),
            },
            "read unavailable".into(),
            false,
        )
    }
    fn tracker(path: PathBuf) -> IncrementalTracker {
        IncrementalTracker {
            path,
            total: 2,
            done: 0,
            score_sum: 0.0,
        }
    }

    #[test]
    fn progress_owner_queries_preserve_actual_append_records() {
        let scratch = Scratch::new();
        let path = scratch.0.join("partial.jsonl");
        let mut progress = tracker(path.clone());
        assert_eq!(progress.path(), path);
        assert_eq!(progress.total(), 2);
        progress.record(&result());
        progress.record(&result());
        assert_eq!(progress.done, 2);
        assert_eq!(progress.total(), 2);
        let contents = std::fs::read_to_string(progress.path()).unwrap();
        let rows: Vec<serde_json::Value> = contents
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        assert!(rows
            .iter()
            .all(|row| row["question_id"] == "q1" && row["retrieval_failed"] == true));
    }

    #[test]
    fn progress_owner_append_failure_keeps_best_effort_progress() {
        let scratch = Scratch::new();
        let mut progress = tracker(scratch.0.join("absent/partial.jsonl"));
        progress.record(&result());
        assert_eq!(progress.done, 1);
        assert_eq!(progress.total(), 2);
        assert!(!progress.path().exists());
    }
}
