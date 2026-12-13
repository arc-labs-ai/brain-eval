//! DMR — the Deep Memory Retrieval benchmark from the MemGPT paper
//! (2023), single-hop fact retrieval across multi-session
//! conversations.
//!
//! ## The 500 is the paper's figure, not a measured one
//!
//! DMR is **not** published in the shape this loader reads. MemGPT ships the
//! augmented MSC data, and `scripts/fetch-datasets.sh` asks for a one-time
//! manual conversion into the `dmr.jsonl` shape below; there is no download.
//! No `dmr/dmr.jsonl` exists in the local dataset cache, so nothing here —
//! the 500 questions the MemGPT paper reports, the field names, the session
//! nesting — has been checked against a file. Everything below describes the
//! target shape we convert *to*.
//!
//! Two consequences worth knowing before quoting a DMR number:
//!
//! - The row count a run reports is whatever the conversion produced, which
//!   may not be 500. Read it off the run, not off this comment.
//! - The shape carries no timestamps, so every turn is ingested with
//!   `occurred_at_unix_nanos: None` and the server anchors relative dates to
//!   ingest time. If the conversion is ever extended to carry per-session
//!   dates, pass them through the way
//!   [`crate::bench::datasets::longmemeval`] does — single-hop retrieval
//!   does not need them, but anything temporal would.
//!
//! ## File layout
//!
//! `BRAIN_EVAL_DATASETS_DIR/dmr/dmr.jsonl` — one JSON object per line.
//! Each line decodes to a single `EvalInstance`. Expected shape (the
//! field names follow the MemGPT release; `serde(rename)` glues them to
//! our internal struct):
//!
//! ```jsonc
//! {
//!   "id": "dmr-001",
//!   "question": "What is the user's favourite colour?",
//!   "answer": "blue",
//!   "conversation_id": "conv-007",
//!   "sessions": [
//!     {
//!       "session_id": "s1",
//!       "turns": [
//!         {"role": "user",      "content": "My favourite colour is blue."},
//!         {"role": "assistant", "content": "Got it."}
//!       ]
//!     }
//!   ]
//! }
//! ```
//!
//! Datasets that ship `question_type`-style tags can extend the loader
//! later; today every DMR row is treated as [`QuestionType::SingleHop`].

use std::path::Path;

use serde::Deserialize;

use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::{EvalInstance, QuestionType, Session};
use crate::bench::report::shape::DatasetBundle;
use crate::bench::score::metrics::SignalMetric;
use crate::client::turn::TurnRecord;

/// The DMR benchmark.
pub struct DmrBenchmark;

impl Benchmark for DmrBenchmark {
    fn signal_metric(&self) -> SignalMetric {
        SignalMetric::SubstringRecall
    }
    fn id(&self) -> &'static str {
        "dmr"
    }

    fn display_name(&self) -> &'static str {
        "DMR (MemGPT 2023)"
    }

    fn url(&self) -> &'static str {
        "https://arxiv.org/abs/2310.08560"
    }

    fn load(&self, datasets_dir: &Path) -> Result<Vec<EvalInstance>, EvalError> {
        let mut instances = Vec::new();
        self.visit_instances(datasets_dir, &mut |instance| instances.push(instance))?;
        Ok(instances)
    }

    fn visit_instances(
        &self,
        datasets_dir: &Path,
        emit: &mut dyn FnMut(EvalInstance),
    ) -> Result<Vec<DatasetBundle>, EvalError> {
        let path = datasets_dir.join("dmr").join("dmr.jsonl");
        let bundle = crate::bench::datasets::visit_jsonl(&path, |row: DmrRow| {
            emit(row.into_eval_instance());
            Ok(())
        })?;
        Ok(vec![bundle])
    }

    fn dataset_files(&self, datasets_dir: &Path) -> Vec<std::path::PathBuf> {
        vec![datasets_dir.join("dmr").join("dmr.jsonl")]
    }
}

// ---------------------------------------------------------------------------
// Wire shapes (just for parsing — `From<DmrRow> for EvalInstance`)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct DmrRow {
    id: String,
    question: String,
    answer: String,
    conversation_id: Option<String>,
    #[serde(default)]
    sessions: Vec<DmrSession>,
}

#[derive(Debug, Deserialize)]
struct DmrSession {
    #[serde(default = "default_session_id")]
    session_id: String,
    #[serde(default)]
    turns: Vec<DmrTurn>,
}

#[derive(Debug, Deserialize)]
struct DmrTurn {
    role: String,
    content: String,
}

fn default_session_id() -> String {
    "session-0".to_owned()
}

impl DmrRow {
    fn into_eval_instance(self) -> EvalInstance {
        EvalInstance {
            question_id: self.id,
            question: self.question,
            answer: self.answer,
            question_type: QuestionType::SingleHop,
            dataset_category: None,
            conversation_id: self.conversation_id,
            sessions: self
                .sessions
                .into_iter()
                .enumerate()
                .map(|(index, s)| Session {
                    session_id: s.session_id,
                    turns: s
                        .turns
                        .into_iter()
                        .map(|t| TurnRecord {
                            speaker: None,
                            session_id: index as u64 + 1,
                            role: t.role,
                            content: t.content,
                            occurred_at_unix_nanos: None,
                        })
                        .collect(),
                })
                .collect::<Vec<_>>()
                .into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_minimal_row() {
        let line = r#"{"id":"dmr-001","question":"Colour?","answer":"blue","sessions":[]}"#;
        let row: DmrRow = serde_json::from_str(line).expect("parse");
        let inst = row.into_eval_instance();
        assert_eq!(inst.question_id, "dmr-001");
        assert_eq!(inst.question, "Colour?");
        assert_eq!(inst.answer, "blue");
        assert!(inst.sessions.is_empty());
        assert_eq!(inst.question_type, QuestionType::SingleHop);
    }

    #[test]
    fn parses_row_with_turns() {
        let line = r#"{"id":"x","question":"q","answer":"a","sessions":[{"session_id":"s","turns":[{"role":"user","content":"hi"}]}]}"#;
        let row: DmrRow = serde_json::from_str(line).expect("parse");
        let inst = row.into_eval_instance();
        assert_eq!(inst.sessions.len(), 1);
        assert_eq!(inst.sessions[0].turns.len(), 1);
        assert_eq!(inst.sessions[0].turns[0].role, "user");
    }

    #[test]
    fn missing_dataset_is_reported_as_unavailable_by_the_matrix() {
        let tmp = std::env::temp_dir().join("definitely-not-there-brain-eval");
        let rows = crate::bench::datasets::matrix::inspect(&tmp).expect("missing is reportable");
        let dmr = rows.iter().find(|row| row.id == "dmr").expect("DMR row");

        assert!(!dmr.available);
        assert_eq!(dmr.instance_count, None);
        assert_eq!(dmr.reason.as_deref(), Some("dataset file not found"));
        assert_eq!(
            dmr.expected_path.as_deref(),
            Some(tmp.join("dmr/dmr.jsonl").to_str().expect("utf-8 path"))
        );
    }

    #[test]
    fn corrupt_dataset_still_returns_a_parse_error() {
        // The pid keeps two concurrent `cargo test` invocations apart: a
        // fixed path lets one run delete the dataset the other is loading,
        // and the loser reports a parse error it never wrote.
        let root =
            std::env::temp_dir().join(format!("brain-eval-dmr-corrupt-{}", std::process::id()));
        std::fs::create_dir_all(root.join("dmr")).expect("create test dataset dir");
        let path = root.join("dmr/dmr.jsonl");
        std::fs::write(&path, b"not json\n").expect("write corrupt dataset");

        let err = DmrBenchmark.load(&root).unwrap_err();
        assert!(matches!(err, EvalError::ParseError { .. }));
        let _ = std::fs::remove_file(path);
        let _ = std::fs::remove_dir(root.join("dmr"));
        let _ = std::fs::remove_dir(root);
    }
}
