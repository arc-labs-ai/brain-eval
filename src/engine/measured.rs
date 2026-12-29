use crate::bench::core::outcome::QuestionResult;
use crate::report::run_report::QuestionRecord;

#[derive(Default)]
pub struct MeasuredRows {
    // Each position represents one measured question in both vectors.
    records: Vec<(usize, QuestionRecord)>,
    results: Vec<QuestionResult>,
}

impl MeasuredRows {
    pub fn push(&mut self, idx: usize, record: QuestionRecord, result: QuestionResult) {
        self.records.push((idx, record));
        self.results.push(result);
    }

    pub fn append(&mut self, mut other: Self) {
        self.records.append(&mut other.records);
        self.results.append(&mut other.results);
    }

    pub fn results(&self) -> &[QuestionResult] {
        &self.results
    }

    pub fn is_empty(&self) -> bool {
        self.results.is_empty()
    }

    pub fn into_rows(self) -> impl Iterator<Item = (usize, QuestionRecord, QuestionResult)> {
        let mut results = self.results.into_iter();
        self.records.into_iter().map(move |(idx, record)| {
            let result = results.next().expect("each measured record has a result");
            (idx, record, result)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::core::outcome::{AnswerKind, Verdict};
    use crate::domain::QuestionType;
    use crate::engine::assemble::restore_instance_order;

    fn push_question(rows: &mut MeasuredRows, idx: usize, score: f64) {
        let result = QuestionResult {
            question_id: format!("question-{idx}"),
            question_type: QuestionType::SingleHop,
            dataset_category: None,
            question: "Where?".into(),
            ground_truth: "Berlin".into(),
            system_answer: "Berlin".into(),
            answer_kind: AnswerKind::Single,
            verdict: Verdict::NotJudged,
            score,
            write_latency_ms: 0,
            read_latency_ms: 0,
            tokens_write: 0,
            tokens_read: 0,
            synth_tokens: None,
            memories_retrieved: 0,
            retrieved_memory_contents: Vec::new(),
            judge_reasoning: String::new(),
            context_supported: None,
            context_support_reasoning: String::new(),
            ingestion_failed: false,
            retrieval_failed: false,
            write_attempted: 0,
            write_stored: 0,
            write_deduplicated: 0,
            recall_degraded: None,
            evidence_ranks: None,
        };
        let record = QuestionRecord {
            result: result.clone(),
            reader_context_tokens: 0,
            retrieved: Vec::new(),
            sets: Default::default(),
            paths: Default::default(),
            checked_answer: None,
            fail_stage: None,
            recall_trace: None,
            premise: None,
            write_settlement: None,
            plan_trace: None,
        };
        rows.push(idx, record, result);
    }

    #[test]
    fn out_of_order_groups_keep_records_paired_after_ordering() {
        let scores = [0.25, 0.5, 0.75, 1.0];
        let mut first = MeasuredRows::default();
        push_question(&mut first, 0, scores[0]);
        push_question(&mut first, 2, scores[2]);
        let mut second = MeasuredRows::default();
        push_question(&mut second, 1, scores[1]);
        push_question(&mut second, 3, scores[3]);

        let mut measured = MeasuredRows::default();
        measured.append(second);
        measured.append(first);
        let result_count = measured.results().len();
        let mut rows = measured.into_rows().collect::<Vec<_>>();
        assert_eq!(result_count, scores.len());
        assert_eq!(result_count, rows.len());

        restore_instance_order(&mut rows, |(idx, _, _)| *idx);
        for (expected_idx, (idx, record, result)) in rows.into_iter().enumerate() {
            assert_eq!(idx, expected_idx);
            assert_eq!(
                record.result.question_id,
                format!("question-{expected_idx}")
            );
            assert_eq!(record.result.question_id, result.question_id);
            assert_eq!(record.result.score, scores[expected_idx]);
            assert_eq!(result.score, scores[expected_idx]);
        }
    }
}
