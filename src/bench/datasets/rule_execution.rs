//! Rule-execution — a compiled-in benchmark whose answers are true by construction.
//!
//! Each row states an operative business rule, adds same-topic memories that do
//! not contain its value, and asks for the result of applying that rule. Some
//! rows state an earlier rule and then supersede it. The construction makes the
//! gold answer both necessary and uniquely retrievable, unlike an authored
//! question whose intended inference can be ambiguous.

use std::path::Path;

use crate::bench::core::benchmark::{Benchmark, EvalError};
use crate::bench::core::instance::{EvalInstance, Session};
use crate::client::turn::TurnRecord;
use crate::domain::QuestionType;

/// Compiled-in rule-execution benchmark.
pub struct RuleExecutionBenchmark;

const CONVERSATION_PREFIX: &str = "rule-execution";
const SEED: u64 = 0x7a11_5eed;
const CASE_COUNT: usize = 32;

struct RuleFamily {
    tag: &'static str,
    topic: &'static str,
    rule: &'static str,
    question: &'static str,
    values: &'static [&'static str],
    distractors: &'static [&'static str],
}

const FAMILIES: &[RuleFamily] = &[
    RuleFamily {
        tag: "escalation",
        topic: "account support",
        rule: "The support policy for {subject} says Enterprise cases must be escalated within {value}.",
        question: "An Enterprise case from {subject} has just arrived. What escalation window applies?",
        values: &["2 business hours", "4 business hours", "1 business day", "3 business days"],
        distractors: &[
            "The account has a quarterly service review.",
            "The account uses the priority support queue.",
            "The account's renewal is scheduled for next quarter.",
            "The account has a named customer-success manager.",
            "The account opened a ticket about data exports.",
        ],
    },
    RuleFamily {
        tag: "reporting",
        topic: "incident reporting",
        rule: "The reporting rule for {subject} requires incident dates in {value} format.",
        question: "When preparing {subject}'s incident report, which date format must be used?",
        values: &["YYYY-MM-DD", "DD-MMM-YYYY", "MM/DD/YYYY", "YYYY/MM/DD"],
        distractors: &[
            "The report includes a severity and an owner field.",
            "The incident review is sent to the reliability team.",
            "The report is archived with the postmortem notes.",
            "The incident dashboard groups events by service.",
            "The report includes the affected deployment.",
        ],
    },
    RuleFamily {
        tag: "approval",
        topic: "purchasing workflow",
        rule: "The purchasing rule for {subject} requires requests above the threshold to be approved by {value}.",
        question: "A new request above the threshold is submitted for {subject}. Who must approve it?",
        values: &["the finance director", "the operations director", "the procurement lead", "the regional controller"],
        distractors: &[
            "The request is entered through the central purchasing portal.",
            "The project has a budget owner and a delivery manager.",
            "Vendor quotes are attached to every purchase request.",
            "The purchasing team reviews requests each afternoon.",
            "The project uses a standard supplier agreement.",
        ],
    },
    RuleFamily {
        tag: "retention",
        topic: "records management",
        rule: "The records rule for {subject} requires source records to be retained for {value}.",
        question: "For how long must source records for {subject} be retained?",
        values: &["90 days", "180 days", "2 years", "7 years"],
        distractors: &[
            "The records are stored in the compliance archive.",
            "The department assigns an owner to each record series.",
            "Access to the archive is logged for audit purposes.",
            "The records are tagged with their originating workflow.",
            "The compliance team performs a quarterly inventory.",
        ],
    },
];

const SUBJECTS: &[&str] = &[
    "Northstar",
    "Bluebird",
    "Cedar",
    "Orchid",
    "Summit",
    "Harbor",
    "Juniper",
    "Atlas",
];

#[derive(Clone)]
struct GeneratedCase {
    id: String,
    question: String,
    answer: String,
    memories: Vec<String>,
    rule_indices: Vec<usize>,
    superseded: bool,
}

struct Generator(u64);

impl Generator {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self, upper: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((self.0 >> 32) as usize) % upper
    }
}

fn render(template: &str, subject: &str, value: &str) -> String {
    template
        .replace("{subject}", subject)
        .replace("{value}", value)
}

fn generate_cases(seed: u64) -> Vec<GeneratedCase> {
    let mut generator = Generator::new(seed);
    let mut cases = Vec::with_capacity(CASE_COUNT);
    for index in 0..CASE_COUNT {
        let family = &FAMILIES[generator.next(FAMILIES.len())];
        let subject = SUBJECTS[(index + generator.next(SUBJECTS.len())) % SUBJECTS.len()];
        let value_index = generator.next(family.values.len());
        let superseded = index % 4 == 0;
        let new_value = family.values[value_index];
        let old_value = family.values[(value_index + 1) % family.values.len()];
        let distractor_count = 2 + generator.next(4);
        let gap = 1 + generator.next(5);
        let mut memories = Vec::with_capacity(distractor_count + gap + 2);
        let mut rule_indices = Vec::new();
        if superseded {
            rule_indices.push(memories.len());
            memories.push(render(family.rule, subject, old_value));
        }
        for offset in 0..(if superseded { gap } else { gap + 1 }) {
            memories.push(format!(
                "{} note {}: {}",
                family.topic,
                offset + 1,
                family.distractors[(index + offset) % family.distractors.len()]
                    .replace("{subject}", subject)
            ));
        }
        rule_indices.push(memories.len());
        memories.push(render(family.rule, subject, new_value));
        for offset in 0..distractor_count {
            memories.push(format!(
                "{} follow-up {}: {}",
                family.topic,
                offset + 1,
                family.distractors[(index + gap + offset + 1) % family.distractors.len()]
                    .replace("{subject}", subject)
            ));
        }
        let answer = new_value.to_owned();
        let answer_memory_count = memories
            .iter()
            .filter(|memory| memory.contains(&answer))
            .count();
        assert_eq!(
            answer_memory_count, 1,
            "rule-execution case {index} has a non-unique gold answer {answer:?}"
        );
        assert!(memories[rule_indices[rule_indices.len() - 1]].contains(&answer));
        cases.push(GeneratedCase {
            id: format!("{}-{:02}", family.tag, index + 1),
            question: render(family.question, subject, ""),
            answer,
            memories,
            rule_indices,
            superseded,
        });
    }
    cases
}

impl Benchmark for RuleExecutionBenchmark {
    fn id(&self) -> &'static str {
        "rule-execution"
    }

    fn display_name(&self) -> &'static str {
        "Rule execution (context execution)"
    }

    fn url(&self) -> &'static str {
        "https://github.com/arc-labs-ai/brain-eval#rule-execution"
    }

    fn requires_datasets_dir(&self) -> bool {
        false
    }

    fn load(&self, _datasets_dir: &Path) -> Result<Vec<EvalInstance>, EvalError> {
        Ok(generate_cases(SEED)
            .into_iter()
            .map(|case| {
                let conversation_id = format!("{}-{}", CONVERSATION_PREFIX, case.id);
                let operative_rule_index = *case.rule_indices.last().expect("operative rule");
                let expected_rule_count = if case.superseded { 2 } else { 1 };
                assert_eq!(
                    case.rule_indices.len(),
                    expected_rule_count,
                    "rule-execution case has inconsistent planted rule metadata"
                );
                assert!(case.memories[operative_rule_index].contains(&case.answer));
                EvalInstance {
                    asked_at: None,
                    evidence: super::Evidence::Unknown,
                    question_id: case.id,
                    question: case.question,
                    answer: case.answer,
                    question_type: QuestionType::ContextExecution,
                    dataset_category: None,
                    conversation_id: Some(conversation_id),
                    sessions: vec![Session {
                        session_id: "rule-execution-session-0".to_owned(),
                        turns: case
                            .memories
                            .into_iter()
                            .map(|content| TurnRecord {
                                session_id: 0,
                                role: "user".to_owned(),
                                content,
                                source_context: None,
                            })
                            .collect(),
                    }]
                    .into(),
                }
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::capability::Capability;

    #[test]
    fn generated_size_and_shape_are_stable() {
        let cases = generate_cases(SEED);
        assert_eq!(cases.len(), CASE_COUNT);
        assert!(cases.iter().any(|case| case.superseded));
        assert!(cases.iter().any(|case| case.rule_indices.len() == 2));
        assert!(cases.iter().any(|case| case.memories.len() >= 5));
    }

    #[test]
    fn generation_is_deterministic_for_a_seed() {
        let first = generate_cases(SEED);
        let second = generate_cases(SEED);
        assert_eq!(first.len(), second.len());
        for (left, right) in first.iter().zip(second.iter()) {
            assert_eq!(left.id, right.id);
            assert_eq!(left.question, right.question);
            assert_eq!(left.answer, right.answer);
            assert_eq!(left.memories, right.memories);
        }
        assert_ne!(
            first[0].memories,
            generate_cases(SEED.wrapping_add(1))[0].memories
        );
    }

    #[test]
    fn every_gold_is_unique_to_the_operative_rule_memory() {
        for case in generate_cases(SEED) {
            let matching: Vec<_> = case
                .memories
                .iter()
                .enumerate()
                .filter(|(_, memory)| memory.contains(&case.answer))
                .map(|(index, _)| index)
                .collect();
            assert_eq!(matching.len(), 1, "{} has duplicate gold text", case.id);
            assert_eq!(
                matching[0],
                *case.rule_indices.last().expect("operative rule")
            );
        }
    }

    #[test]
    fn superseded_cases_use_the_later_rule_value() {
        for case in generate_cases(SEED)
            .into_iter()
            .filter(|case| case.superseded)
        {
            assert_eq!(case.rule_indices.len(), 2);
            assert!(case.rule_indices[0] < case.rule_indices[1]);
            assert!(case.memories[case.rule_indices[1]].contains(&case.answer));
            assert!(!case.memories[case.rule_indices[0]].contains(&case.answer));
        }
    }

    #[test]
    fn every_question_maps_to_context_execution() {
        let instances = RuleExecutionBenchmark.load(Path::new(".")).expect("load");
        assert!(instances.iter().all(
            |instance| Capability::from(instance.question_type) == Capability::ContextExecution
        ));
    }
}
