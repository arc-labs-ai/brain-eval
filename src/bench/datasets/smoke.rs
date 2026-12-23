//! Smoke — a compiled-in micro-benchmark for fast inner-loop signal.
//!
//! Unlike the file-backed datasets (DMR, LongMemEval, LoCoMo), the
//! smoke corpus ships in the binary: 18 short memories about a single
//! fictional engineer ("Sarah Chen" at "Aurora Robotics") plus 12
//! questions, each citing the corpus memories its answer rests on.
//!
//! ## Why it exists
//!
//! It runs in seconds against a live `brain-server`, needs no dataset
//! download (`requires_datasets_dir() == false`), and reproduces the
//! exact battery we'd otherwise eyeball by hand in the shell. It's the
//! canary: if a substrate change regresses recall, `brain-eval smoke`
//! catches it before any real benchmark run.
//!
//! ## Gold answers and citations
//!
//! Each `answer` is the answer to its question, as the judge grades it.
//! Each corpus memory is ingested as turn `D1:<n>` (its 1-based position),
//! and each question cites the turns its answer rests on, so retrieval is
//! scored by where those memories rank — never by matching answer text.

use std::path::Path;
use std::sync::Arc;

use crate::bench::core::benchmark::{Benchmark, EvalError};
use brain_db_sdk::wire::types::{Source, SourceContext};

use super::{Evidence, EvidenceKind, Reach, TurnRef};
use crate::bench::core::instance::{EvalInstance, Session};
use crate::bench::score::metrics::SignalMetric;
use crate::client::turn::TurnRecord;
use crate::domain::QuestionType;

/// Compiled-in smoke benchmark.
pub struct SmokeBenchmark;

/// The shared conversation key — all 12 questions run against the one
/// ingested corpus, so the runner ingests it once.
const CONVERSATION_ID: &str = "smoke-aurora-corpus";

/// The 18-memory corpus. One memory per entry; ingested as 18
/// user-turn ENCODEs.
const CORPUS: &[&str] = &[
    "Sarah Chen is a senior backend engineer at Aurora Robotics. She leads the payments platform team, which owns transaction processing, fraud detection, and the merchant payout pipeline.",
    "Sarah strongly prefers Rust over Go for new backend services. She cites Rust's compile-time memory safety, fearless concurrency, and zero-cost abstractions as the deciding factors for high-throughput systems.",
    "Sarah dislikes synchronous daily standup meetings. She believes they interrupt deep work and pushes her team toward async written status updates posted in Slack each morning.",
    "The Phoenix project is the migration of Aurora's legacy billing monolith into event-sourced microservices. The effort is scoped to finish in Q3 and is expected to cut month-end invoicing time from six hours to under twenty minutes.",
    "Sarah is the technical lead of the Phoenix project. She owns the architecture decision records and personally reviews every schema change to the event store.",
    "On March 14th 2026, the Phoenix project shipped its first service to production: the invoice generator. The rollout used a blue-green deployment and completed with zero customer-facing downtime.",
    "Sarah gave a talk at RustConf 2026 titled \"Scaling Event-Sourced Systems to Millions of Transactions a Day.\" The session covered snapshotting strategies, idempotent consumers, and back-pressure in async pipelines.",
    "Aurora Robotics closed a 40 million dollar Series B financing round led by Sequoia Capital. The company plans to use the funding to expand its warehouse automation division and double its engineering headcount over the next year.",
    "Last week the legacy billing monolith suffered a two-hour outage during peak traffic. The customer support team logged a sharp spike in complaints about failed payments and duplicate charges.",
    "Outside of work, Sarah is learning to play the cello. She practices for thirty minutes every morning before logging on and is preparing to perform a Bach suite at a community recital in the fall.",
    "Marcus Lee is the staff site reliability engineer at Aurora Robotics. He owns the on-call rotation and incident response for the payments platform.",
    "Aurora Robotics uses PostgreSQL for transactional data and ClickHouse for analytics. The Phoenix project introduces Kafka as the event backbone for the new microservices.",
    "Sarah mentors two junior engineers, Priya and Tom, with weekly one-on-ones focused on systems design and code-review habits.",
    "The fraud detection service uses a gradient-boosted decision-tree model retrained nightly on the previous day's labeled transaction outcomes.",
    "Aurora Robotics was founded in 2019 in Boston and now employs about 180 people across engineering, operations, and sales.",
    "Sarah's favorite debugging technique is writing a failing test first, then bisecting with git to find the commit that introduced the regression.",
    "The biggest risk in the Phoenix migration is dual-write consistency between the old monolith and the new event store during the cutover window.",
    "On a typical morning Sarah reviews overnight alerts, triages the team's open pull requests, then blocks two hours for focused architecture work on Phoenix.",
];

/// One question: its id, the question, its gold answer, its type, and the
/// corpus memories (1-based positions in [`CORPUS`]) the answer rests on.
struct SmokeQuestion {
    id: &'static str,
    question: &'static str,
    answer: &'static str,
    question_type: QuestionType,
    evidence: &'static [u32],
}

/// The questions. Each gold answer is the answer to its question, grounded
/// in the memories it cites; retrieval is scored by where those memories
/// rank, not by matching the answer text.
const QUESTIONS: &[SmokeQuestion] = &[
    SmokeQuestion {
        id: "smoke-01",
        question: "Who leads the payments team at Aurora?",
        answer: "Sarah Chen",
        question_type: QuestionType::SingleHop,
        evidence: &[1],
    },
    SmokeQuestion {
        id: "smoke-02",
        question: "What language does Sarah prefer for backend work?",
        answer: "Rust",
        question_type: QuestionType::Preference,
        evidence: &[2],
    },
    SmokeQuestion {
        id: "smoke-03",
        question: "What does Sarah think about morning meetings?",
        answer: "She dislikes synchronous daily standup meetings",
        question_type: QuestionType::Preference,
        evidence: &[3],
    },
    SmokeQuestion {
        id: "smoke-04",
        question: "When did the Phoenix project ship its first service?",
        answer: "March 14th 2026",
        question_type: QuestionType::Temporal,
        evidence: &[6],
    },
    SmokeQuestion {
        id: "smoke-05",
        question: "Who is the technical lead of Phoenix?",
        answer: "Sarah Chen",
        question_type: QuestionType::MultiHop,
        evidence: &[5, 1],
    },
    SmokeQuestion {
        id: "smoke-06",
        question: "How much did Aurora raise in its Series B?",
        answer: "40 million dollars",
        question_type: QuestionType::SingleHop,
        evidence: &[8],
    },
    SmokeQuestion {
        id: "smoke-07",
        question: "How was Aurora Robotics funded?",
        answer: "A 40 million dollar Series B round led by Sequoia Capital",
        question_type: QuestionType::SingleHop,
        evidence: &[8],
    },
    SmokeQuestion {
        id: "smoke-08",
        question: "What instrument is Sarah learning to play?",
        answer: "The cello",
        question_type: QuestionType::Preference,
        evidence: &[10],
    },
    SmokeQuestion {
        id: "smoke-09",
        question: "Who handles incident response at Aurora?",
        answer: "Marcus Lee",
        question_type: QuestionType::SingleHop,
        evidence: &[11],
    },
    SmokeQuestion {
        id: "smoke-10",
        question: "What databases does Aurora use?",
        answer: "PostgreSQL and ClickHouse",
        question_type: QuestionType::SingleHop,
        evidence: &[12],
    },
    SmokeQuestion {
        id: "smoke-11",
        question: "How does Sarah debug regressions?",
        answer: "Writing a failing test first, then bisecting with git to find the commit that introduced the regression",
        question_type: QuestionType::Preference,
        evidence: &[16],
    },
    SmokeQuestion {
        id: "smoke-12",
        question: "What is the biggest risk in the Phoenix migration?",
        answer: "Dual-write consistency between the old monolith and the new event store during the cutover",
        question_type: QuestionType::MultiHop,
        evidence: &[17],
    },
];

/// The one session's number in a citation (`D1:<turn>`).
const SESSION: u32 = 1;

impl SmokeQuestion {
    /// The cited corpus memories, as turns of the one session. Memory `n`
    /// is the `n`-th turn ingested, so the furthest cited one is the reach.
    fn evidence(&self) -> Evidence {
        let refs: Vec<TurnRef> = self
            .evidence
            .iter()
            .map(|&turn| TurnRef::new(SESSION, turn))
            .collect();
        let furthest = self.evidence.iter().copied().max().unwrap_or(0);
        Evidence::Turns {
            refs,
            reach: Reach::Through(furthest as usize),
        }
    }
}

impl SmokeBenchmark {
    /// Build the shared session — every corpus memory as one user turn.
    fn corpus_session() -> Session {
        Session {
            session_id: "smoke-session-0".to_owned(),
            turns: (1..)
                .zip(CORPUS)
                .map(|(turn, line)| TurnRecord {
                    session_id: 0,
                    role: "user".to_owned(),
                    content: (*line).to_owned(),
                    source_context: Some(SourceContext {
                        source: Some(Source {
                            id: Some(TurnRef::new(SESSION, turn).to_string().into()),
                            title: None,
                            part_of: None,
                        }),
                        ..SourceContext::default()
                    }),
                })
                .collect(),
        }
    }
}

impl Benchmark for SmokeBenchmark {
    fn signal_metric(&self) -> SignalMetric {
        SignalMetric::NdcgAt5
    }
    fn id(&self) -> &'static str {
        "smoke"
    }

    fn display_name(&self) -> &'static str {
        "Smoke (Aurora Robotics corpus)"
    }

    fn url(&self) -> &'static str {
        "https://github.com/arc-labs-ai/brain-eval#smoke"
    }

    fn requires_datasets_dir(&self) -> bool {
        false
    }

    fn evidence(&self) -> EvidenceKind {
        EvidenceKind::Turns
    }

    fn load(&self, _datasets_dir: &Path) -> Result<Vec<EvalInstance>, EvalError> {
        // Every instance carries the same conversation so the runner
        // ingests the corpus once (off the first instance) and runs all
        // 12 questions against it.
        let sessions: Arc<[Session]> = vec![Self::corpus_session()].into();
        let instances = QUESTIONS
            .iter()
            .map(|question| EvalInstance {
                asked_at: None,
                evidence: question.evidence(),
                question_id: question.id.to_owned(),
                question: question.question.to_owned(),
                answer: question.answer.to_owned(),
                question_type: question.question_type,
                dataset_category: None,
                conversation_id: Some(CONVERSATION_ID.to_owned()),
                sessions: Arc::clone(&sessions),
            })
            .collect();
        Ok(instances)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn questions_share_one_session_allocation() {
        let instances = SmokeBenchmark.load(Path::new(".")).expect("load");
        assert!(instances.len() > 1);
        for instance in &instances[1..] {
            assert!(Arc::ptr_eq(&instances[0].sessions, &instance.sessions));
            assert_eq!(
                instances[0].sessions[0].turns[0].content.as_ptr(),
                instance.sessions[0].turns[0].content.as_ptr()
            );
        }
    }

    #[test]
    fn loads_twelve_questions() {
        let insts = SmokeBenchmark.load(Path::new(".")).expect("load");
        assert_eq!(insts.len(), 12);
        // Every question shares the conversation so ingest happens once.
        assert!(insts
            .iter()
            .all(|i| i.conversation_id.as_deref() == Some(CONVERSATION_ID)));
        // Each instance carries the full 18-memory corpus.
        assert!(insts.iter().all(|i| i.sessions.len() == 1));
        assert!(insts.iter().all(|i| i.sessions[0].turns.len() == 18));
    }

    /// A gold answer is an answer to its question, grounded in the
    /// memories it cites: every word of it of three or more letters is a
    /// word of a cited memory (allowing a plural or inflected ending).
    #[test]
    fn every_gold_answer_is_grounded_in_its_cited_memories() {
        let words = |text: &str| -> Vec<String> {
            text.split(|c: char| !c.is_alphanumeric())
                .filter(|word| word.chars().count() >= 3 || word.chars().all(char::is_numeric))
                .filter(|word| !word.is_empty())
                .map(str::to_lowercase)
                .collect()
        };
        for question in QUESTIONS {
            assert!(
                !question.evidence.is_empty(),
                "{} cites nothing",
                question.id
            );
            let cited: Vec<String> = question
                .evidence
                .iter()
                .flat_map(|&turn| words(CORPUS[turn as usize - 1]))
                .collect();
            for word in words(question.answer) {
                assert!(
                    cited
                        .iter()
                        .any(|known| word.starts_with(known.as_str()) || known.starts_with(&word)),
                    "{}: {word:?} is not in its cited memories",
                    question.id
                );
            }
        }
    }

    /// Every citation names a corpus memory, and ingesting through the
    /// citation's reach ingests it, so retrieval is scored by where the
    /// cited memories rank.
    #[test]
    fn every_question_cites_corpus_memories_it_can_be_scored_by() {
        let instances = SmokeBenchmark.load(Path::new(".")).expect("load");
        let turns = &instances[0].sessions[0].turns;
        for instance in &instances {
            let Evidence::Turns { refs, reach } = &instance.evidence else {
                panic!("{} cites no turns", instance.question_id);
            };
            for cited in refs {
                assert_eq!(cited.session(), SESSION);
                let turn = &turns[cited.turn() as usize - 1];
                assert_eq!(turn.source_turn_id(), Some(cited.to_string().as_str()));
                assert!(
                    matches!(reach, Reach::Through(n) if *n >= cited.turn() as usize),
                    "{}: reach {reach:?} stops before {cited}",
                    instance.question_id
                );
            }
        }
    }

    #[test]
    fn does_not_require_datasets_dir() {
        assert!(!SmokeBenchmark.requires_datasets_dir());
    }
}
