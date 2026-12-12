//! Namespace-wide RECALL eval scenario.
//!
//! Measures the cross-space read capability (Brain's `scope = Namespace`) that a
//! plain space-scoped recall cannot serve. A real multi-app user's memory is
//! split across spaces — a work space, a home space, a health space, and so on,
//! all under one namespace (tenant). Space-scoped recall from any single space
//! can only see that space; namespace-wide recall fans out across every space
//! the caller owns within its namespace (never crossing namespaces) and merges.
//!
//! The scenario ingests one synthetic persona whose facts are partitioned into
//! K facets (one space each) under a single fresh namespace, then asks each
//! question TWO ways from ONE primary connection:
//!   - **space-scoped** (baseline): only the primary space's facts are
//!     reachable, so a question whose answer lives in a sibling space MISSES;
//!   - **namespace-wide**: every facet is reachable, so all questions can hit.
//!
//! The metric is **retrieval containment** — did the gold answer's key phrase
//! appear in the returned memory set — not an LLM judge, so it isolates the
//! read-scope effect and needs no judge model. The reported delta
//! (`namespace-wide − space-scoped`) is the capability's benefit.

use std::net::SocketAddr;
use std::time::{Duration, Instant};

use brain_db_sdk::wire::types::RecallScopeWire;

use crate::blackbox::marker::hex16;
use crate::client::harness::{BrainEvalHarness, HarnessError};
use crate::client::turn::TurnRecord;

/// One facet of the persona — a space holding a cluster of related facts.
struct Facet {
    /// Human label (diagnostics only).
    label: &'static str,
    /// Facts ingested into this facet's own space.
    facts: &'static [&'static str],
}

/// One question, the facet whose space holds its answer, and the gold key
/// phrase a correct recall must surface (case-insensitive substring).
struct Question {
    facet: usize,
    cue: &'static str,
    gold: &'static str,
}

/// The synthetic persona: "Mira", one tenant, five facets across five spaces.
/// Each fact is distinctive so retrieval containment is unambiguous, and each
/// question is answerable from exactly one facet.
const FACETS: &[Facet] = &[
    Facet {
        label: "work",
        facts: &[
            "My manager at NeuraCorp is Diana Okonkwo.",
            "Our team ships the billing reconciliation service.",
            "My work laptop asset tag is NC-88213.",
        ],
    },
    Facet {
        label: "home",
        facts: &[
            "I live at 44 Larch Street in Portland.",
            "My landlord is Sam Rivera.",
            "The spare key is hidden under the blue planter.",
        ],
    },
    Facet {
        label: "health",
        facts: &[
            "I am allergic to penicillin.",
            "My blood type is O negative.",
            "My physiotherapist is Dr. Hannah Voss.",
        ],
    },
    Facet {
        label: "hobby",
        facts: &[
            "I play upright bass in a jazz trio called Blue Meridian.",
            "We rehearse every Thursday evening.",
            "My bass is a 1978 Fender Precision.",
        ],
    },
    Facet {
        label: "travel",
        facts: &[
            "My passport number is X1234567.",
            "My preferred airline is Cascade Air.",
            "I always request a seat in row 11.",
        ],
    },
];

const QUESTIONS: &[Question] = &[
    Question {
        facet: 0,
        cue: "Who is my manager?",
        gold: "Diana Okonkwo",
    },
    Question {
        facet: 0,
        cue: "What is my work laptop asset tag?",
        gold: "NC-88213",
    },
    Question {
        facet: 1,
        cue: "What street do I live on?",
        gold: "Larch",
    },
    Question {
        facet: 1,
        cue: "Who is my landlord?",
        gold: "Sam Rivera",
    },
    Question {
        facet: 2,
        cue: "What am I allergic to?",
        gold: "penicillin",
    },
    Question {
        facet: 2,
        cue: "What is my blood type?",
        gold: "O negative",
    },
    Question {
        facet: 3,
        cue: "What is the name of my jazz trio?",
        gold: "Blue Meridian",
    },
    Question {
        facet: 3,
        cue: "What day do we rehearse?",
        gold: "Thursday",
    },
    Question {
        facet: 4,
        cue: "What is my passport number?",
        gold: "X1234567",
    },
    Question {
        facet: 4,
        cue: "Which airline do I prefer?",
        gold: "Cascade Air",
    },
];

/// Safety cap on returned memories per recall.
const MAX_RESULTS: u32 = 25;

/// The facet whose connection every recall is issued from. Space-scoped
/// recall reaches only this facet's space; namespace-wide reaches them all.
const PRIMARY_FACET: usize = 0;

/// Where a question's answer lives: the facet's label, and whether that is a
/// space other than the primary one the recalls are issued from.
fn answer_location(q: &Question) -> (&'static str, bool) {
    (FACETS[q.facet].label, q.facet != PRIMARY_FACET)
}

/// What one facet's ingest put into its own space.
#[derive(Debug, Clone)]
pub struct FacetIngest {
    /// The facet's human label.
    pub label: &'static str,
    /// First 12 hex chars of the space the facts went into.
    pub space: String,
    /// Memories the ingest stored.
    pub stored: usize,
}

/// One question's retrieval containment under each read scope, asked from
/// the one primary connection.
#[derive(Debug, Clone)]
pub struct ScopeComparison {
    /// The question asked.
    pub cue: &'static str,
    /// Label of the facet whose space holds the answer.
    pub facet: &'static str,
    /// The answer lives in a space other than the primary one — the set
    /// namespace-wide unlocks and space-scoped cannot reach.
    pub sibling_space: bool,
    /// The gold phrase appeared in a space-scoped recall.
    pub space_hit: bool,
    /// The gold phrase appeared in a namespace-wide recall.
    pub namespace_hit: bool,
}

/// Full namespace-wide scenario result.
#[derive(Debug, Clone)]
pub struct NamespaceWideReport {
    /// The fresh namespace the run ingested into.
    pub namespace: String,
    /// Per-facet ingest, in facet order.
    pub facets: Vec<FacetIngest>,
    /// A sibling-space fact surfaced namespace-wide inside the settle
    /// window. `false` means the measurement raced the indexers and may
    /// understate namespace-wide accuracy.
    pub settled: bool,
    /// Per-question comparison, in question order.
    pub questions: Vec<ScopeComparison>,
}

impl NamespaceWideReport {
    /// Questions asked.
    #[must_use]
    pub fn total(&self) -> usize {
        self.questions.len()
    }

    /// Questions the space-scoped baseline answered.
    #[must_use]
    pub fn space_hits(&self) -> usize {
        self.questions.iter().filter(|q| q.space_hit).count()
    }

    /// Questions namespace-wide recall answered.
    #[must_use]
    pub fn namespace_hits(&self) -> usize {
        self.questions.iter().filter(|q| q.namespace_hit).count()
    }

    /// Questions whose answer lives in a space other than the primary.
    #[must_use]
    pub fn cross_space(&self) -> usize {
        self.questions.iter().filter(|q| q.sibling_space).count()
    }

    /// Namespace-wide recall strictly beat space-scoped — it unlocked the
    /// sibling-space answers, which is the capability under test.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.namespace_hits() > self.space_hits()
    }

    /// Human-readable per-question report.
    #[must_use]
    pub fn to_text(&self) -> String {
        let total = self.total();
        let (space_hits, ns_hits) = (self.space_hits(), self.namespace_hits());
        let space_acc = ratio(space_hits, total);
        let ns_acc = ratio(ns_hits, total);
        let cross_space = self.cross_space();

        let mut s = format!("  namespace : {}\n", self.namespace);
        s.push_str(&format!("  facets    : {} spaces\n", self.facets.len()));
        s.push_str(&format!("  questions : {total}\n\n"));
        for f in &self.facets {
            s.push_str(&format!(
                "  ingested facet '{}' ({} facts) into space {}\n",
                f.label, f.stored, f.space
            ));
        }
        s.push('\n');
        if !self.settled {
            s.push_str(
                "  warning: sibling-space fact never surfaced namespace-wide within the settle \
                 window; results may understate namespace-wide accuracy (indexing lag or a real \
                 gap)\n\n",
            );
        }
        s.push_str(&format!(
            "  {:<40}  {:<8}  {:>6}  {:>6}\n",
            "question", "facet", "space", "ns"
        ));
        for q in &self.questions {
            s.push_str(&format!(
                "  {:<40}  {:<8}  {:>6}  {:>6}\n",
                truncate(q.cue, 40),
                q.facet,
                mark(q.space_hit),
                mark(q.namespace_hit),
            ));
        }
        s.push('\n');
        s.push_str("  ── results ─────────────────────────────────────────────\n");
        s.push_str(&format!(
            "  space-scoped   : {space_hits}/{total}  ({:.0}%)   [only the primary space is \
             reachable]\n",
            space_acc * 100.0
        ));
        s.push_str(&format!(
            "  namespace-wide : {ns_hits}/{total}  ({:.0}%)   [every space in the namespace]\n",
            ns_acc * 100.0
        ));
        s.push_str(&format!(
            "  improvement    : +{:.0} pts   ({cross_space} of {total} answers live in a sibling \
             space)\n",
            (ns_acc - space_acc) * 100.0
        ));
        s.push_str(&if self.passed() {
            "  verdict        : PASS — namespace-wide recall spans the caller's spaces; \
             space-scoped cannot.\n"
                .to_string()
        } else {
            format!(
                "  verdict        : FAIL — namespace-wide ({ns_hits}) did not beat space-scoped \
                 ({space_hits}); expected it to unlock the {cross_space} sibling-space answers.\n"
            )
        });
        s
    }
}

/// `hits / total` as a fraction; 0.0 when nothing was asked.
fn ratio(hits: usize, total: usize) -> f64 {
    if total == 0 {
        return 0.0;
    }
    hits as f64 / total as f64
}

/// Whether any returned memory's text contains `gold` (case-insensitive).
async fn answered(
    primary: &BrainEvalHarness,
    cue: &str,
    gold: &str,
    scope: RecallScopeWire,
) -> Result<bool, HarnessError> {
    let out = primary.recall_scoped(cue, MAX_RESULTS, scope).await?;
    let needle = gold.to_lowercase();
    Ok(out
        .memories
        .iter()
        .any(|m| m.text.to_lowercase().contains(&needle)))
}

/// Turn plain fact strings into user turns for ingest.
fn turns(facts: &[&str]) -> Vec<TurnRecord> {
    facts
        .iter()
        .map(|f| TurnRecord {
            role: "user".to_string(),
            content: (*f).to_string(),
            occurred_at_unix_nanos: None,
        })
        .collect()
}

/// Run the scenario against a live server at `endpoint`.
///
/// Returns what both scopes answered; the caller decides the exit code.
pub async fn run_namespace_wide(endpoint: SocketAddr) -> Result<NamespaceWideReport, HarnessError> {
    // One fresh namespace so the run is isolated and repeatable.
    let ns = format!("nswide_{}", &hex16(*uuid::Uuid::new_v4().as_bytes())[..12]);

    // Connect one harness per facet (each its own space in the SAME namespace)
    // and ingest that facet's facts. The first facet's connection is the
    // "primary" we recall from — a real client that happens to be bound to the
    // work space but wants to remember across everything it owns.
    let mut harnesses: Vec<BrainEvalHarness> = Vec::with_capacity(FACETS.len());
    let mut facets: Vec<FacetIngest> = Vec::with_capacity(FACETS.len());
    for facet in FACETS {
        let space_id = *uuid::Uuid::new_v4().as_bytes();
        let h = BrainEvalHarness::connect_in_namespace(endpoint, space_id, ns.clone()).await?;
        let ing = h.ingest(&turns(facet.facts)).await?;
        facets.push(FacetIngest {
            label: facet.label,
            space: hex16(space_id)[..12].to_string(),
            stored: ing.stored_ids.len(),
        });
        harnesses.push(h);
    }
    let primary = &harnesses[PRIMARY_FACET];

    // Let the async lexical/HNSW indexers settle across every space before
    // measuring — otherwise a namespace-wide MISS could be an indexing race
    // rather than a real gap. Poll a sibling-space fact namespace-wide until it
    // surfaces (or a deadline), so a later baseline MISS is genuinely a scope
    // miss, not lag.
    let settle_q = QUESTIONS
        .iter()
        .find(|q| q.facet != PRIMARY_FACET)
        .expect("a sibling-facet question exists");
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut settled = false;
    while Instant::now() < deadline {
        if answered(
            primary,
            settle_q.cue,
            settle_q.gold,
            RecallScopeWire::Namespace,
        )
        .await?
        {
            settled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }

    // Measure both scopes for every question from the primary connection.
    let mut questions: Vec<ScopeComparison> = Vec::with_capacity(QUESTIONS.len());
    for q in QUESTIONS {
        let space_hit = answered(primary, q.cue, q.gold, RecallScopeWire::Space).await?;
        let namespace_hit = answered(primary, q.cue, q.gold, RecallScopeWire::Namespace).await?;
        let (facet, sibling_space) = answer_location(q);
        questions.push(ScopeComparison {
            cue: q.cue,
            facet,
            sibling_space,
            space_hit,
            namespace_hit,
        });
    }

    Ok(NamespaceWideReport {
        namespace: ns,
        facets,
        settled,
        questions,
    })
}

fn mark(ok: bool) -> &'static str {
    if ok {
        "hit"
    } else {
        "MISS"
    }
}

fn truncate(s: &str, n: usize) -> String {
    if s.len() <= n {
        s.to_string()
    } else {
        format!("{}…", &s[..n - 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(
        facet: &'static str,
        sibling: bool,
        space_hit: bool,
        namespace_hit: bool,
    ) -> ScopeComparison {
        ScopeComparison {
            cue: "Who is my manager?",
            facet,
            sibling_space: sibling,
            space_hit,
            namespace_hit,
        }
    }

    fn report(settled: bool, questions: Vec<ScopeComparison>) -> NamespaceWideReport {
        NamespaceWideReport {
            namespace: "nswide_0123456789ab".to_string(),
            facets: vec![FacetIngest {
                label: "work",
                space: "0123456789ab".to_string(),
                stored: 3,
            }],
            settled,
            questions,
        }
    }

    #[test]
    fn tallies_count_each_scope_independently() {
        let r = report(
            true,
            vec![
                q("work", false, true, true),
                q("home", true, false, true),
                q("health", true, false, false),
            ],
        );
        assert_eq!(r.total(), 3);
        assert_eq!(r.space_hits(), 1);
        assert_eq!(r.namespace_hits(), 2);
        assert_eq!(r.cross_space(), 2);
    }

    #[test]
    fn pass_requires_namespace_wide_to_strictly_beat_space_scoped() {
        // One sibling-space answer unlocked → the capability showed itself.
        assert!(report(
            true,
            vec![q("work", false, true, true), q("home", true, false, true)]
        )
        .passed());
        // Both scopes answered the same set → nothing was unlocked, so the
        // run proves nothing even though every question was answered.
        assert!(!report(true, vec![q("work", false, true, true)]).passed());
        // Namespace-wide answering fewer is a regression, not a pass.
        assert!(!report(true, vec![q("work", false, true, false)]).passed());
        // Nothing asked cannot pass.
        assert!(!report(true, Vec::new()).passed());
    }

    #[test]
    fn an_empty_run_reports_zero_rather_than_nan() {
        let r = report(true, Vec::new());
        let text = r.to_text();
        assert!(text.contains("space-scoped   : 0/0  (0%)"), "{text}");
        assert!(text.contains("improvement    : +0 pts"), "{text}");
        assert!(!text.contains("NaN"), "{text}");
    }

    #[test]
    fn to_text_carries_the_counts_the_ingest_and_the_verdict() {
        let r = report(
            true,
            vec![
                q("work", false, true, true),
                q("home", true, false, true),
                q("travel", true, false, true),
            ],
        );
        let text = r.to_text();
        assert!(text.contains("namespace : nswide_0123456789ab"), "{text}");
        assert!(text.contains("facets    : 1 spaces"), "{text}");
        assert!(text.contains("questions : 3"), "{text}");
        assert!(
            text.contains("ingested facet 'work' (3 facts) into space 0123456789ab"),
            "{text}"
        );
        assert!(text.contains("space-scoped   : 1/3  (33%)"), "{text}");
        assert!(text.contains("namespace-wide : 3/3  (100%)"), "{text}");
        assert!(
            text.contains("improvement    : +67 pts   (2 of 3 answers live in a sibling space)"),
            "{text}"
        );
        assert!(text.contains("verdict        : PASS"), "{text}");
        // The per-question table marks each scope's outcome.
        assert!(text.contains("hit"), "{text}");
        assert!(text.contains("MISS"), "{text}");
        // A settled run says nothing about settling.
        assert!(!text.contains("warning:"), "{text}");
    }

    #[test]
    fn to_text_names_the_shortfall_when_the_capability_did_not_show() {
        let r = report(
            true,
            vec![q("work", false, true, true), q("home", true, false, false)],
        );
        let text = r.to_text();
        assert!(text.contains("verdict        : FAIL"), "{text}");
        assert!(
            text.contains("namespace-wide (1) did not beat space-scoped (1)"),
            "{text}"
        );
        assert!(
            text.contains("expected it to unlock the 1 sibling-space answers"),
            "{text}"
        );
    }

    #[test]
    fn to_text_flags_a_run_that_never_settled() {
        let text = report(false, vec![q("work", false, true, true)]).to_text();
        assert!(
            text.contains(
                "warning: sibling-space fact never surfaced namespace-wide within the settle window"
            ),
            "{text}"
        );
        assert!(
            text.contains("results may understate namespace-wide accuracy"),
            "{text}"
        );
    }

    /// The scenario tables are consts the live run indexes directly: every
    /// question names a facet by index, and the settle probe requires at
    /// least one question whose answer is in a sibling space.
    #[test]
    fn every_question_names_a_real_facet_and_a_sibling_one_exists() {
        assert!(!FACETS.is_empty());
        assert!(!QUESTIONS.is_empty());
        for q in QUESTIONS {
            assert!(
                q.facet < FACETS.len(),
                "question {:?} names facet {} of {}",
                q.cue,
                q.facet,
                FACETS.len()
            );
            // The gold phrase must appear in the facet's own facts, or
            // retrieval containment can never be satisfied.
            let gold = q.gold.to_lowercase();
            assert!(
                FACETS[q.facet]
                    .facts
                    .iter()
                    .any(|f| f.to_lowercase().contains(&gold)),
                "gold {:?} is in no fact of facet '{}'",
                q.gold,
                FACETS[q.facet].label
            );
        }
        assert!(
            QUESTIONS.iter().any(|q| q.facet != PRIMARY_FACET),
            "the settle probe expects a sibling-facet question"
        );
    }

    /// `sibling_space` is the claim "space-scoped recall cannot reach this
    /// answer". Checked against the fact tables rather than against the facet
    /// arithmetic that sets it: a question is cross-space exactly when the
    /// primary facet's own facts do not carry its gold phrase.
    #[test]
    fn a_question_is_cross_space_exactly_when_the_primary_facet_cannot_answer_it() {
        let mut cross = 0;
        for q in QUESTIONS {
            let (label, sibling_space) = answer_location(q);
            let gold = q.gold.to_lowercase();
            let primary_carries_it = FACETS[PRIMARY_FACET]
                .facts
                .iter()
                .any(|f| f.to_lowercase().contains(&gold));
            assert_eq!(
                sibling_space, !primary_carries_it,
                "question {:?} is in facet '{label}'; primary carries its gold: \
                 {primary_carries_it}",
                q.cue
            );
            cross += usize::from(sibling_space);
        }
        // The scenario only measures something if some answers are out of
        // the primary space's reach, and some are inside it.
        assert!(
            cross > 0,
            "no question is answerable only from a sibling space"
        );
        assert!(
            cross < QUESTIONS.len(),
            "no question is answerable from the primary space"
        );
    }

    /// The primary connection's own comment says it is bound to the work
    /// space. `PRIMARY_FACET` picking any other facet would still measure the
    /// same effect, so only this pins the described scenario to the code.
    #[test]
    fn the_primary_facet_is_the_work_space_the_scenario_describes() {
        assert_eq!(FACETS[PRIMARY_FACET].label, "work");
    }

    #[test]
    fn answer_location_names_the_facet_that_holds_the_answer() {
        for q in QUESTIONS {
            let (label, _) = answer_location(q);
            assert_eq!(label, FACETS[q.facet].label, "question {:?}", q.cue);
        }
    }

    #[test]
    fn truncate_keeps_short_cues_and_marks_a_cut_one() {
        assert_eq!(truncate("short", 40), "short");
        let long = "x".repeat(50);
        let cut = truncate(&long, 40);
        assert!(cut.ends_with('…'), "{cut}");
        assert_eq!(cut.chars().count(), 40);
    }
}
