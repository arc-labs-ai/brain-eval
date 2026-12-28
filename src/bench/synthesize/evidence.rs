//! Structured recall evidence as text: a hit's claims and a frame's sets and paths,
//! rendered the same way for the reader, the heuristic answer, the probes and
//! the run report.
//!
//! A claim renders as `holder · relation · value`, followed in brackets by
//! every qualifier that makes it other than a plain, current affirmation:
//! denied, its modality, its currency, a one-value-at-a-time relation and the
//! date it happened. A set renders as a header naming its holder, the spans
//! its cue bound and its member count, then one line per listed member with
//! its relation, dated occurrences and where its words can be read.

use std::fmt::Write as _;

use brain_db_sdk::wire::types::{
    ClaimCurrencyWire, ClaimValueWire, EntityRefWire, HitClaim, MemberEvidenceWire, MemberRoleWire,
    MemoryResult, Modality, PathCompletionWire, PathDirectionWire, PathStopWire, PathView,
    Polarity, PropertyCardinalityWire, RelationClassWire, SetMemberWire, SetReadingKindWire,
    SetReadingWire, SetSpanWire, SetTruncationWire, SetView,
};

use super::civil_date;

const NANOS_PER_DAY: u64 = 86_400 * 1_000_000_000;

/// One claim as `holder · relation · value [qualifiers]`.
#[must_use]
pub fn claim_line(claim: &HitClaim) -> String {
    let mut line = format!(
        "{} · {} · {}",
        holder_name(claim),
        claim.relation.label,
        value_text(&claim.value)
    );
    write_qualifiers(&mut line, claim, true);
    line
}

/// Every set, each as its header line and one line per listed member,
/// every line prefixed by `indent`.
#[must_use]
pub fn set_block(sets: &[SetView], indent: &str) -> String {
    let mut out = String::new();
    for set in sets {
        write_set(&mut out, set, indent, None);
    }
    out
}

/// Render reader sets in a stable order with references to displayed memories.
pub fn reader_set_block(sets: &[SetView], memory_numbers: &[Option<usize>]) -> String {
    let mut blocks = Vec::with_capacity(sets.len());
    for set in sets {
        let mut block = String::new();
        write_set(&mut block, set, "   ", Some(memory_numbers));
        blocks.push(block);
    }
    blocks.sort_unstable();
    blocks.concat()
}

/// Paths in response order, keeping each cited source tied to its edge. A
/// source among `shown` is referenced by its 1-based position there, which is
/// the number the reader sees on that memory.
pub fn write_paths(out: &mut String, paths: &[PathView], shown: &[&MemoryResult]) {
    if paths.is_empty() {
        return;
    }
    out.push_str("Paths:\n");
    for (index, path) in paths.iter().enumerate() {
        let anchor = path.anchor();
        write!(
            out,
            "   [path {}] anchor {} (operand {})",
            index + 1,
            path_entity(&anchor.entity),
            anchor.operand,
        )
        .expect("writing to String");
        if anchor.ambiguous {
            out.push_str(" (ambiguous anchor)");
        }
        match path.completion() {
            PathCompletionWire::Complete => out.push_str(" · complete"),
            PathCompletionWire::Partial { reached, of, stop } => {
                let reason = match stop {
                    PathStopWire::Deadline => "deadline",
                    PathStopWire::Rows => "row budget",
                    PathStopWire::NoEdge => "no continuing edge",
                    PathStopWire::KindMismatch => "terminal class mismatch",
                };
                write!(out, " · partial {reached}/{of} ({reason})").expect("writing to String");
            }
        }
        if path.truncated_steps() != 0 {
            write!(out, " · truncated steps: {}", path.truncated_steps())
                .expect("writing to String");
        }
        out.push('\n');
        for (index, edge) in path.edges().iter().enumerate() {
            let direction = match edge.direction {
                PathDirectionWire::Forward => "forward",
                PathDirectionWire::Backward => "backward",
            };
            write!(
                out,
                "     {}. {} · {direction} {} · {}",
                index + 1,
                path_entity(&edge.from),
                path_string(&edge.relation.label),
                path_value(&edge.to),
            )
            .expect("writing to String");
            for source in edge.memories.iter() {
                write!(out, " · source {}", source.memory_id).expect("writing to String");
                if let Some(rank) = shown
                    .iter()
                    .position(|hit| hit.memory_id == source.memory_id)
                {
                    write!(out, " (memory {})", rank + 1).expect("writing to String");
                } else if let Some(rank) = shown.iter().position(|hit| {
                    hit.exchange
                        .iter()
                        .any(|turn| turn.memory_id == source.memory_id)
                }) {
                    write!(out, " (memory {} exchange)", rank + 1).expect("writing to String");
                }
                if let Some(quote) = &source.quote {
                    write!(out, " quote {}", path_string(quote.as_str()))
                        .expect("writing to String");
                }
            }
            out.push('\n');
        }
        if let Some(endpoint) = path.answer().filter(|_| !anchor.ambiguous) {
            writeln!(out, "     candidate endpoint {}", path_value(endpoint))
                .expect("writing to String");
        }
    }
}

fn path_entity(entity: &EntityRefWire) -> String {
    format!(
        "{} ({})",
        path_string(entity_name(entity)),
        uuid::Uuid::from_bytes(entity.id)
    )
}

fn path_value(value: &ClaimValueWire) -> String {
    let kind = match value {
        ClaimValueWire::Entity { entity, .. } => {
            return format!(
                "entity {} ({})",
                path_string(&value_text(value)),
                uuid::Uuid::from_bytes(entity.id)
            );
        }
        ClaimValueWire::Literal { .. } => "literal",
        ClaimValueWire::Quantity { .. } => "quantity",
        ClaimValueWire::Time { .. } => "time",
    };
    format!("{kind} {}", path_string(&value_text(value)))
}

fn path_string(value: &str) -> String {
    serde_json::to_string(value).expect("encoding a source string")
}

/// `[set] holder · spans — total members`, with how many are listed and why
/// the listing stopped when it is truncated. A deadline-truncated total is a
/// lower bound and reads `at least`.
fn write_set(
    out: &mut String,
    set: &SetView,
    indent: &str,
    memory_numbers: Option<&[Option<usize>]>,
) {
    let members = set.members();
    let spans = set
        .spans()
        .iter()
        .map(span_text)
        .collect::<Vec<_>>()
        .join(" + ");
    let bound = if set.truncation() == Some(SetTruncationWire::Deadline) {
        "at least "
    } else {
        ""
    };
    write!(
        out,
        "{indent}[set] {} · {spans} — {bound}{} member{}",
        entity_name(set.holder()),
        set.total(),
        if set.total() == 1 { "" } else { "s" }
    )
    .expect("writing to String");
    if let Some(truncation) = set.truncation() {
        let cause = match truncation {
            SetTruncationWire::Budget => "budget",
            SetTruncationWire::Deadline => "deadline",
        };
        write!(out, ", {} listed (truncated: {cause})", members.len()).expect("writing to String");
    }
    out.push('\n');
    for member in members {
        write!(out, "{indent}  - ").expect("writing to String");
        write_member(out, member, memory_numbers);
        out.push('\n');
    }
}

/// A span as its readings joined by `or`, `(relaxed)` when the read dropped
/// it, and the holder's occurrence counts under it when it has them.
fn span_text(span: &SetSpanWire) -> String {
    let mut text = span
        .readings
        .iter()
        .map(reading_text)
        .collect::<Vec<_>>()
        .join(" or ");
    if span.relaxed {
        text.push_str(" (relaxed)");
    }
    if let Some(counts) = span.occurrences {
        write!(
            text,
            " [{} occurrence{}",
            counts.occurrences,
            if counts.occurrences == 1 { "" } else { "s" }
        )
        .expect("writing to String");
        if counts.open_ended > 0 {
            write!(text, "; {} open-ended", counts.open_ended).expect("writing to String");
        }
        if counts.possibly_restated > 0 {
            write!(text, "; {} possibly restated", counts.possibly_restated)
                .expect("writing to String");
        }
        text.push(']');
    }
    text
}

fn reading_text(reading: &SetReadingWire) -> String {
    match reading.kind {
        SetReadingKindWire::Relation => reading.label.clone(),
        SetReadingKindWire::RelationOf => format!("{} of", reading.label),
        SetReadingKindWire::Class => format!("class {}", reading.label),
        SetReadingKindWire::Holds => "holds".to_owned(),
    }
}

/// A member as its relation and value; a member that is its claim's subject
/// renders the whole claim, the holder at its end. The listed occurrence
/// days follow, with the total when more occurred, then the quote telling it
/// or the hit that shows it.
fn write_member(
    out: &mut String,
    member: &SetMemberWire,
    memory_numbers: Option<&[Option<usize>]>,
) {
    let claim = member.claim();
    match member.role() {
        MemberRoleWire::Object => {
            write!(
                out,
                "{} · {}",
                claim.relation.label,
                value_text(&claim.value)
            )
            .expect("writing to String");
        }
        MemberRoleWire::Subject => {
            write!(
                out,
                "{} · {} · {}",
                holder_name(claim),
                claim.relation.label,
                value_text(&claim.value)
            )
            .expect("writing to String");
        }
    }
    write_qualifiers(out, claim, false);
    let occurrences = member.occurrences();
    for (index, occurrence) in occurrences.iter().enumerate() {
        out.push_str(if index == 0 { " — " } else { "; " });
        match occurrence.at_unix_nanos {
            Some(at) => out.push_str(&day(at)),
            None => out.push_str("undated"),
        }
    }
    let total = member.occurrence_total();
    if usize::try_from(total).is_ok_and(|total| total > occurrences.len()) {
        write!(out, " ({} of {total} occurrences)", occurrences.len()).expect("writing to String");
    }
    match member.evidence() {
        MemberEvidenceWire::Hit { rank } => {
            let number = match memory_numbers {
                Some(numbers) => numbers.get(*rank as usize).copied().flatten(),
                None => Some(*rank as usize + 1),
            };
            if let Some(number) = number {
                write!(out, " — see memory {number}").expect("writing to String");
            }
        }
        MemberEvidenceWire::Quote { text, .. } => {
            let quote = text.as_str().trim();
            if !quote.is_empty() {
                write!(out, " — \"{quote}\"").expect("writing to String");
            }
        }
    }
}

/// The holder's name, else the subject as the citing memory spells it.
fn holder_name(claim: &HitClaim) -> &str {
    claim
        .holder
        .as_ref()
        .and_then(|holder| holder.name.as_deref())
        .unwrap_or(&claim.subject_text)
}

fn entity_name(entity: &EntityRefWire) -> &str {
    entity.name.as_deref().unwrap_or("an unnamed entity")
}

fn value_text(value: &ClaimValueWire) -> String {
    match value {
        ClaimValueWire::Entity { entity, classes } => {
            let name = entity_name(entity);
            if classes.is_empty() {
                name.to_owned()
            } else {
                format!("{name} ({})", classes.join(", "))
            }
        }
        ClaimValueWire::Literal { text } => text.clone(),
        ClaimValueWire::Quantity { value, high, unit } => {
            let mut text = value.clone();
            if let Some(high) = high {
                write!(text, "–{high}").expect("writing to String");
            }
            if let Some(unit) = unit {
                write!(text, " {unit}").expect("writing to String");
            }
            text
        }
        ClaimValueWire::Time { stated } => stated.clone(),
    }
}

/// ` [q1; q2]` for every qualifier that is not plain; nothing when none is.
/// The event date is included only when `with_date`.
fn write_qualifiers(out: &mut String, claim: &HitClaim, with_date: bool) {
    let mut qualifiers: Vec<String> = Vec::new();
    if claim.polarity == Polarity::Negative {
        qualifiers.push("denied".to_owned());
    }
    if let Some(modality) = modality_word(claim.modality) {
        qualifiers.push(modality.to_owned());
    }
    if let Some(currency) = currency_word(claim.currency) {
        qualifiers.push(currency.to_owned());
    }
    if claim.relation.class == RelationClassWire::Property(PropertyCardinalityWire::One) {
        qualifiers.push("one value at a time".to_owned());
    }
    if let Some(at) = claim.event_at_unix_nanos.filter(|_| with_date) {
        qualifiers.push(format!("on {}", day(at)));
    }
    if !qualifiers.is_empty() {
        write!(out, " [{}]", qualifiers.join("; ")).expect("writing to String");
    }
}

const fn modality_word(modality: Modality) -> Option<&'static str> {
    match modality {
        Modality::Actual => None,
        Modality::Possible => Some("possible"),
        Modality::Expected => Some("expected"),
        Modality::Intended => Some("intended"),
        Modality::Scheduled => Some("scheduled"),
        Modality::Desired => Some("desired"),
        Modality::Required => Some("required"),
        Modality::Permitted => Some("permitted"),
        Modality::Counterfactual => Some("counterfactual"),
        Modality::Recommended => Some("recommended"),
        Modality::Asked => Some("asked"),
    }
}

const fn currency_word(currency: ClaimCurrencyWire) -> Option<&'static str> {
    match currency {
        ClaimCurrencyWire::Current => None,
        ClaimCurrencyWire::Ended => Some("ended"),
        ClaimCurrencyWire::Superseded => Some("superseded"),
        ClaimCurrencyWire::Contested => Some("contested"),
    }
}

/// The UTC calendar day of a Unix-nanosecond instant, `YYYY-MM-DD`.
fn day(unix_nanos: u64) -> String {
    let [year, month, day] = civil_date(i128::from(unix_nanos / NANOS_PER_DAY));
    format!("{year:04}-{month:02}-{day:02}")
}

/// Claim and set fixtures shared with the reader prompt and run report tests.
#[cfg(test)]
pub mod tests {
    use brain_db_sdk::wire::types::{
        Capped, ClaimKindWire, ClaimRelationWire, ClaimSourceWire, ClaimSources, OccurrenceQuote,
        SetOccurrenceWire, SetOccurrencesWire,
    };

    use super::*;

    /// 2023-05-07T00:00Z.
    pub const MAY_7_2023: u64 = 1_683_417_600_000_000_000;

    /// A named person entity.
    pub fn entity(name: &str) -> EntityRefWire {
        EntityRefWire {
            id: [7; 16],
            name: Some(name.to_owned()),
            kind: Some("person".to_owned()),
        }
    }

    /// An actual, current, affirmed claim of `holder` · `relation` · `value`.
    pub fn claim(holder: &str, relation: &str, value: ClaimValueWire) -> HitClaim {
        HitClaim {
            holder: Some(entity(holder)),
            subject_text: holder.to_owned(),
            relation: ClaimRelationWire {
                label: relation.to_owned(),
                class: RelationClassWire::Sense,
            },
            value,
            polarity: Polarity::Positive,
            modality: Modality::Actual,
            kind: ClaimKindWire::State,
            event_at_unix_nanos: None,
            currency: ClaimCurrencyWire::Current,
            assertion_times: None,
            sources: ClaimSources::new(
                1,
                Capped::new(vec![ClaimSourceWire {
                    memory_id: 1,
                    session_ordinal: None,
                }])
                .unwrap(),
            )
            .unwrap(),
        }
    }

    /// A literal claim value.
    pub fn literal(text: &str) -> ClaimValueWire {
        ClaimValueWire::Literal { text: text.into() }
    }

    fn occurrence(memory_id: u128, at_unix_nanos: Option<u64>) -> SetOccurrenceWire {
        SetOccurrenceWire {
            memory_id,
            session_ordinal: None,
            at_unix_nanos,
        }
    }

    /// A class span reading `label`, neither relaxed nor counting occurrences.
    fn class_span(label: &str) -> SetSpanWire {
        SetSpanWire {
            readings: vec![SetReadingWire {
                label: label.into(),
                kind: SetReadingKindWire::Class,
            }],
            relaxed: false,
            occurrences: None,
        }
    }

    /// Ana adopted `value` on the given days after 2023-05-07, each told by
    /// memory 1; quoted from memory 1 when it has a day, else shown by the
    /// first hit.
    fn member(value: &str, days: &[u64]) -> SetMemberWire {
        let occurrences: Vec<_> = days
            .iter()
            .map(|day| occurrence(1, Some(MAY_7_2023 + day * NANOS_PER_DAY)))
            .collect();
        let evidence = if occurrences.is_empty() {
            MemberEvidenceWire::Hit { rank: 0 }
        } else {
            MemberEvidenceWire::Quote {
                memory_id: 1,
                text: OccurrenceQuote::new(format!("{value} came home")).unwrap(),
            }
        };
        let total = u32::try_from(occurrences.len()).unwrap();
        SetMemberWire::new(
            claim("Ana", "adopted", literal(value)),
            MemberRoleWire::Object,
            occurrences,
            total,
            evidence,
        )
        .unwrap()
    }

    /// Ana's pets under the `pet` class: the listed members, each adopted on
    /// the given days after 2023-05-07, of `total` members; a truncated set
    /// ran out of budget.
    pub fn pets_set(members: &[(&str, Vec<u64>)], total: u32, truncated: bool) -> SetView {
        SetView::new(
            entity("Ana"),
            vec![class_span("pet")],
            members
                .iter()
                .map(|(value, days)| member(value, days))
                .collect(),
            total,
            truncated.then_some(SetTruncationWire::Budget),
        )
        .unwrap()
    }

    #[test]
    fn a_plain_claim_names_holder_relation_and_value_only() {
        let owned = claim(
            "Ana",
            "has",
            ClaimValueWire::Entity {
                entity: entity("Rex"),
                classes: Capped::new(vec!["dog".into()]).unwrap(),
            },
        );
        assert_eq!(claim_line(&owned), "Ana · has · Rex (dog)");
    }

    #[test]
    fn a_claim_without_a_resolved_holder_names_its_subject_as_written() {
        let mut said = claim("my sister", "lives in", literal("Oslo"));
        said.holder = None;
        assert_eq!(claim_line(&said), "my sister · lives in · Oslo");
    }

    #[test]
    fn every_qualifier_that_is_not_plain_is_shown() {
        let mut plan = claim(
            "Ben",
            "visit",
            ClaimValueWire::Quantity {
                value: "2".into(),
                high: Some("3".into()),
                unit: Some("weeks".into()),
            },
        );
        plan.polarity = Polarity::Negative;
        plan.modality = Modality::Intended;
        plan.currency = ClaimCurrencyWire::Superseded;
        plan.relation.class = RelationClassWire::Property(PropertyCardinalityWire::One);
        plan.event_at_unix_nanos = Some(MAY_7_2023 + 3_600_000_000_000);
        assert_eq!(
            claim_line(&plan),
            "Ben · visit · 2–3 weeks [denied; intended; superseded; one value at a time; on 2023-05-07]"
        );
    }

    /// An occurrence whose citing memory states no time reads `undated`; a
    /// day is never invented for it. A quote cut empty is left out.
    #[test]
    fn an_undated_set_occurrence_reads_undated() {
        let set = SetView::new(
            entity("Ana"),
            vec![class_span("pet")],
            vec![SetMemberWire::new(
                claim("Ana", "adopted", literal("Rex")),
                MemberRoleWire::Object,
                vec![occurrence(1, None), occurrence(2, Some(MAY_7_2023))],
                2,
                MemberEvidenceWire::Quote {
                    memory_id: 2,
                    text: OccurrenceQuote::new(String::new()).unwrap(),
                },
            )
            .unwrap()],
            1,
            None,
        )
        .unwrap();
        assert_eq!(
            set_block(&[set], ""),
            "[set] Ana · class pet — 1 member\n\
             \x20 - adopted · Rex — undated; 2023-05-07\n"
        );
    }

    #[test]
    fn a_set_lists_each_member_with_its_dated_occurrences_and_evidence() {
        let set = pets_set(&[("Rex", vec![0, 31]), ("Bella", vec![])], 2, false);
        assert_eq!(
            set_block(&[set], "   "),
            "   [set] Ana · class pet — 2 members\n\
             \x20    - adopted · Rex — 2023-05-07; 2023-06-07 — \"Rex came home\"\n\
             \x20    - adopted · Bella — see memory 1\n"
        );
    }

    #[test]
    fn reader_set_hit_references_follow_display_order() {
        let set = pets_set(&[("Bella", vec![])], 1, false);
        let reordered = reader_set_block(std::slice::from_ref(&set), &[Some(2), Some(1)]);
        assert!(reordered.contains("Bella — see memory 2"));
        let omitted = reader_set_block(&[set], &[]);
        assert!(!omitted.contains("see memory"));
    }

    #[test]
    fn a_relation_only_set_keeps_the_members_actual_relation() {
        let set = SetView::new(
            entity("holder-0"),
            vec![SetSpanWire {
                readings: vec![SetReadingWire {
                    label: "relation-0".into(),
                    kind: SetReadingKindWire::Relation,
                }],
                relaxed: true,
                occurrences: None,
            }],
            vec![SetMemberWire::new(
                claim("holder-0", "relation-1", literal("value-0")),
                MemberRoleWire::Object,
                vec![occurrence(1, Some(MAY_7_2023))],
                1,
                MemberEvidenceWire::Hit { rank: 0 },
            )
            .unwrap()],
            1,
            None,
        )
        .unwrap();
        assert_eq!(
            set_block(&[set], ""),
            "[set] holder-0 · relation-0 (relaxed) — 1 member\n\
             \x20 - relation-1 · value-0 — 2023-05-07 — see memory 1\n"
        );
    }

    #[test]
    fn a_truncated_set_states_its_total_how_many_it_lists_and_why() {
        let set = pets_set(&[("Rex", vec![0])], 5, true);
        let block = set_block(&[set], "");
        assert!(
            block.starts_with("[set] Ana · class pet — 5 members, 1 listed (truncated: budget)\n"),
            "{block}"
        );
    }

    /// A deadline leaves the total a lower bound, and the header says so.
    #[test]
    fn a_deadline_truncated_set_counts_at_least_its_total() {
        let set = SetView::new(
            entity("Ana"),
            vec![class_span("pet")],
            vec![member("Rex", &[0])],
            3,
            Some(SetTruncationWire::Deadline),
        )
        .unwrap();
        assert!(set_block(&[set], "").starts_with(
            "[set] Ana · class pet — at least 3 members, 1 listed (truncated: deadline)\n"
        ));
    }

    /// Every span renders with its readings, a relaxed span says so, and an
    /// event span carries the holder's occurrence counts. A member that is
    /// its claim's subject renders the whole claim, and a member with more
    /// occurrences than listed states how many it has.
    #[test]
    fn spans_readings_roles_and_occurrence_totals_render() {
        let mut met = class_span("friend");
        met.readings.push(SetReadingWire {
            label: "met".into(),
            kind: SetReadingKindWire::RelationOf,
        });
        let mut hiked = class_span("hike");
        hiked.readings[0].kind = SetReadingKindWire::Relation;
        hiked.relaxed = true;
        hiked.occurrences = Some(SetOccurrencesWire {
            occurrences: 4,
            open_ended: 1,
            possibly_restated: 2,
        });
        let ben = SetMemberWire::new(
            claim(
                "Ben",
                "met",
                ClaimValueWire::Entity {
                    entity: entity("Ana"),
                    classes: Capped::default(),
                },
            ),
            MemberRoleWire::Subject,
            vec![occurrence(3, Some(MAY_7_2023))],
            3,
            MemberEvidenceWire::Hit { rank: 1 },
        )
        .unwrap();
        let set = SetView::new(entity("Ana"), vec![met, hiked], vec![ben], 1, None).unwrap();
        assert_eq!(
            set_block(&[set], ""),
            "[set] Ana · class friend or met of + hike (relaxed) \
             [4 occurrences; 1 open-ended; 2 possibly restated] — 1 member\n\
             \x20 - Ben · met · Ana — 2023-05-07 (1 of 3 occurrences) — see memory 2\n"
        );
    }
}
