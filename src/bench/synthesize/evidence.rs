//! Structured recall evidence as text: a hit's claims and a frame's facets,
//! rendered the same way for the reader, the heuristic answer, the probes and
//! the run report.
//!
//! A claim renders as `holder · relation · value`, followed in brackets by
//! every qualifier that makes it other than a plain, current affirmation:
//! denied, its modality, its currency, a one-value-at-a-time relation and the
//! date it happened. A facet renders as a header naming its holder, key and
//! member count, then one line per listed member with its dated occurrences.

use std::fmt::Write as _;

use brain_db_sdk::wire::types::{
    ClaimCurrencyWire, ClaimValueWire, EntityRefWire, FacetKeyKindWire, FacetView, HitClaim,
    Modality, Polarity, PropertyCardinalityWire, RelationClassWire,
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

/// Every facet, each as its header line and one line per listed member,
/// every line prefixed by `indent`.
#[must_use]
pub fn facet_block(facets: &[FacetView], indent: &str) -> String {
    let mut out = String::new();
    for facet in facets {
        write_facet(&mut out, facet, indent);
    }
    out
}

fn write_facet(out: &mut String, facet: &FacetView, indent: &str) {
    let key = facet.key();
    let key_text = match key.kind {
        FacetKeyKindWire::Relation => key.label.clone(),
        FacetKeyKindWire::Class => format!("class {}", key.label),
        FacetKeyKindWire::Holds => "holds".to_owned(),
    };
    let members = facet.members();
    write!(
        out,
        "{indent}[facet] {} · {key_text} — {} member{}",
        entity_name(facet.holder()),
        facet.total(),
        if facet.total() == 1 { "" } else { "s" }
    )
    .expect("writing to String");
    if facet.truncated() {
        write!(out, ", {} listed (truncated)", members.len()).expect("writing to String");
    }
    out.push('\n');
    for member in members {
        let claim = &member.claim;
        write!(out, "{indent}  - ").expect("writing to String");
        if key.kind != FacetKeyKindWire::Relation {
            write!(out, "{} · ", claim.relation.label).expect("writing to String");
        }
        out.push_str(&value_text(&claim.value));
        write_qualifiers(out, claim, false);
        for (index, occurrence) in member.occurrences.iter().enumerate() {
            out.push_str(if index == 0 { " — " } else { "; " });
            let day = occurrence.at_unix_nanos.map(day);
            let quote = occurrence.quote.as_str().trim();
            match (day, quote.is_empty()) {
                (Some(day), true) => out.push_str(&day),
                (Some(day), false) => write!(out, "{day} \"{quote}\"").expect("writing to String"),
                (None, false) => write!(out, "\"{quote}\"").expect("writing to String"),
                (None, true) => out.push_str("undated"),
            }
        }
        out.push('\n');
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

/// Claim and facet fixtures shared with the reader prompt and run report tests.
#[cfg(test)]
pub mod tests {
    use brain_db_sdk::wire::types::{
        Capped, ClaimKindWire, ClaimRelationWire, ClaimSourceWire, ClaimSources, FacetKeyWire,
        FacetMemberWire, FacetOccurrenceWire, OccurrenceQuote,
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

    fn member(value: &str, days: &[u64]) -> FacetMemberWire {
        FacetMemberWire {
            claim: claim("Ana", "adopted", literal(value)),
            occurrences: Capped::new(
                days.iter()
                    .map(|day| FacetOccurrenceWire {
                        memory_id: 1,
                        session_ordinal: None,
                        at_unix_nanos: Some(MAY_7_2023 + day * NANOS_PER_DAY),
                        quote: OccurrenceQuote::new(format!("{value} came home")).unwrap(),
                    })
                    .collect(),
            )
            .unwrap(),
        }
    }

    /// Ana's pets under the `pet` class: the listed members, each adopted on
    /// the given days after 2023-05-07, of `total` members.
    pub fn pets_facet(members: &[(&str, Vec<u64>)], total: u32, truncated: bool) -> FacetView {
        FacetView::new(
            entity("Ana"),
            FacetKeyWire {
                label: "pet".into(),
                kind: FacetKeyKindWire::Class,
            },
            Capped::new(
                members
                    .iter()
                    .map(|(value, days)| member(value, days))
                    .collect(),
            )
            .unwrap(),
            total,
            truncated,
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

    /// An occurrence whose citing memory states no time shows its quote
    /// without a day; a day is never invented for it.
    #[test]
    fn an_undated_facet_occurrence_shows_its_quote_without_a_day() {
        let facet = FacetView::new(
            entity("Ana"),
            FacetKeyWire {
                label: "pet".into(),
                kind: FacetKeyKindWire::Class,
            },
            Capped::new(vec![FacetMemberWire {
                claim: claim("Ana", "adopted", literal("Rex")),
                occurrences: Capped::new(vec![
                    FacetOccurrenceWire {
                        memory_id: 1,
                        session_ordinal: None,
                        at_unix_nanos: None,
                        quote: OccurrenceQuote::new("Rex came home".into()).unwrap(),
                    },
                    FacetOccurrenceWire {
                        memory_id: 2,
                        session_ordinal: None,
                        at_unix_nanos: Some(MAY_7_2023),
                        quote: OccurrenceQuote::new(String::new()).unwrap(),
                    },
                ])
                .unwrap(),
            }])
            .unwrap(),
            1,
            false,
        )
        .unwrap();
        assert_eq!(
            facet_block(&[facet], ""),
            "[facet] Ana · class pet — 1 member\n\
             \x20 - adopted · Rex — \"Rex came home\"; 2023-05-07\n"
        );
    }

    #[test]
    fn a_facet_lists_each_member_with_its_dated_occurrences() {
        let facet = pets_facet(&[("Rex", vec![0, 31]), ("Bella", vec![])], 2, false);
        assert_eq!(
            facet_block(&[facet], "   "),
            "   [facet] Ana · class pet — 2 members\n\
             \x20    - adopted · Rex — 2023-05-07 \"Rex came home\"; 2023-06-07 \"Rex came home\"\n\
             \x20    - adopted · Bella\n"
        );
    }

    #[test]
    fn a_truncated_facet_states_its_total_and_how_many_it_lists() {
        let facet = pets_facet(&[("Rex", vec![0])], 5, true);
        let block = facet_block(&[facet], "");
        assert!(
            block.starts_with("[facet] Ana · class pet — 5 members, 1 listed (truncated)\n"),
            "{block}"
        );
    }
}
