//! Evaluator-owned replay of published typed reads.

use std::fmt::{self, Write};
use std::io;
use std::time::Instant;

use brain_db_sdk::wire::types::{
    CheckedAnswerWire, CheckedValueWire, ClaimValueWire, StatementObjectWire, StatementValueWire,
};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncRead, AsyncReadExt};

use crate::client::harness::RecallOutcome;

#[derive(Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct Domain {
    namespace: String,
    space: uuid::Uuid,
    generation: uuid::Uuid,
    record: Option<Stamp>,
    valid: Option<String>,
}

impl Domain {
    fn validate(&self) -> bool {
        row_id(&self.namespace)
            && !self.space.is_nil()
            && !self.generation.is_nil()
            && self
                .record
                .as_ref()
                .is_none_or(|stamp| stamp.order().is_some())
            && self
                .valid
                .as_ref()
                .is_none_or(|at| at.parse::<u64>().is_ok())
    }
}

#[derive(Debug, Deserialize, PartialEq, Serialize)]
struct Stamp(String, String, u32);

impl Stamp {
    fn order(&self) -> Option<(u64, u64, u32)> {
        Some((self.0.parse().ok()?, self.1.parse().ok()?, self.2))
    }
}

fn row_id(value: &str) -> bool {
    value.len() == 2 * size_of::<u128>() && hex_string(value)
}

#[derive(Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Atom {
    Null {
        r#type: String,
    },
    Bool {
        value: bool,
    },
    Integer {
        value: String,
    },
    Unsigned {
        value: String,
    },
    Float {
        value: String,
    },
    Text {
        value: String,
    },
    Bytes {
        value: String,
    },
    Identity {
        r#type: String,
        value: String,
    },
    Time {
        axis: String,
        value: String,
    },
    Interval {
        axis: String,
        value: [Option<String>; 2],
    },
    MissingTime {
        axis: String,
        form: String,
    },
}

impl Atom {
    fn validate(&self) -> bool {
        match self {
            Self::Integer { value } => value.parse::<i128>().is_ok(),
            Self::Unsigned { value } => value.parse::<u128>().is_ok(),
            Self::Float { value } => {
                value.len() == 2 * size_of::<u64>()
                    && u64::from_str_radix(value, 16)
                        .is_ok_and(|bits| f64::from_bits(bits).is_finite())
            }
            Self::Bytes { value } => hex_string(value),
            Self::Identity { r#type, value } => {
                !r#type.is_empty() && !value.is_empty() && hex_string(value)
            }
            Self::Time { axis, value } => !axis.is_empty() && value.parse::<i128>().is_ok(),
            Self::Interval { axis, value } => {
                !axis.is_empty()
                    && value
                        .iter()
                        .flatten()
                        .all(|bound| bound.parse::<i128>().is_ok())
                    && value[0]
                        .as_ref()
                        .zip(value[1].as_ref())
                        .is_none_or(|(start, end)| {
                            start.parse::<i128>().unwrap() <= end.parse::<i128>().unwrap()
                        })
            }
            Self::MissingTime { axis, form } => !axis.is_empty() && !form.is_empty(),
            Self::Null { r#type } => !r#type.is_empty(),
            Self::Bool { .. } | Self::Text { .. } => true,
        }
    }
}

fn hex_string(value: &str) -> bool {
    value.len().is_multiple_of(2) && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

impl fmt::Display for Atom {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Null { .. } => out.write_str("null"),
            Self::Bool { value } => write!(out, "{value}"),
            Self::Integer { value } | Self::Unsigned { value } | Self::Text { value } => {
                out.write_str(value)
            }
            Self::Float { value } => {
                let bits = u64::from_str_radix(value, 16).expect("checked finite float");
                write!(out, "{}", f64::from_bits(bits))
            }
            Self::Bytes { value } => write!(out, "0x{value}"),
            Self::Identity { r#type, value } => {
                write!(out, "{type_name}:{value}", type_name = r#type)
            }
            Self::Time { axis, value } => write!(out, "{axis} {value}"),
            Self::Interval {
                axis,
                value: [start, end],
            } => {
                write!(
                    out,
                    "{axis} [{}, {})",
                    start.as_deref().unwrap_or(""),
                    end.as_deref().unwrap_or("")
                )
            }
            Self::MissingTime { axis, form } => write!(out, "{axis} {form} unavailable"),
        }
    }
}

type Record = Vec<Atom>;

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Value {
    Single { records: Vec<Record> },
    Set { records: Vec<Record> },
    Aggregate { records: Vec<Record> },
    Exists { value: bool },
}

impl Value {
    fn validate(&self, published: usize) -> bool {
        match self {
            Self::Single { records } => {
                published > 0 && records.len() == 1 && valid_records(records)
            }
            Self::Set { records } => records.len() <= published && valid_records(records),
            Self::Aggregate { records } => valid_records(records),
            Self::Exists { value } => *value == (published > 0),
        }
    }

    fn render(&self) -> String {
        match self {
            Self::Exists { value } => value.to_string(),
            Self::Single { records } if records[0].len() == 1 => records[0][0].to_string(),
            Self::Single { records } => render_records(records),
            Self::Set { records } | Self::Aggregate { records } if records.is_empty() => {
                "[]".into()
            }
            Self::Set { records } | Self::Aggregate { records } => render_records(records),
        }
    }
}

fn valid_records(records: &[Record]) -> bool {
    let Some(first) = records.first() else {
        return true;
    };
    !first.is_empty()
        && records
            .iter()
            .all(|record| record.len() == first.len() && record.iter().all(Atom::validate))
}

fn render_records(records: &[Record]) -> String {
    let mut rendered = String::new();
    for (index, record) in records.iter().enumerate() {
        if index > 0 {
            rendered.push('\n');
        }
        for (index, atom) in record.iter().enumerate() {
            if index > 0 {
                rendered.push_str(" · ");
            }
            write!(rendered, "{atom}").expect("writing to String");
        }
    }
    rendered
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Role {
    role: String,
    value: Atom,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Occurrence {
    id: u32,
    roles: Vec<Role>,
    witnesses: Vec<Witness>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Witness {
    claim: String,
    claim_record: Stamp,
    source: Option<String>,
    source_record: Option<Stamp>,
    predicate: Option<u32>,
    polarity: Option<String>,
    modality: Option<String>,
    valid: Option<[Option<u64>; 2]>,
    event_at: Option<String>,
    said_at: Option<String>,
    span: Option<[u32; 2]>,
}

impl Witness {
    fn validate(&self, domain: &Domain) -> bool {
        let Some(cutoff) = domain.record.as_ref().and_then(Stamp::order) else {
            return false;
        };
        row_id(&self.claim)
            && self
                .claim_record
                .order()
                .is_some_and(|record| record <= cutoff)
            && match (&self.source, &self.source_record) {
                (None, None) => self.span.is_none(),
                (Some(id), Some(record)) => {
                    row_id(id)
                        && record.order().is_some_and(|record| record <= cutoff)
                        && self.span.is_none_or(|[start, end]| start <= end)
                }
                _ => false,
            }
            && self.valid.is_none_or(|range| match range {
                [Some(start), Some(end)] => start <= end,
                _ => true,
            })
            && self
                .event_at
                .as_ref()
                .is_none_or(|at| at.parse::<u64>().is_ok())
            && self
                .said_at
                .as_ref()
                .is_none_or(|at| at.parse::<i64>().is_ok())
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Proof {
    key: usize,
    branch: u32,
    record: Record,
    occurrences: Vec<Occurrence>,
}

impl Proof {
    fn validate(&self, domain: &Domain) -> bool {
        self.record.iter().all(Atom::validate)
            && self
                .occurrences
                .windows(2)
                .all(|pair| pair[0].id < pair[1].id)
            && self.occurrences.iter().all(|occurrence| {
                !occurrence.witnesses.is_empty()
                    && occurrence
                        .witnesses
                        .iter()
                        .all(|witness| witness.validate(domain))
                    && occurrence
                        .roles
                        .iter()
                        .all(|role| !role.role.is_empty() && role.value.validate())
            })
    }
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Status {
    Pending,
    Complete { value: Value },
    SupportedAbstention { reason: String },
    Ambiguous { reason: String },
    Insufficient { reason: String },
    Expired { reason: String },
    Failed { reason: String },
}

#[derive(Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "kebab-case")]
enum Schema {
    TypedRecall,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Page {
    binding: String,
    domain: Domain,
    ordinal: usize,
    pending_bundles: usize,
    proofs: Vec<Proof>,
    status: Status,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    schema: Schema,
    binding: String,
    domain: Domain,
    pages: Vec<Page>,
    passages: Vec<serde_json::Value>,
}

/// A typed replay failure before a published result can be graded.
#[derive(Debug, thiserror::Error)]
pub enum ReplayError {
    /// The caller's absolute deadline elapsed while receiving or checking publication.
    #[error("typed recall replay timed out")]
    Deadline,
    /// The serialized handoff exceeded the admitted bytes.
    #[error("typed recall exceeded the caller's byte grant")]
    ByteGrant,
    /// The fixture input could not be read to completion.
    #[error("typed recall fixture read failed: {0}")]
    Transport(#[from] io::Error),
    /// The bytes did not conform to the typed handoff schema.
    #[error("malformed or unsupported typed recall fixture: {0}")]
    Malformed(#[from] serde_json::Error),
    /// A page referred to a different binding or pinned domain.
    #[error("typed recall page changed the binding or read domain")]
    Domain,
    /// The mandatory prefix ended before its terminal page.
    #[error("typed recall is missing a mandatory page")]
    MissingPage,
    /// Page order, bundle order or the remaining count did not agree.
    #[error("typed recall pages did not preserve the mandatory key sequence")]
    MandatorySequence,
    /// A terminal status could not be admitted with the supplied evidence.
    #[error("typed recall terminal disposition and evidence disagree")]
    Disposition,
    /// The validator did not return a result.
    #[error("typed recall fixture validation failed: {0}")]
    ValidationTask(#[from] tokio::task::JoinError),
}

/// A validated evaluator result with its complete publication evidence.
#[derive(Debug, Serialize)]
pub struct TypedAnswer {
    #[serde(flatten)]
    evidence: TypedEvidence,
    rendered: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum TypedEvidence {
    #[serde(rename = "fixture")]
    Replay(Box<Fixture>),
    Denial(crate::client::harness::PublishedDenial),
    Checked(Box<CheckedAnswerWire>),
}

impl TypedAnswer {
    /// Render an abstention from the native response's delivered denial.
    pub fn from_denial(denial: crate::client::harness::PublishedDenial) -> Self {
        Self {
            evidence: TypedEvidence::Denial(denial),
            rendered: Some(super::DONT_KNOW.to_owned()),
        }
    }

    /// Deterministically render a verified native checked projection.
    pub fn from_checked(outcome: &RecallOutcome) -> Option<Self> {
        let answer = outcome.verified_checked_answer()?;
        let rendered = match answer {
            CheckedAnswerWire::Value { row } => checked_value(&row.value),
            CheckedAnswerWire::List { rows } => rows
                .iter()
                .map(|row| checked_value(&row.value))
                .collect::<Vec<_>>()
                .join("\n"),
            CheckedAnswerWire::Count { count, .. } => count.to_string(),
            CheckedAnswerWire::Absent => super::DONT_KNOW.into(),
            CheckedAnswerWire::Ambiguous | CheckedAnswerWire::Incomplete { .. } => return None,
        };
        Some(Self {
            evidence: TypedEvidence::Checked(Box::new(answer.clone())),
            rendered: Some(rendered),
        })
    }

    /// Read a bounded offline handoff under the caller's absolute deadline.
    pub async fn replay(
        reader: impl AsyncRead + Unpin,
        deadline: Instant,
        bytes: usize,
    ) -> Result<Self, ReplayError> {
        let deadline = tokio::time::Instant::from_std(deadline);
        tokio::time::timeout_at(deadline, async {
            let mut input = Vec::new();
            reader
                .take((bytes as u64).saturating_add(1))
                .read_to_end(&mut input)
                .await?;
            if input.len() > bytes {
                return Err(ReplayError::ByteGrant);
            }
            tokio::task::spawn_blocking(move || Self::decode(&input, deadline.into_std())).await?
        })
        .await
        .map_err(|_| ReplayError::Deadline)?
    }

    fn decode(input: &[u8], deadline: Instant) -> Result<Self, ReplayError> {
        let fixture: Fixture = serde_json::from_slice(input)?;
        if fixture.binding.trim().is_empty() || !fixture.domain.validate() {
            return Err(ReplayError::Domain);
        }
        let mut next_key = 0;
        let mut pending = None;
        for (ordinal, page) in fixture.pages.iter().enumerate() {
            if Instant::now() >= deadline {
                return Err(ReplayError::Deadline);
            }
            if page.binding != fixture.binding || page.domain != fixture.domain {
                return Err(ReplayError::Domain);
            }
            if page.ordinal > ordinal {
                return Err(ReplayError::MissingPage);
            }
            if page.ordinal != ordinal
                || page.proofs.iter().enumerate().any(|(offset, proof)| {
                    proof.key != next_key + offset || !proof.validate(&fixture.domain)
                })
            {
                return Err(ReplayError::MandatorySequence);
            }
            let remaining = page
                .proofs
                .len()
                .checked_add(page.pending_bundles)
                .ok_or(ReplayError::MandatorySequence)?;
            let can_publish = matches!(
                page.status,
                Status::Pending | Status::Complete { .. } | Status::SupportedAbstention { .. }
            );
            if pending.is_some_and(|previous| {
                remaining > previous || can_publish && remaining != previous
            }) {
                return Err(ReplayError::MandatorySequence);
            }
            next_key += page.proofs.len();
            pending = Some(page.pending_bundles);

            match &page.status {
                Status::Pending if page.pending_bundles > 0 && !page.proofs.is_empty() => continue,
                Status::Pending => return Err(ReplayError::MandatorySequence),
                _ if ordinal + 1 != fixture.pages.len() => {
                    return Err(ReplayError::MandatorySequence)
                }
                _ => {}
            }
            let rendered = match &page.status {
                Status::Complete { value }
                    if page.pending_bundles == 0 && value.validate(next_key) =>
                {
                    Some(value.render())
                }
                Status::SupportedAbstention { reason }
                    if page.pending_bundles == 0
                        && !reason.trim().is_empty()
                        && if reason == "scoped_absence" {
                            next_key == 0
                        } else {
                            next_key > 0
                        } =>
                {
                    Some(format!("I don't know. {reason}"))
                }
                Status::Ambiguous { reason }
                | Status::Insufficient { reason }
                | Status::Expired { reason }
                | Status::Failed { reason }
                    if !reason.trim().is_empty() =>
                {
                    None
                }
                _ => return Err(ReplayError::Disposition),
            };
            if Instant::now() >= deadline {
                return Err(ReplayError::Deadline);
            }
            return Ok(Self {
                evidence: TypedEvidence::Replay(Box::new(fixture)),
                rendered,
            });
        }
        Err(ReplayError::MissingPage)
    }

    /// Mandatory proof bundles in publication order, including their role and time links.
    pub fn evidence(&self) -> impl Iterator<Item = String> + '_ {
        let (pages, denials, checked) = match &self.evidence {
            TypedEvidence::Replay(fixture) => (fixture.pages.as_slice(), &[][..], None),
            TypedEvidence::Denial(denial) => (&[][..], denial.claims(), None),
            TypedEvidence::Checked(answer) => (&[][..], &[][..], Some(answer)),
        };
        pages
            .iter()
            .flat_map(|page| &page.proofs)
            .map(|proof| serde_json::to_string(proof).expect("serializing validated proof data"))
            .chain(denials.iter().map(|claim| {
                serde_json::to_string(claim).expect("serializing admitted premise evidence")
            }))
            .chain(checked.into_iter().map(|answer| {
                serde_json::to_string(answer).expect("serializing admitted checked evidence")
            }))
    }

    /// Deterministic answer or supported abstention, when the outcome authorizes one.
    pub fn answer(&self) -> Option<&str> {
        self.rendered.as_deref()
    }
}

fn checked_value(value: &CheckedValueWire) -> String {
    match value {
        CheckedValueWire::Boolean { value } => if *value { "Yes" } else { "No" }.into(),
        CheckedValueWire::Claim { value } => match value {
            ClaimValueWire::Entity { entity, .. } => entity
                .name
                .clone()
                .unwrap_or_else(|| uuid::Uuid::from_bytes(entity.id).to_string()),
            ClaimValueWire::Literal { text } => text.clone(),
            ClaimValueWire::Quantity { value, high, unit } => {
                let mut rendered = value.clone();
                if let Some(high) = high {
                    write!(rendered, "–{high}").expect("writing to String");
                }
                if let Some(unit) = unit {
                    write!(rendered, " {unit}").expect("writing to String");
                }
                rendered
            }
            ClaimValueWire::Time { stated } => stated.clone(),
        },
        CheckedValueWire::Statement { value } => match value {
            StatementObjectWire::EntityRef(id) | StatementObjectWire::StatementRef(id) => {
                uuid::Uuid::from_bytes(*id).to_string()
            }
            StatementObjectWire::MemoryRef(id) => u128::from_be_bytes(*id).to_string(),
            StatementObjectWire::Value(value) => match value {
                StatementValueWire::Text(text) => text.clone(),
                StatementValueWire::Integer(value) => value.to_string(),
                StatementValueWire::Float(value) => value.to_string(),
                StatementValueWire::Bool(value) => if *value { "Yes" } else { "No" }.into(),
                StatementValueWire::UnixNanos(value) => format!("{value} ns since Unix epoch"),
                StatementValueWire::Time(value) => value.as_str().to_owned(),
                StatementValueWire::Blob(bytes) => {
                    let mut rendered = String::with_capacity(bytes.len().saturating_mul(2) + 2);
                    rendered.push_str("0x");
                    for byte in bytes {
                        write!(rendered, "{byte:02x}").expect("writing to String");
                    }
                    rendered
                }
            },
        },
    }
}
