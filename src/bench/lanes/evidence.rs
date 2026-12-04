//! Parsing of LoCoMo evidence references.

use std::fmt;

/// A LoCoMo conversation-turn reference, as its `evidence` arrays spell it:
/// `D<session>:<turn>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DiaId {
    /// The numeric conversation session.
    pub session: u32,
    /// The turn's position within that session, as the file numbers it from one.
    pub turn: u32,
}

impl fmt::Display for DiaId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "D{}:{}", self.session, self.turn)
    }
}

/// Parse the turn references out of one question's `evidence` array.
///
/// The released file does not spell every reference the documented way: a
/// single array element can carry several references joined by a semicolon,
/// a comma or a space; a session number can be written `D:11:26`; and a
/// turn number can be zero-padded (`D30:05`). Each of those is one
/// reference to one turn and is parsed as such. An element that names no
/// turn at all contributes nothing.
///
/// References are returned in the order they appear, deduplicated.
#[must_use]
pub fn parse_evidence_refs(evidence: &[String]) -> Vec<DiaId> {
    let mut parsed = Vec::new();
    for element in evidence {
        for piece in element.split(|character: char| {
            character == ';' || character == ',' || character.is_ascii_whitespace()
        }) {
            let Some(rest) = piece.strip_prefix('D') else {
                continue;
            };
            let rest = rest.strip_prefix(':').unwrap_or(rest);
            let Some((session, turn)) = rest.split_once(':') else {
                continue;
            };
            let Ok(session) = session.parse::<u32>() else {
                continue;
            };
            let Ok(turn) = turn.parse::<u32>() else {
                continue;
            };
            let id = DiaId { session, turn };
            if !parsed.contains(&id) {
                parsed.push(id);
            }
        }
    }
    parsed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_reference_parses() {
        assert_eq!(
            parse_evidence_refs(&["D1:3".into()]),
            vec![DiaId {
                session: 1,
                turn: 3
            }]
        );
    }

    #[test]
    fn several_references_in_one_array_parse() {
        assert_eq!(
            parse_evidence_refs(&["D1:9".into(), "D1:11".into()]),
            vec![
                DiaId {
                    session: 1,
                    turn: 9
                },
                DiaId {
                    session: 1,
                    turn: 11
                }
            ]
        );
    }

    #[test]
    fn semicolon_joined_element_is_two_references() {
        let refs = parse_evidence_refs(&["D8:6; D9:17".into()]);
        assert_eq!(refs.len(), 2);
        assert_eq!(
            refs,
            vec![
                DiaId {
                    session: 8,
                    turn: 6
                },
                DiaId {
                    session: 9,
                    turn: 17
                }
            ]
        );
    }

    #[test]
    fn space_joined_element_is_three_references() {
        assert_eq!(
            parse_evidence_refs(&["D9:1 D4:4 D4:6".into()]),
            vec![
                DiaId {
                    session: 9,
                    turn: 1
                },
                DiaId {
                    session: 4,
                    turn: 4
                },
                DiaId {
                    session: 4,
                    turn: 6
                }
            ]
        );
    }

    #[test]
    fn stray_colon_after_the_d_parses() {
        assert_eq!(
            parse_evidence_refs(&["D:11:26".into()]),
            vec![DiaId {
                session: 11,
                turn: 26
            }]
        );
    }

    #[test]
    fn zero_padded_turn_parses() {
        let id = parse_evidence_refs(&["D30:05".into()])[0];
        assert_eq!(
            id,
            DiaId {
                session: 30,
                turn: 5
            }
        );
        assert_eq!(format!("{id}"), "D30:5");
    }

    #[test]
    fn an_element_naming_no_turn_contributes_nothing() {
        assert!(parse_evidence_refs(&["D".into()]).is_empty());
        assert!(parse_evidence_refs(&[String::new()]).is_empty());
    }

    #[test]
    fn duplicate_references_collapse() {
        assert_eq!(
            parse_evidence_refs(&["D1:3".into(), "D1:3".into()]),
            vec![DiaId {
                session: 1,
                turn: 3
            }]
        );
    }
}
