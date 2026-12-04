#!/usr/bin/env python3
"""Convert the BEAM parquet release to brain-eval's JSONL loader shape."""

import argparse
import ast
import collections
import json
import os
from pathlib import Path
import re
import sys
import tempfile


# The release's turn-index marker: `->->` followed by a `session,turn` index at
# the very end of a turn. Counted over the 5,732-turn release: 2,199 turns
# carry one, at most one each, always terminating the turn. The strip runs to
# end-of-string under `re.S` because 3,126 turns are multiline and a `$` anchor
# would cut at the first line break instead.
TRAILING_INDEX = re.compile(r"\s*->->.*\Z", re.S)

# The marker body this converter recognises. 2,191 of the 2,199 are this shape;
# the other 8 carry release-side noise (`2,N/A`, a stray `)`, a second index).
# All are stripped, and `report` names every body that is not canonical, so a
# release that changes the marker's shape is visible rather than silent.
CANONICAL_INDEX = re.compile(r"^\s*[0-9]+,[0-9]+\s*$")

# BEAM keys its gold per ability, so reading one key loses the rest. Counted
# over the 400-question release: `ideal_response` carries `abstention` only
# (40), `answer` carries the five reasoning abilities (200), `ideal_answer`
# carries `contradiction_resolution` (40), `ideal_summary` carries
# `summarization` (40). No entry carries two of these keys.
GOLD_KEYS = ("answer", "ideal_answer", "ideal_summary", "ideal_response")

# Evidence pointers, preserved under the release's own key names so a
# per-category evidence count can be taken against them. Counted over the same
# release: `source_chat_ids` on 360 questions (every ability but `abstention`),
# `conversation_references` on 200, `conversation_reference` on 40
# (`information_extraction`), `conversation_sessions` on 36.
EVIDENCE_KEYS = (
    "source_chat_ids",
    "conversation_references",
    "conversation_reference",
    "conversation_sessions",
)

# The one ability whose gold may be absent: the expected answer IS the refusal,
# and the judge grades the decline without a gold string.
ABSTENTION_ABILITY = "abstention"
RUBRIC_ABILITIES = {"instruction_following", "preference_following"}


def strip_index_marker(content):
    return TRAILING_INDEX.sub("", content)


def index_marker_body(content):
    """The marker body a strip would remove, or None when there is no marker."""
    found = TRAILING_INDEX.search(content)
    if found is None:
        return None
    return found.group(0).replace("->->", "", 1)


def resolve_gold(entry):
    """The entry's gold answer: the first non-empty value among GOLD_KEYS.

    Returns "" when the entry ships no nonempty gold string.
    """
    for key in GOLD_KEYS:
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def validate_row(row, row_index):
    """Validate loader-facing input before normalization and accounting."""
    context = f"conversation at row {row_index}"

    def require(value, kind, location, field):
        if not isinstance(value, kind):
            raise ValueError(f"{location}: {field} must be {kind.__name__}")

    require(row, dict, context, "row")
    if "conversation_id" not in row:
        raise ValueError(f"{context}: missing conversation_id")
    conversation_id = str(row["conversation_id"])
    context = f"conversation {conversation_id!r}"
    require(row.get("chat"), list, context, "chat")
    for session_index, session in enumerate(row["chat"], start=1):
        session_context = f"{context}, session {session_index}"
        require(session, list, session_context, "session")
        for turn_index, turn in enumerate(session, start=1):
            turn_context = f"{session_context}, turn {turn_index}"
            require(turn, dict, turn_context, "turn")
            for field in ("role", "content"):
                require(turn.get(field), str, turn_context, field)
            if turn.get("time_anchor") is not None:
                require(turn["time_anchor"], str, turn_context, "time_anchor")

    # The release stores probing_questions as a Python repr in Parquet.
    value = row.get("probing_questions")
    try:
        parsed = ast.literal_eval(value) if isinstance(value, str) else value
    except (ValueError, SyntaxError):
        raise ValueError(f"{context}: invalid probing_questions representation") from None
    require(parsed, dict, context, "probing_questions")
    for category_index, (category, entries) in enumerate(parsed.items(), start=1):
        require(category, str, f"{context}, category {category_index}", "category")
        category_context = f"{context}, category {category!r}"
        require(entries, list, category_context, "questions")
        for question_index, entry in enumerate(entries, start=1):
            question_context = f"{category_context}, question {question_index}"
            require(entry, dict, question_context, "question entry")
            require(entry.get("question"), str, question_context, "question")
    return conversation_id, parsed


def parse_questions(parsed, kept, dropped, conversation_id):
    questions = []
    for category, entries in parsed.items():
        for index, entry in enumerate(entries, start=1):
            gold = resolve_gold(entry)
            # `instruction_following` and `preference_following` ship a rubric
            # and compliance indicators instead of a gold string, and this
            # harness has no rubric grader. They are dropped rather than
            # written with an empty gold, because an empty ground truth is
            # graded under the judge's abstention rule — a compliance probe
            # would score as a refusal test.
            if not gold and category in RUBRIC_ABILITIES:
                dropped[category] += 1
                continue
            if not gold and category != ABSTENTION_ABILITY:
                raise ValueError(
                    f"conversation {conversation_id!r}, category {category!r}, "
                    f"question {index}: missing factual gold"
                )
            question = {
                "category": category,
                "question": entry["question"],
                "ideal_response": gold,
                "difficulty": entry.get("difficulty"),
            }
            for key in EVIDENCE_KEYS:
                if key in entry:
                    question[key] = entry[key]
            questions.append(question)
            kept[category] += 1
    return questions


def read_parquet_rows(input_path):
    import pyarrow.parquet as parquet

    return parquet.read_table(input_path).to_pylist()


def convert(input_path, output_path, *, read_rows=None):
    rows = (read_rows or read_parquet_rows)(input_path)
    kept = collections.Counter()
    dropped = collections.Counter()
    markers = collections.Counter()
    odd_markers = []
    first_rows = {}
    destination = Path(output_path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as output:
            temporary = Path(output.name)
            for row_index, row in enumerate(rows, start=1):
                conversation_id, questions = validate_row(row, row_index)
                first_row = first_rows.get(conversation_id)
                if first_row is not None:
                    raise ValueError(
                        f"duplicate conversation_id {conversation_id!r} at rows "
                        f"{first_row} and {row_index}"
                    )
                first_rows[conversation_id] = row_index
                sessions = []
                for batch in row["chat"]:
                    session = []
                    for turn in batch:
                        item = dict(turn)
                        body = index_marker_body(item["content"])
                        if body is not None:
                            if CANONICAL_INDEX.match(body):
                                markers["canonical"] += 1
                            else:
                                markers["noncanonical"] += 1
                                odd_markers.append(body.strip())
                        item["content"] = strip_index_marker(item["content"])
                        item.pop("index", None)
                        session.append(item)
                    sessions.append(session)
                converted = {
                    "conversation_id": conversation_id,
                    "title": row.get("title"),
                    "sessions": sessions,
                    "questions": parse_questions(
                        questions, kept, dropped, conversation_id
                    ),
                }
                output.write(json.dumps(converted, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    report(kept, dropped, markers, odd_markers)


def report(kept, dropped, markers, odd_markers):
    """Per-ability accounting, and what the index-marker strip removed."""
    print(f"{'ability':30s} {'kept':>5s} {'dropped':>8s}", file=sys.stderr)
    for ability in sorted(set(kept) | set(dropped)):
        print(
            f"{ability:30s} {kept[ability]:5d} {dropped[ability]:8d}",
            file=sys.stderr,
        )
    print(
        f"{'TOTAL':30s} {sum(kept.values()):5d} {sum(dropped.values()):8d}",
        file=sys.stderr,
    )
    if dropped:
        print(
            "dropped: no gold string in the release (rubric-graded only); "
            "writing them with an empty gold would grade them as refusal tests",
            file=sys.stderr,
        )
    print(
        f"index markers stripped: {sum(markers.values())} "
        f"({markers['canonical']} canonical, "
        f"{markers['noncanonical']} non-canonical)",
        file=sys.stderr,
    )
    for body in sorted(set(odd_markers)):
        print(f"  non-canonical marker body: {body!r}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="BEAM parquet source")
    parser.add_argument("output", help="normalized JSONL destination")
    args = parser.parse_args()
    convert(args.input, args.output)


if __name__ == "__main__":
    main()
