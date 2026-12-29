#!/usr/bin/env python3
"""Stdlib regressions for BEAM validation and dataset publication."""

import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location(
    "convert_beam", Path(__file__).with_name("convert-beam.py")
)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)
SCRATCH = None


def row(identity="good", questions=None):
    return {
        "conversation_id": identity,
        "chat": [[{"role": "user", "content": "café\ncontinued ->-> 1,2", "index": 4}]],
        "probing_questions": questions if questions is not None else {
            "information_extraction": [{"question": "which?", "answer": "gold"}]
        },
    }


class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=SCRATCH)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.destination = self.root / "beam.jsonl"
        self.original = b"existing complete dataset\n\x00"

    def convert(self, rows):
        with contextlib.redirect_stderr(io.StringIO()) as report:
            converter.convert("unused.parquet", self.destination, read_rows=lambda _: rows)
        return report.getvalue()

    def assert_preserved(self, exists):
        if exists:
            self.assertEqual(self.destination.read_bytes(), self.original)
        else:
            self.assertFalse(self.destination.exists())
        self.assertEqual(sorted(p.name for p in self.root.iterdir()),
                         [self.destination.name] if exists else [])

    def test_complete_publication_and_normalization(self):
        for exists in (False, True):
            with self.subTest(existing=exists):
                if exists:
                    self.destination.write_bytes(self.original)
                with mock.patch.object(converter.os, "fsync", wraps=converter.os.fsync) as sync:
                    self.convert([row(), row("second")])
                    sync.assert_called_once()
                data = self.destination.read_bytes()
                self.assertTrue(data.endswith(b"\n"))
                output = [json.loads(line) for line in data.splitlines()]
                self.assertEqual([r["conversation_id"] for r in output], ["good", "second"])
                self.assertEqual(output[0]["sessions"], [[{"role": "user", "content": "café\ncontinued"}]])
                self.assertEqual(list(self.root.iterdir()), [self.destination])
                self.destination.unlink()

    def test_malformed_later_row_preserves_existing_or_absent_destination(self):
        for exists in (False, True):
            for bad in ({"conversation_id": "bad"}, row("bad", {"abstention": [{}]})):
                with self.subTest(existing=exists, bad=bad):
                    if exists:
                        self.destination.write_bytes(self.original)
                    with self.assertRaises(ValueError):
                        self.convert([row(), bad])
                    self.assert_preserved(exists)
                    if exists:
                        self.destination.unlink()

    def test_normalized_conversation_ids_are_unique_before_publication(self):
        for first_id, duplicate_id in ((7, "7"), ("same", "same")):
            for same_history in (False, True):
                for exists in (False, True):
                    with self.subTest(ids=(first_id, duplicate_id), same_history=same_history, existing=exists):
                        if exists:
                            self.destination.write_bytes(self.original)
                        first = row(first_id)
                        first["chat"][0][0]["content"] = "private first history"
                        first["probing_questions"]["information_extraction"][0]["question"] = "private first question"
                        duplicate = row(duplicate_id)
                        duplicate["chat"][0][0]["content"] = (
                            "private first history" if same_history else "private other history"
                        )
                        with self.assertRaises(ValueError) as error:
                            self.convert([first, row("middle"), duplicate])
                        message = str(error.exception)
                        self.assertEqual(message,
                                         f"duplicate conversation_id {str(first_id)!r} at rows 1 and 3")
                        self.assertNotIn("private", message)
                        self.assert_preserved(exists)
                        if exists:
                            self.destination.unlink()

    def test_duplicate_id_is_refused_even_when_a_row_has_no_questions(self):
        for exists in (False, True):
            for empty_first in (False, True):
                with self.subTest(existing=exists, empty_first=empty_first):
                    if exists:
                        self.destination.write_bytes(self.original)
                    first = row("same", {} if empty_first else None)
                    second = row("same", None if empty_first else {})
                    with self.assertRaisesRegex(ValueError, "rows 1 and 2"):
                        self.convert([first, second])
                    self.assert_preserved(exists)
                    if exists:
                        self.destination.unlink()

    def test_distinct_mixed_ids_keep_normalization_and_order(self):
        self.convert([row(7), row("8"), row("07"), row(-1)])
        output = [json.loads(line) for line in self.destination.read_text().splitlines()]
        self.assertEqual([item["conversation_id"] for item in output], ["7", "8", "07", "-1"])
        self.assertEqual([item["sessions"] for item in output], [output[0]["sessions"]] * 4)
        self.assertEqual(list(self.root.iterdir()), [self.destination])

    def test_filesystem_and_reader_failures_preserve_destination_and_cleanup(self):
        real_temp = converter.tempfile.NamedTemporaryFile
        for exists in (False, True):
            for stage in ("reader", "write", "flush", "fsync", "replace"):
                with self.subTest(existing=exists, stage=stage):
                    if exists:
                        self.destination.write_bytes(self.original)
                    with contextlib.ExitStack() as stack:
                        if stage in ("write", "flush"):
                            def temporary(*args, **kwargs):
                                handle = real_temp(*args, **kwargs)
                                setattr(handle, stage, mock.Mock(side_effect=OSError(stage)))
                                return handle
                            stack.enter_context(mock.patch.object(converter.tempfile, "NamedTemporaryFile", temporary))
                        elif stage in ("fsync", "replace"):
                            stack.enter_context(mock.patch.object(converter.os, stage, side_effect=OSError(stage)))
                        def decoded():
                            yield row()
                            if stage == "reader":
                                raise OSError("reader")
                        with self.assertRaises(OSError):
                            self.convert(decoded())
                    self.assert_preserved(exists)
                    if exists:
                        self.destination.unlink()

    def test_missing_factual_gold_refuses_with_context_without_question_text(self):
        for exists in (False, True):
            for category in ("information_extraction", "summarization", "new_factual_ability"):
                for gold in (None, "", "   "):
                    with self.subTest(existing=exists, category=category, gold=gold):
                        if exists:
                            self.destination.write_bytes(self.original)
                        bad = row("conv-42", {category: [{"question": "private question text", "answer": gold}]})
                        with self.assertRaises(ValueError) as error:
                            self.convert([row(), bad])
                        message = str(error.exception)
                        for context in ("conv-42", category, "question 1", "missing factual gold"):
                            self.assertIn(context, message)
                        self.assertNotIn("private question text", message)
                        self.assert_preserved(exists)
                        if exists:
                            self.destination.unlink()

    def test_only_supported_rubric_omissions_and_abstention_are_allowed(self):
        questions = {
            "instruction_following": [{"question": "rubric"}],
            "preference_following": [{"question": "rubric"}],
            "abstention": [{"question": "decline"}],
        }
        report = self.convert([row(questions=questions)])
        output = json.loads(self.destination.read_text())
        self.assertEqual(output["questions"], [{"category": "abstention", "question": "decline", "ideal_response": "", "difficulty": None}])
        self.assertIn("rubric-graded only", report)

    def test_schema_refusals_preserve_old_or_absent_destination(self):
        cases = []

        def turn_case(name, turn, context):
            cases.append((name, row("schema-42") | {"chat": [[turn]]}, context))

        for field in ("role", "content"):
            for value in (None, 7, False, [], {}):
                turn = {"role": "user", "content": "private turn content", field: value}
                turn_case(f"{field}-{type(value).__name__}", turn,
                          ("schema-42", "session 1", "turn 1", field))
            turn = {"role": "user", "content": "private turn content"}
            del turn[field]
            turn_case(f"missing-{field}", turn, ("schema-42", "session 1", "turn 1", field))
        for value in (7, False, [], {}):
            turn_case("time_anchor", {"role": "user", "content": "private turn content", "time_anchor": value},
                      ("schema-42", "session 1", "turn 1", "time_anchor"))
        for value in (None, 7, False):
            cases.append(("category", row("schema-42", {value: [{"question": "private question", "answer": "gold"}]}),
                          ("schema-42", "category 1", "category")))
        for category in ("information_extraction", "instruction_following", "preference_following"):
            for value in (None, 7, False, [], {}):
                cases.append(("question", row("schema-42", {category: [{"question": value, "answer": "gold"}]}),
                              ("schema-42", category, "question 1")))
            cases.append(("missing-question", row("schema-42", {category: [{}]}),
                          ("schema-42", category, "question 1")))
        for field, value, context in [
            ("chat", None, ("chat",)), ("chat", {}, ("chat",)),
            ("chat", "private payload", ("chat",)),
            ("chat", [None], ("session 1",)), ("chat", [{}], ("session 1",)),
            ("chat", [[None]], ("session 1", "turn 1")),
            ("chat", [[[]]], ("session 1", "turn 1")),
            ("probing_questions", None, ("probing_questions",)),
            ("probing_questions", [], ("probing_questions",)),
            ("probing_questions", "not valid Python", ("probing_questions",)),
            ("probing_questions", {"information_extraction": None}, ("information_extraction", "questions")),
            ("probing_questions", {"information_extraction": {}}, ("information_extraction", "questions")),
            ("probing_questions", {"information_extraction": [None]}, ("information_extraction", "question 1")),
            ("probing_questions", {"information_extraction": [[]]}, ("information_extraction", "question 1")),
        ]:
            cases.append((field, row("schema-42") | {field: value}, ("schema-42", *context)))
        missing_id = row(); del missing_id["conversation_id"]
        missing_chat = row("schema-42"); del missing_chat["chat"]
        missing_questions = row("schema-42"); del missing_questions["probing_questions"]
        cases.extend([("row", None, ("row 2", "row")),
                      ("missing-id", missing_id, ("row 2", "conversation_id")),
                      ("missing-chat", missing_chat, ("schema-42", "chat")),
                      ("missing-questions", missing_questions, ("schema-42", "probing_questions"))])
        for exists in (False, True):
            for name, invalid, expected in cases:
                with self.subTest(existing=exists, case=name, expected=expected):
                    if exists:
                        self.destination.write_bytes(self.original)
                    with self.assertRaises(ValueError) as error:
                        self.convert([row(), invalid])
                    message = str(error.exception)
                    for context in expected:
                        self.assertIn(context, message)
                    self.assertNotIn("private turn content", message)
                    self.assertNotIn("private question", message)
                    self.assertNotIn("private payload", message)
                    self.assert_preserved(exists)
                    if exists:
                        self.destination.unlink()

    def test_valid_loader_fields_optional_values_and_repr_are_preserved(self):
        rows = []
        for anchor in (None, "2026-12-04T00:00:00Z", ""):
            value = row(len(rows), {
                "information_extraction": [{"question": "Unicode café?", "answer": "gold", "difficulty": None}],
                "abstention": [{"question": "decline?"}],
                "instruction_following": [{"question": "rubric-only"}],
            })
            value["chat"][0][0]["time_anchor"] = anchor
            value["probing_questions"] = repr(value["probing_questions"])
            rows.append(value)
        rows.append(row("missing-anchor"))
        self.convert(rows)
        output = [json.loads(line) for line in self.destination.read_text().splitlines()]
        self.assertEqual([value["conversation_id"] for value in output], ["0", "1", "2", "missing-anchor"])
        for value, anchor in zip(output, (None, "2026-12-04T00:00:00Z", "")):
            self.assertEqual(value["sessions"][0][0]["time_anchor"], anchor)
            self.assertEqual([q["category"] for q in value["questions"]], ["information_extraction", "abstention"])
            self.assertEqual(value["questions"][0]["question"], "Unicode café?")
        self.assertNotIn("time_anchor", output[-1]["sessions"][0][0])

    def test_invalid_repr_traceback_omits_raw_question_payload(self):
        import traceback

        invalid = row("schema-42")
        invalid["probing_questions"] = "private source payload !! not Python"
        try:
            self.convert([row(), invalid])
        except ValueError:
            output = traceback.format_exc()
        else:
            self.fail("malformed probing_questions must refuse")
        self.assertIn("schema-42", output)
        self.assertIn("invalid probing_questions representation", output)
        self.assertNotIn("private source payload", output)
        self.assertNotIn("SyntaxError", output)
        self.assert_preserved(False)

    @staticmethod
    def metadata_row(value, location, identity="numeric"):
        result = row(identity)
        if location == "title":
            result["title"] = value
        elif location == "difficulty":
            result["probing_questions"]["information_extraction"][0]["difficulty"] = value
        elif location == "evidence":
            result["probing_questions"]["information_extraction"][0]["source_chat_ids"] = value
        elif location == "extra-turn":
            result["chat"][0][0]["metadata"] = value
        else:
            raise AssertionError("unknown metadata location")
        return result

    @staticmethod
    def output_metadata(result, location):
        if location == "title":
            return result["title"]
        if location == "difficulty":
            return result["questions"][0]["difficulty"]
        if location == "evidence":
            return result["questions"][0]["source_chat_ids"]
        return result["sessions"][0][0]["metadata"]

    def test_nonfinite_metadata_refuses_before_publication_recursively(self):
        for exists in (False, True):
            for location in ("title", "difficulty", "evidence", "extra-turn"):
                for value in (float("nan"), float("inf"), float("-inf")):
                    for nested in (False, True):
                        with self.subTest(existing=exists, location=location, value=value, nested=nested):
                            if exists:
                                self.destination.write_bytes(self.original)
                            payload = {"nested": [value]} if nested else value
                            with self.assertRaises(ValueError):
                                self.convert([row(), self.metadata_row(payload, location)])
                            self.assert_preserved(exists)
                            if exists:
                                self.destination.unlink()

    def test_finite_and_huge_integer_metadata_publish_unchanged(self):
        for exists in (False, True):
            for location in ("title", "difficulty", "evidence", "extra-turn"):
                for value in (0.0, -123.5, 1 << 4096, -(1 << 4096)):
                    with self.subTest(existing=exists, location=location, value_type=type(value).__name__):
                        if exists:
                            self.destination.write_bytes(self.original)
                        payload = {"nested": [value]}
                        self.convert([row(), self.metadata_row(payload, location)])
                        output = [json.loads(line) for line in self.destination.read_text().splitlines()]
                        self.assertEqual(len(output), 2)
                        self.assertEqual(self.output_metadata(output[1], location), payload)
                        self.assertEqual(list(self.root.iterdir()), [self.destination])
                        self.destination.unlink()

    def test_all_gold_keys_precedence_and_evidence_are_preserved(self):
        entries = []
        for key in converter.GOLD_KEYS:
            entry = {"question": key, key: " " + key + " ", "difficulty": "hard"}
            entry.update({evidence: ["pointer"] for evidence in converter.EVIDENCE_KEYS})
            entries.append(entry)
        entries.append({"question": "precedence", "answer": "first", "ideal_answer": "second"})
        self.convert([row(questions={"information_extraction": entries,
                                     "instruction_following": [{"question": "scorable", "answer": "gold"}]})])
        questions = json.loads(self.destination.read_text())["questions"]
        self.assertEqual([q["ideal_response"] for q in questions],
                         [" " + key + " " for key in converter.GOLD_KEYS] + ["first", "gold"])
        for question in questions[:4]:
            for key in converter.EVIDENCE_KEYS:
                self.assertEqual(question[key], ["pointer"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", required=True, type=Path)
    args, remaining = parser.parse_known_args()
    args.scratch.mkdir(parents=True, exist_ok=True)
    SCRATCH = args.scratch
    unittest.main(argv=[sys.argv[0], *remaining])
