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
                    with self.assertRaises(KeyError):
                        self.convert([row(), bad])
                    self.assert_preserved(exists)
                    if exists:
                        self.destination.unlink()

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
