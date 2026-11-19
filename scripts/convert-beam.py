#!/usr/bin/env python3
"""Convert the BEAM parquet release to brain-eval's JSONL loader shape."""

import argparse
import ast
import json
import re

import pyarrow.parquet as parquet


TRAILING_INDEX = re.compile(r"\s*->->\s*<[^>]*>\s*$")


def strip_index_marker(content):
    return TRAILING_INDEX.sub("", content)


def parse_questions(value):
    # probing_questions is a Python repr in parquet, so conversion is offline
    # and the Rust crate needs no parquet dependency.
    parsed = ast.literal_eval(value) if isinstance(value, str) else value
    questions = []
    for category, entries in parsed.items():
        for entry in entries:
            questions.append(
                {
                    "category": category,
                    "question": entry["question"],
                    "ideal_response": entry.get("ideal_response"),
                    "difficulty": entry.get("difficulty"),
                }
            )
    return questions


def convert(input_path, output_path):
    table = parquet.read_table(input_path)
    with open(output_path, "w", encoding="utf-8") as output:
        for row in table.to_pylist():
            sessions = []
            for batch in row["chat"]:
                session = []
                for turn in batch:
                    item = dict(turn)
                    item["content"] = strip_index_marker(item["content"])
                    item.pop("index", None)
                    session.append(item)
                sessions.append(session)
            converted = {
                "conversation_id": str(row["conversation_id"]),
                "title": row.get("title"),
                "sessions": sessions,
                "questions": parse_questions(row["probing_questions"]),
            }
            output.write(json.dumps(converted, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="BEAM parquet source")
    parser.add_argument("output", help="normalized JSONL destination")
    args = parser.parse_args()
    convert(args.input, args.output)


if __name__ == "__main__":
    main()
