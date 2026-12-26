import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

GOLDEN_PATH = (
    PROJECT_ROOT
    / "data"
    / "eval"
    / "golden_questions.csv"
)

CHUNKS_PATH = (
    PROJECT_ROOT
    / "data"
    / "chunks"
    / "chunks.jsonl"
)


def test_golden_questions_have_valid_sources():
    with GOLDEN_PATH.open(
        encoding="utf-8",
        newline="",
    ) as input_file:
        rows = list(csv.DictReader(input_file))

    questions = [
        row
        for row in rows
        if row.get("question", "").strip()
    ]

    assert questions

    question_ids = [
        row["question_id"]
        for row in questions
    ]

    assert len(question_ids) == len(set(question_ids))

    required_fields = {
        "question_id",
        "question",
        "answerable",
        "source_doc_id",
        "reference_answer",
        "expected_citation",
        "verified_by_user",
    }

    for row in questions:
        assert required_fields.issubset(row.keys())
        assert row["answerable"].lower() == "true"
        assert row["verified_by_user"].lower() == "true"
        assert row["reference_answer"].strip()
        assert row["expected_citation"].strip()

    source_doc_ids = set()

    with CHUNKS_PATH.open(
        encoding="utf-8"
    ) as input_file:
        for line in input_file:
            if line.strip():
                chunk = json.loads(line)
                source_doc_ids.add(
                    chunk["metadata"]["doc_id"]
                )

    for row in questions:
        assert row["source_doc_id"] in source_doc_ids
