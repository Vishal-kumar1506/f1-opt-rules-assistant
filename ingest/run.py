from pathlib import Path
import json

import pandas as pd

from ingest.parse import parse_file


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / "data" / "processed" / "download_log.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"


METADATA_FIELDS = [
    "doc_id",
    "title",
    "agency",
    "source_type",
    "source_url",
    "retrieved_date",
    "section_heading",
    "status",
    "raw_path",
]


def clean_metadata_value(value):
    """Convert pandas missing values to JSON-compatible None."""
    if pd.isna(value):
        return None

    return value


def main() -> None:
    download_log = pd.read_csv(LOG_PATH)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    parsed_documents = []

    for row in download_log.to_dict(orient="records"):
        raw_path = row.get("raw_path")

        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(
                f"Missing raw_path for document: {row.get('doc_id')}"
            )

        file_path = PROJECT_ROOT / raw_path
        text = parse_file(file_path)

        metadata = {
            field: clean_metadata_value(row.get(field))
            for field in METADATA_FIELDS
        }

        parsed_documents.append(
            {
                "metadata": metadata,
                "text": text,
            }
        )

        print(
            f"[OK] {row['doc_id']} -> "
            f"{len(text):,} characters from {file_path.name}"
        )

    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for document in parsed_documents:
            output_file.write(
                json.dumps(document, ensure_ascii=False) + "\n"
            )

    print(
        f"\nWrote {len(parsed_documents)} documents to "
        f"{OUTPUT_PATH.relative_to(PROJECT_ROOT)}"
    )


if __name__ == "__main__":
    main()
