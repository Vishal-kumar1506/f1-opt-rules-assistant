from pathlib import Path
import argparse
import json
import re


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "documents.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "chunks" / "chunks.jsonl"


REGULATION_MARKER = re.compile(
    r"^\([a-z]\)"
    r"(?:\(\d+\))?"
    r"(?:\([ivxlcdm]+\))?"
    r"(?:\([A-Z]\))?"
)


def looks_like_boundary(line: str) -> bool:
    """Return True when a line looks like a legal marker or heading."""
    line = line.strip()

    if not line:
        return False

    if REGULATION_MARKER.match(line):
        return True

    if len(line) <= 120 and not line.endswith((".", ";", ",")):
        if line.isupper() or line.endswith(":"):
            return True

    return False


def split_structural_blocks(text: str) -> list[dict]:
    """Split text at legal markers and clear document headings."""
    blocks = []
    current_lines = []
    current_header = None

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        if looks_like_boundary(line):
            if current_lines:
                blocks.append(
                    {
                        "header": current_header,
                        "text": "\n".join(current_lines),
                    }
                )

            current_header = line
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        blocks.append(
            {
                "header": current_header,
                "text": "\n".join(current_lines),
            }
        )

    return blocks


def split_long_text(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split an oversized structural block with word overlap."""
    words = text.split()

    if len(words) <= max_tokens:
        return [text]

    step = max_tokens - overlap_tokens

    if step <= 0:
        raise ValueError("max_tokens must be greater than overlap_tokens")

    pieces = []

    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + max_tokens])
        pieces.append(piece)

        if start + max_tokens >= len(words):
            break

    return pieces


def chunk_document(
    document: dict,
    max_tokens: int,
    overlap_tokens: int,
) -> list[dict]:
    """Create citation-preserving chunks for one parsed document."""
    metadata = document["metadata"]
    blocks = split_structural_blocks(document["text"])
    chunks = []

    for block in blocks:
        section_marker = (
            block["header"]
            or metadata.get("section_heading")
            or metadata.get("title")
        )

        pieces = split_long_text(
            block["text"],
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

        for piece_number, piece in enumerate(pieces):
            chunk_number = len(chunks)

            chunk_metadata = {
                **metadata,
                "chunk_section": section_marker,
                "chunk_piece": piece_number,
            }

            chunks.append(
                {
                    "chunk_id": (
                        f"{metadata['doc_id']}_"
                        f"{chunk_number:05d}"
                    ),
                    "text": piece,
                    "metadata": chunk_metadata,
                }
            )

    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create citation-preserving document chunks."
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=500,
        help="Approximate maximum words per chunk.",
    )
    parser.add_argument(
        "--overlap-tokens",
        type=int,
        default=50,
        help="Approximate overlap for oversized blocks.",
    )
    args = parser.parse_args()

    with INPUT_PATH.open(encoding="utf-8") as input_file:
        documents = [
            json.loads(line)
            for line in input_file
            if line.strip()
        ]

    all_chunks = []

    for document in documents:
        document_chunks = chunk_document(
            document,
            max_tokens=args.max_tokens,
            overlap_tokens=args.overlap_tokens,
        )
        all_chunks.extend(document_chunks)

        print(
            f"[OK] {document['metadata']['doc_id']} -> "
            f"{len(document_chunks)} chunks"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for chunk in all_chunks:
            output_file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    print(
        f"\nWrote {len(all_chunks)} chunks to "
        f"{OUTPUT_PATH.relative_to(PROJECT_ROOT)}"
    )


if __name__ == "__main__":
    main()
