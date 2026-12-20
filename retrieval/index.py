from pathlib import Path

import json
import pickle
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks" / "chunks.jsonl"
FAISS_PATH = PROJECT_ROOT / "data" / "chunks" / "faiss.index"
BM25_PATH = PROJECT_ROOT / "data" / "chunks" / "bm25.pkl"
EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "chunks" / "embeddings.npy"
METADATA_PATH = PROJECT_ROOT / "data" / "chunks" / "index_metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def tokenize_for_bm25(text: str) -> list[str]:
    """Keep exact terms such as I-983 and paragraph identifiers."""
    return re.findall(r"\b\w[\w-]*\b", text.lower())


def load_chunks() -> list[dict]:
    with CHUNKS_PATH.open(encoding="utf-8") as input_file:
        return [
            json.loads(line)
            for line in input_file
            if line.strip()
        ]


def main() -> None:
    from sentence_transformers import SentenceTransformer

    chunks = load_chunks()
    texts = [chunk["text"] for chunk in chunks]

    print(f"Loaded {len(chunks)} chunks")
    print(f"Loading embedding model: {MODEL_NAME}")

    model = SentenceTransformer(MODEL_NAME)

    print("Creating dense embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32",
    )

    dimension = embeddings.shape[1]

    faiss_index = faiss.IndexFlatIP(dimension)
    faiss_index.add(embeddings)

    faiss.write_index(
        faiss_index,
        str(FAISS_PATH),
    )

    np.save(
        EMBEDDINGS_PATH,
        embeddings,
    )

    print(
        f"Saved FAISS index with {faiss_index.ntotal} vectors "
        f"of dimension {dimension}"
    )

    tokenized_corpus = [
        tokenize_for_bm25(text)
        for text in texts
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    with BM25_PATH.open("wb") as output_file:
        pickle.dump(bm25, output_file)

    metadata = {
        "model_name": MODEL_NAME,
        "chunk_count": len(chunks),
        "embedding_dimension": dimension,
        "metric": "inner_product_on_normalized_embeddings",
        "bm25_tokenizer": "lowercase words preserving hyphens",
    }

    with METADATA_PATH.open(
        "w",
        encoding="utf-8",
    ) as output_file:
        json.dump(
            metadata,
            output_file,
            indent=2,
        )

    print(
        f"Saved BM25 index to "
        f"{BM25_PATH.relative_to(PROJECT_ROOT)}"
    )

    print(
        f"Saved index metadata to "
        f"{METADATA_PATH.relative_to(PROJECT_ROOT)}"
    )


if __name__ == "__main__":
    main()
