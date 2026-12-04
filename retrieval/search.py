from pathlib import Path
import argparse
import json
import pickle
import re

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval.index import MODEL_NAME, tokenize_for_bm25


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks" / "chunks.jsonl"
FAISS_PATH = PROJECT_ROOT / "data" / "chunks" / "faiss.index"
BM25_PATH = PROJECT_ROOT / "data" / "chunks" / "bm25.pkl"


def load_chunks() -> list[dict]:
    with CHUNKS_PATH.open(encoding="utf-8") as input_file:
        return [
            json.loads(line)
            for line in input_file
            if line.strip()
        ]


def reciprocal_rank_fusion(
    rankings: list[list[int]],
    rrf_constant: int = 60,
) -> list[tuple[int, float]]:
    """Combine ranked lists using Reciprocal Rank Fusion."""
    scores = {}

    for ranking in rankings:
        for rank, chunk_index in enumerate(ranking, start=1):
            scores[chunk_index] = scores.get(chunk_index, 0.0)
            scores[chunk_index] += 1.0 / (rrf_constant + rank)

    return sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True,
    )


class HybridSearcher:
    def __init__(self) -> None:
        self.chunks = load_chunks()
        self.faiss_index = faiss.read_index(str(FAISS_PATH))

        with BM25_PATH.open("rb") as input_file:
            self.bm25 = pickle.load(input_file)

        self.model = SentenceTransformer(MODEL_NAME)

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[dict]:
        """Return hybrid-ranked chunks for a query."""
        query_vector = self.model.encode(
            [query],
            normalize_embeddings=True,
        )
        query_vector = np.asarray(query_vector, dtype="float32")

        dense_scores, dense_indices = self.faiss_index.search(
            query_vector,
            candidate_k,
        )

        dense_ranking = [
            int(index)
            for index in dense_indices[0]
            if index >= 0
        ]

        query_tokens = tokenize_for_bm25(query)
        bm25_scores = self.bm25.get_scores(query_tokens)

        bm25_ranking = [
            int(index)
            for index in np.argsort(bm25_scores)[::-1][:candidate_k]
        ]

        fused_results = reciprocal_rank_fusion(
            [dense_ranking, bm25_ranking]
        )

        dense_rank_lookup = {
            index: rank
            for rank, index in enumerate(dense_ranking, start=1)
        }
        bm25_rank_lookup = {
            index: rank
            for rank, index in enumerate(bm25_ranking, start=1)
        }
        dense_score_lookup = {
            index: float(score)
            for index, score in zip(
                dense_indices[0],
                dense_scores[0],
            )
            if index >= 0
        }

        results = []

        for chunk_index, rrf_score in fused_results[:top_k]:
            chunk = self.chunks[chunk_index]
            metadata = chunk["metadata"]

            results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "metadata": metadata,
                    "rrf_score": rrf_score,
                    "dense_score": dense_score_lookup.get(
                        chunk_index,
                        0.0,
                    ),
                    "bm25_score": float(bm25_scores[chunk_index]),
                    "dense_rank": dense_rank_lookup.get(chunk_index),
                    "bm25_rank": bm25_rank_lookup.get(chunk_index),
                }
            )

        return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run hybrid FAISS plus BM25 search."
    )
    parser.add_argument("query", help="Question to search for.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to display.",
    )
    args = parser.parse_args()

    searcher = HybridSearcher()
    results = searcher.search(args.query, top_k=args.top_k)

    print(f"\nQuery: {args.query}")
    print(f"Results: {len(results)}")

    for rank, result in enumerate(results, start=1):
        metadata = result["metadata"]

        print(f"\n--- Result {rank} ---")
        print(f"Chunk: {result['chunk_id']}")
        print(f"Document: {metadata['doc_id']}")
        print(f"Section: {metadata['chunk_section']}")
        print(f"RRF score: {result['rrf_score']:.4f}")
        print(f"Dense score: {result['dense_score']:.4f}")
        print(f"BM25 score: {result['bm25_score']:.4f}")
        print(f"Text: {result['text'][:500]}")


if __name__ == "__main__":
    main()
