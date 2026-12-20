import argparse

from generation.llm import LLMClient, build_llm
from generation.prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
)
from retrieval.search import HybridSearcher


DISCLAIMER = (
    "Not legal advice — confirm current requirements with your "
    "DSO or an immigration attorney."
)

REFUSAL = (
    "Not found in the provided documents.\n\n"
    "Please confirm with your DSO or an immigration attorney."
)

MIN_DENSE_SCORE = 0.40


def retrieval_is_strong(
    results: list[dict],
    minimum_dense_score: float = MIN_DENSE_SCORE,
) -> bool:
    """Accept dense evidence or a useful BM25-only result."""

    if not results:
        return False

    dense_scores = [
        float(result.get("dense_score", 0.0))
        for result in results
    ]

    best_dense_score = max(dense_scores or [0.0])

    if best_dense_score > 0.0:
        return best_dense_score >= minimum_dense_score

    return any(
        float(result.get("bm25_score", 0.0)) > 0.0
        for result in results
    )


def add_disclaimer(answer: str) -> str:
    """Ensure every generated answer contains the disclaimer."""

    if "Not legal advice" in answer:
        return answer.strip()

    return f"{answer.strip()}\n\n{DISCLAIMER}"


def answer_question(
    question: str,
    searcher: HybridSearcher,
    llm_client: LLMClient | None = None,
    top_k: int = 5,
    minimum_dense_score: float = MIN_DENSE_SCORE,
) -> dict:
    """Retrieve evidence and generate a grounded answer."""

    results = searcher.search(
        question,
        top_k=top_k,
    )

    if not retrieval_is_strong(
        results,
        minimum_dense_score=minimum_dense_score,
    ):
        return {
            "question": question,
            "answer": f"{REFUSAL}\n\n{DISCLAIMER}",
            "refused": True,
            "results": results,
            "best_dense_score": max(
                [
                    result.get("dense_score", 0.0)
                    for result in results
                ]
                or [0.0]
            ),
        }

    if llm_client is None:
        llm_client = build_llm("ollama")

    user_prompt = build_user_prompt(
        question,
        results,
    )

    generated_answer = llm_client.generate(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )

    return {
        "question": question,
        "answer": add_disclaimer(generated_answer),
        "refused": False,
        "results": results,
        "best_dense_score": max(
            result.get("dense_score", 0.0)
            for result in results
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Answer a question using grounded retrieval."
    )

    parser.add_argument(
        "question",
        help="Question to answer.",
    )

    parser.add_argument(
        "--provider",
        default="ollama",
        choices=["ollama", "hosted"],
        help="LLM provider.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of retrieved chunks.",
    )

    parser.add_argument(
        "--min-dense-score",
        type=float,
        default=MIN_DENSE_SCORE,
        help="Minimum dense similarity required when dense retrieval is active.",
    )

    args = parser.parse_args()

    searcher = HybridSearcher()
    llm_client = build_llm(args.provider)

    output = answer_question(
        question=args.question,
        searcher=searcher,
        llm_client=llm_client,
        top_k=args.top_k,
        minimum_dense_score=args.min_dense_score,
    )

    print("\nANSWER\n")
    print(output["answer"])
    print(f"\nRefused: {output['refused']}")

    print("\nRETRIEVED SOURCES\n")

    for index, result in enumerate(
        output["results"],
        start=1,
    ):
        metadata = result["metadata"]

        print(
            f"[{index}] {metadata.get('title')} | "
            f"{metadata.get('chunk_section')} | "
            f"retrieved {metadata.get('retrieved_date')}"
        )


if __name__ == "__main__":
    main()
