import argparse
import csv
import json
from pathlib import Path

from eval.metrics import evaluate_item, summarize_metrics
from generation.answer import answer_question
from generation.llm import build_llm
from retrieval.search import HybridSearcher


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = PROJECT_ROOT / "data" / "eval" / "golden_questions.csv"
RESULTS_PATH = PROJECT_ROOT / "eval" / "results" / "latest.json"


def load_questions():
    with GOLDEN_PATH.open(
        encoding="utf-8",
        newline="",
    ) as input_file:
        rows = list(csv.DictReader(input_file))

    return [
        row
        for row in rows
        if row.get("question", "").strip()
    ]


def run_evaluation(
    provider="ollama",
    top_k=5,
    limit=None,
):
    questions = load_questions()

    if limit is not None:
        questions = questions[:limit]

    searcher = HybridSearcher()
    llm_client = build_llm(provider)

    records = []

    for index, row in enumerate(questions, start=1):
        print(
            f"Running question {index}/{len(questions)}: "
            f"{row['question']}",
            flush=True,
        )

        result = answer_question(
            question=row["question"],
            searcher=searcher,
            llm_client=llm_client,
            top_k=top_k,
        )

        record = evaluate_item(row, result)
        record["answer"] = result["answer"]
        record["retrieved_chunk_ids"] = [
            item["chunk_id"]
            for item in result.get("results", [])
        ]

        records.append(record)

        print(
            f"Finished question {index}/{len(questions)}",
            flush=True,
        )

    return {
        "summary": summarize_metrics(records),
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run the F-1 OPT evaluation set."
    )

    parser.add_argument(
        "--provider",
        default="ollama",
        choices=["ollama", "hosted"],
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    output = run_evaluation(
        provider=args.provider,
        top_k=args.top_k,
        limit=args.limit,
    )

    RESULTS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULTS_PATH.write_text(
        json.dumps(
            output,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nEvaluation complete\n")
    print(json.dumps(output["summary"], indent=2))
    print(f"\nSaved results to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
