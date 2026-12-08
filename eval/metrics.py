import re


def _tokens(text):
    return set(re.findall(r"\b[a-z0-9]+\b", str(text).lower()))


def _as_bool(value):
    return str(value).strip().lower() in {"true", "1", "yes"}


def reference_token_recall(reference_answer, generated_answer):
    reference_tokens = _tokens(reference_answer)

    if not reference_tokens:
        return 0.0

    answer_tokens = _tokens(generated_answer)
    overlap = reference_tokens.intersection(answer_tokens)

    return len(overlap) / len(reference_tokens)


def has_inline_citation(answer):
    return bool(re.search(r"\[\s*\d+\s*\]", str(answer)))


def evaluate_item(row, result):
    answer = result.get("answer", "")

    return {
        "question_id": row.get("question_id", ""),
        "question": row.get("question", ""),
        "answerable": _as_bool(row.get("answerable", "")),
        "refused": bool(result.get("refused", False)),
        "best_dense_score": result.get("best_dense_score", 0.0),
        "reference_token_recall": reference_token_recall(
            row.get("reference_answer", ""),
            answer,
        ),
        "has_inline_citation": has_inline_citation(answer),
        "has_disclaimer": "Not legal advice" in answer,
    }


def summarize_metrics(records):
    if not records:
        return {
            "question_count": 0,
            "answer_rate": 0.0,
            "citation_rate": 0.0,
            "disclaimer_rate": 0.0,
            "average_reference_token_recall": 0.0,
        }

    count = len(records)

    return {
        "question_count": count,
        "answer_rate": sum(
            not record["refused"] for record in records
        ) / count,
        "citation_rate": sum(
            record["has_inline_citation"] for record in records
        ) / count,
        "disclaimer_rate": sum(
            record["has_disclaimer"] for record in records
        ) / count,
        "average_reference_token_recall": sum(
            record["reference_token_recall"] for record in records
        ) / count,
    }
