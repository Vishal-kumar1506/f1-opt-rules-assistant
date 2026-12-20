import re


def _tokens(text):
    return set(
        re.findall(
            r"\b[a-z0-9]+\b",
            str(text).lower(),
        )
    )


def _as_bool(value):
    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
    }


def reference_token_recall(
    reference_answer,
    generated_answer,
):
    reference_tokens = _tokens(reference_answer)

    if not reference_tokens:
        return 0.0

    answer_tokens = _tokens(generated_answer)
    overlap = reference_tokens.intersection(
        answer_tokens
    )

    return len(overlap) / len(reference_tokens)


def citation_numbers(answer):
    return [
        int(number)
        for number in re.findall(
            r"\[\s*(\d+)\s*\]",
            str(answer),
        )
    ]


def citations_are_valid(
    answer,
    source_count,
):
    numbers = citation_numbers(answer)

    return bool(numbers) and all(
        1 <= number <= source_count
        for number in numbers
    )


def expected_source_is_retrieved(
    row,
    result,
):
    expected_doc_id = str(
        row.get("source_doc_id", "")
    ).strip()

    if not expected_doc_id:
        return True

    return any(
        str(
            source.get("metadata", {}).get(
                "doc_id",
                "",
            )
        ).strip() == expected_doc_id
        for source in result.get("results", [])
    )


def expected_source_is_cited(
    row,
    result,
):
    expected_doc_id = str(
        row.get("source_doc_id", "")
    ).strip()

    if not expected_doc_id:
        return True

    results = result.get("results", [])
    numbers = citation_numbers(
        result.get("answer", "")
    )

    for number in numbers:
        if 1 <= number <= len(results):
            cited_source = results[number - 1]

            cited_doc_id = str(
                cited_source.get("metadata", {}).get(
                    "doc_id",
                    "",
                )
            ).strip()

            if cited_doc_id == expected_doc_id:
                return True

    return False


def evaluate_item(row, result):
    answer = result.get("answer", "")
    results = result.get("results", [])

    return {
        "question_id": row.get(
            "question_id",
            "",
        ),
        "question": row.get(
            "question",
            "",
        ),
        "answerable": _as_bool(
            row.get("answerable", "")
        ),
        "refused": bool(
            result.get("refused", False)
        ),
        "best_dense_score": result.get(
            "best_dense_score",
            0.0,
        ),
        "reference_token_recall": (
            reference_token_recall(
                row.get(
                    "reference_answer",
                    "",
                ),
                answer,
            )
        ),
        "has_inline_citation": bool(
            citation_numbers(answer)
        ),
        "citations_are_valid": (
            citations_are_valid(
                answer,
                len(results),
            )
        ),
        "expected_source_retrieved": (
            expected_source_is_retrieved(
                row,
                result,
            )
        ),
        "expected_source_cited": (
            expected_source_is_cited(
                row,
                result,
            )
        ),
        "has_disclaimer": (
            "Not legal advice" in answer
        ),
    }


def summarize_metrics(records):
    if not records:
        return {
            "question_count": 0,
            "answer_rate": 0.0,
            "citation_rate": 0.0,
            "expected_source_citation_rate": 0.0,
            "source_retrieval_rate": 0.0,
            "disclaimer_rate": 0.0,
            "average_reference_token_recall": 0.0,
        }

    count = len(records)

    return {
        "question_count": count,
        "answer_rate": sum(
            not record["refused"]
            for record in records
        ) / count,
        "citation_rate": sum(
            record["citations_are_valid"]
            for record in records
        ) / count,
        "expected_source_citation_rate": sum(
            record["expected_source_cited"]
            for record in records
        ) / count,
        "source_retrieval_rate": sum(
            record["expected_source_retrieved"]
            for record in records
        ) / count,
        "disclaimer_rate": sum(
            record["has_disclaimer"]
            for record in records
        ) / count,
        "average_reference_token_recall": sum(
            record["reference_token_recall"]
            for record in records
        ) / count,
    }
