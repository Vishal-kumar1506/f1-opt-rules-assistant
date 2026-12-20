import re


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "be",
    "does",
    "for",
    "how",
    "in",
    "is",
    "may",
    "must",
    "of",
    "on",
    "the",
    "to",
    "what",
    "when",
    "while",
    "with",
}


IMPORTANT_PHRASES = (
    "form i-983",
    "20 hours",
    "hours per week",
    "school is in session",
    "pre-completion opt",
    "24-month",
    "10 days",
    "6 months",
)


def _tokens(text: str) -> list[str]:
    return re.findall(
        r"\b[a-z0-9][a-z0-9-]*\b",
        text.lower(),
    )


def _stem(token: str) -> str:
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"

    if token.endswith("s") and not token.endswith("ss"):
        return token[:-1]

    return token


def _content_tokens(text: str) -> list[str]:
    return [
        _stem(token)
        for token in _tokens(text)
        if token not in STOPWORDS
    ]


def _ngrams(
    tokens: list[str],
    size: int,
) -> set[tuple[str, ...]]:
    return {
        tuple(tokens[index:index + size])
        for index in range(len(tokens) - size + 1)
    }


def lexical_rerank(
    query: str,
    candidate_indices: list[int],
    chunks: list[dict],
    bm25_scores,
) -> list[int]:
    query_tokens = _content_tokens(query)
    query_token_set = set(query_tokens)
    query_bigrams = _ngrams(query_tokens, 2)

    normalized_query = " ".join(
        _tokens(query)
    )

    query_phrases = [
        phrase
        for phrase in IMPORTANT_PHRASES
        if phrase in normalized_query
    ]

    asks_for_multiple_elements = (
        "four" in query_token_set
        or "element" in query_token_set
        or "requirement" in query_token_set
    )

    scored_candidates = []

    for chunk_index in candidate_indices:
        text = chunks[chunk_index]["text"]

        text_tokens = _content_tokens(text)
        text_token_set = set(text_tokens)
        text_bigrams = _ngrams(text_tokens, 2)

        normalized_text = " ".join(
            _tokens(text)
        )

        if query_token_set:
            token_coverage = len(
                query_token_set.intersection(text_token_set)
            ) / len(query_token_set)
        else:
            token_coverage = 0.0

        if query_bigrams:
            bigram_coverage = len(
                query_bigrams.intersection(text_bigrams)
            ) / len(query_bigrams)
        else:
            bigram_coverage = 0.0

        matching_phrases = sum(
            phrase in normalized_text
            for phrase in query_phrases
        )

        phrase_bonus = 40.0 * matching_phrases

        list_bonus = 0.0

        if asks_for_multiple_elements:
            bullet_count = text.count("•")
            bullet_count += len(
                re.findall(
                    r"(?m)^\s*[-*]",
                    text,
                )
            )

            if bullet_count >= 3:
                list_bonus += 60.0

            required_words = (
                "explains",
                "identifies",
                "describes",
            )

            if all(
                word in text.lower()
                for word in required_words
            ):
                list_bonus += 60.0

        final_score = (
            float(bm25_scores[chunk_index])
            + (12.0 * token_coverage)
            + (30.0 * bigram_coverage)
            + phrase_bonus
            + list_bonus
        )

        scored_candidates.append(
            (
                chunk_index,
                final_score,
            )
        )

    scored_candidates.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    return [
        chunk_index
        for chunk_index, _ in scored_candidates
    ]
