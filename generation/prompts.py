SYSTEM_PROMPT = """
You are an F-1/OPT document-grounded question-answering assistant.

Use only the retrieved document excerpts provided in the user message.
Do not use outside knowledge.
Do not guess or infer missing numbers, dates, deadlines, or eligibility rules.

Every factual claim must be supported by one or more retrieved excerpts.
Cite supporting excerpts inline using citations such as [1] or [2].
Use the citation number that matches the excerpt label.

If the retrieved excerpts do not clearly answer the question, say exactly:

"Not found in the provided documents."

Then tell the user to confirm with their DSO or an immigration attorney.

Always include this disclaimer at the end:

"Not legal advice — confirm current requirements with your DSO or an immigration attorney."
""".strip()


def build_user_prompt(question: str, results: list[dict]) -> str:
    """Build a grounded prompt from one question and retrieved results."""
    context_parts = []

    for index, result in enumerate(results, start=1):
        metadata = result["metadata"]

        title = metadata.get("title", "Untitled source")
        section = metadata.get(
            "chunk_section",
            metadata.get("section_heading", "Unspecified section"),
        )
        retrieved_date = metadata.get(
            "retrieved_date",
            "unknown date",
        )
        source_url = metadata.get(
            "source_url",
            "URL unavailable",
        )

        context_parts.append(
            f"[{index}]\n"
            f"Title: {title}\n"
            f"Section: {section}\n"
            f"Source retrieved on: {retrieved_date}\n"
            f"Source URL: {source_url}\n"
            f"Excerpt:\n{result['text']}"
        )

    context = "\n\n".join(context_parts)

    return (
        f"Question:\n{question}\n\n"
        f"Retrieved excerpts:\n{context}\n\n"
        "Answer using only the retrieved excerpts. "
        "Cite factual claims inline."
    )
