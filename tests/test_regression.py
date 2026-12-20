import numpy as np

from eval.metrics import evaluate_item, summarize_metrics
from generation.answer import answer_question
from retrieval.rerank import lexical_rerank
from retrieval.search import HybridSearcher


def test_precompletion_opt_rule_is_retrieved():
    searcher = HybridSearcher()

    results = searcher.search(
        "How many hours per week may a student work "
        "in pre-completion OPT while school is in session?",
        top_k=5,
    )

    chunk_ids = [
        result["chunk_id"]
        for result in results
    ]

    assert "ecfr_214_2_f_00028" in chunk_ids


def test_form_i983_list_is_promoted():
    query = (
        "What four elements must the Form I-983 "
        "explain about STEM OPT training?"
    )

    chunks = [
        {
            "text": (
                "General STEM OPT information and "
                "employer responsibilities."
            )
        },
        {
            "text": (
                "Form I-983:\n"
                "• Explains how training relates to the STEM degree\n"
                "• Identifies goals and how they will be achieved\n"
                "• Describes the evaluation process\n"
                "• Describes oversight and supervision"
            )
        },
    ]

    candidate_indices = [0, 1]
    bm25_scores = np.array([20.0, 10.0])

    reranked = lexical_rerank(
        query=query,
        candidate_indices=candidate_indices,
        chunks=chunks,
        bm25_scores=bm25_scores,
    )

    assert reranked[0] == 1


def test_citation_metrics_distinguish_valid_and_expected_sources():
    row = {
        "question_id": "TEST001",
        "question": "Test question",
        "answerable": "true",
        "source_doc_id": "expected_doc",
        "reference_answer": "The answer is 20 hours.",
    }

    result = {
        "answer": "The answer is 20 hours [2].",
        "refused": False,
        "best_dense_score": 0.0,
        "results": [
            {
                "metadata": {
                    "doc_id": "other_doc"
                }
            },
            {
                "metadata": {
                    "doc_id": "expected_doc"
                }
            },
        ],
    }

    record = evaluate_item(row, result)

    assert record["citations_are_valid"] is True
    assert record["expected_source_retrieved"] is True
    assert record["expected_source_cited"] is True

    summary = summarize_metrics([record])

    assert summary["citation_rate"] == 1.0
    assert summary["source_retrieval_rate"] == 1.0


class EmptyEvidenceSearcher:
    def search(self, question, top_k=5):
        return [
            {
                "chunk_id": "irrelevant",
                "text": "This excerpt does not answer the question.",
                "metadata": {},
                "dense_score": 0.0,
                "bm25_score": 0.0,
            }
        ]


class LLMThatMustNotBeCalled:
    def generate(self, system_prompt, user_prompt):
        raise AssertionError(
            "The LLM should not be called when evidence is insufficient."
        )


def test_unanswerable_question_is_refused():
    result = answer_question(
        question="What is the weather on Mars today?",
        searcher=EmptyEvidenceSearcher(),
        llm_client=LLMThatMustNotBeCalled(),
        top_k=5,
    )

    assert result["refused"] is True
    assert "Not found in the provided documents." in result["answer"]
