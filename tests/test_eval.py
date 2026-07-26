import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from eval.run_eval import OllamaJudge, evaluate_retrieval, run_graph


# ── helpers ───────────────────────────────────────────────────────────────────


def _gr(sources: list[str], answer: str = "a", chunks: list[str] | None = None) -> dict:
    return {
        "question": "q",
        "answer": answer,
        "context_chunks": chunks or [],
        "retrieved_sources": sources,
    }


# ── evaluate_retrieval ────────────────────────────────────────────────────────


def test_evaluate_retrieval_returns_none_when_no_expected_sources():
    dataset = [{"question": "q"}]
    assert evaluate_retrieval(dataset, [_gr(["a.docx"])]) is None


def test_evaluate_retrieval_perfect_recall():
    dataset = [{"question": "q", "expected_sources": ["a.docx", "b.docx"]}]
    result = evaluate_retrieval(dataset, [_gr(["a.docx", "b.docx", "c.docx"])])
    assert result["recall_at_k"] == 1.0
    assert result["n"] == 1


def test_evaluate_retrieval_partial_recall():
    dataset = [{"question": "q", "expected_sources": ["a.docx", "b.docx"]}]
    result = evaluate_retrieval(dataset, [_gr(["a.docx", "c.docx"])])
    assert result["recall_at_k"] == 0.5


def test_evaluate_retrieval_zero_recall():
    dataset = [{"question": "q", "expected_sources": ["a.docx"]}]
    result = evaluate_retrieval(dataset, [_gr(["c.docx"])])
    assert result["recall_at_k"] == 0.0
    assert result["mrr"] == 0.0


def test_evaluate_retrieval_mrr_first_position():
    dataset = [{"question": "q", "expected_sources": ["a.docx"]}]
    result = evaluate_retrieval(dataset, [_gr(["a.docx", "b.docx"])])
    assert result["mrr"] == 1.0


def test_evaluate_retrieval_mrr_second_position():
    dataset = [{"question": "q", "expected_sources": ["b.docx"]}]
    result = evaluate_retrieval(dataset, [_gr(["a.docx", "b.docx"])])
    assert result["mrr"] == 0.5


def test_evaluate_retrieval_skips_items_without_expected_sources():
    dataset = [
        {"question": "q1"},
        {"question": "q2", "expected_sources": ["a.docx"]},
    ]
    result = evaluate_retrieval(dataset, [_gr([]), _gr(["a.docx"])])
    assert result["n"] == 1
    assert result["recall_at_k"] == 1.0


# ── run_graph ─────────────────────────────────────────────────────────────────


def test_run_graph_extracts_answer_and_sources():
    from langchain_core.documents import Document

    mock_graph = MagicMock()
    mock_graph.invoke.return_value = {
        "answer": "Here are the steps.",
        "documents": [
            Document(page_content="step 1", metadata={"source": "manual.docx"}),
            Document(page_content="step 2", metadata={"source": "manual.docx"}),
        ],
        "route": "retrieve",
    }

    result = run_graph("How do I create an EQP group?", mock_graph)

    assert result["answer"] == "Here are the steps."
    assert result["context_chunks"] == ["step 1", "step 2"]
    assert result["retrieved_sources"] == ["manual.docx"]
    assert result["question"] == "How do I create an EQP group?"


def test_run_graph_handles_empty_documents():
    mock_graph = MagicMock()
    mock_graph.invoke.return_value = {
        "answer": "Hello!",
        "documents": [],
        "route": "direct",
    }

    result = run_graph("Hello!", mock_graph)
    assert result["context_chunks"] == []
    assert result["retrieved_sources"] == []


# ── OllamaJudge ───────────────────────────────────────────────────────────────


def test_ollama_judge_model_name():
    with patch("eval.run_eval.ChatOllama"):
        judge = OllamaJudge()
        assert judge.get_model_name() == config.LLM_MODEL


# ── evaluate_deepeval ─────────────────────────────────────────────────────────


def test_evaluate_deepeval_averages_scores():
    from unittest.mock import patch, MagicMock

    mock_relevancy = MagicMock()
    mock_relevancy.score = 0.9

    mock_faithfulness = MagicMock()
    mock_faithfulness.score = 0.8

    with patch("eval.run_eval.ChatOllama"), \
         patch("deepeval.metrics.AnswerRelevancyMetric", return_value=mock_relevancy), \
         patch("deepeval.metrics.FaithfulnessMetric", return_value=mock_faithfulness):
        from eval.run_eval import OllamaJudge, evaluate_deepeval
        judge = OllamaJudge()
        results = [
            {"question": "q1", "answer": "a1", "context_chunks": ["c1"], "retrieved_sources": []},
            {"question": "q2", "answer": "a2", "context_chunks": ["c2"], "retrieved_sources": []},
        ]
        relevancy, faithfulness = evaluate_deepeval(results, judge)
        assert relevancy == 0.9
        assert faithfulness == 0.8
