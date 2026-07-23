"""
Three-layer RAG evaluation for the RMS Chatbot.

Layer 1 — Retrieval (Recall@K, MRR)
  Deterministic. Checks whether the retriever surfaces the right source
  documents. No LLM judge, no API key, no cost. This is the most actionable
  signal because retrieval failure is the root cause of bad answers.

Layer 2 — Answer Quality (ROUGE-L, Embedding Cosine Similarity)
  No API key required. ROUGE-L measures lexical overlap; embedding similarity
  measures semantic closeness using the same nomic-embed-text model already
  running locally. Together they catch both paraphrasing and off-topic answers.

Layer 3 — Faithfulness (LLM-as-judge, optional)
  Checks whether the generated answer is grounded in the retrieved context.
  Requires OPENAI_API_KEY. Skipped gracefully when the key is absent.
  Only one metric here because faithfulness is the only question that
  genuinely requires a reading-comprehension judge.

Run:
    python eval/run_eval.py
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from rouge_score import rouge_scorer

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from graph import build_graph
from langchain_ollama import OllamaEmbeddings
from nodes import get_retriever
from state import RMSChatState

# ── Thresholds ────────────────────────────────────────────────────────────────

THRESHOLD = {
    "recall_at_k": 0.80,
    "mrr": 0.70,
    "rouge_l": 0.25,
    "embedding_similarity": 0.75,
    "faithfulness": 0.70,
}

# ── Helpers ───────────────────────────────────────────────────────────────────


def _run_graph(question: str, graph) -> tuple[str, list]:
    state = RMSChatState(
        messages=[], question=question, documents=[], answer="", route=""
    )
    result = graph.invoke(state)
    return result["answer"], result.get("documents", [])


def _cosine(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def _status(value: float, key: str) -> str:
    return "PASS" if value >= THRESHOLD[key] else "FAIL"


def _row(label: str, value: float, key: str) -> str:
    return (
        f"  [{_status(value, key)}]  {label:<35} {value:.3f}"
        f"  (≥ {THRESHOLD[key]})"
    )


# ── Layer 1: Retrieval ────────────────────────────────────────────────────────


def evaluate_retrieval(dataset: list) -> dict | None:
    """Recall@K and MRR — no LLM judge, fully deterministic."""
    items = [d for d in dataset if d.get("expected_sources")]
    if not items:
        return None

    retriever = get_retriever()
    recall_scores, mrr_scores = [], []

    for item in items:
        expected = set(item["expected_sources"])
        docs = retriever.invoke(item["question"])
        retrieved = [doc.metadata.get("source", "") for doc in docs]

        recall_scores.append(len(expected & set(retrieved)) / len(expected))

        rr = next(
            (1.0 / (i + 1) for i, src in enumerate(retrieved) if src in expected),
            0.0,
        )
        mrr_scores.append(rr)

    return {
        "recall_at_k": round(sum(recall_scores) / len(recall_scores), 4),
        "mrr": round(sum(mrr_scores) / len(mrr_scores), 4),
        "n": len(items),
    }


# ── Layer 2: Answer Quality ───────────────────────────────────────────────────


def evaluate_rouge_l(predictions: list[str], references: list[str]) -> float:
    """ROUGE-L F1 — longest common subsequence, pure Python."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = [
        scorer.score(ref, pred)["rougeL"].fmeasure
        for pred, ref in zip(predictions, references)
    ]
    return round(sum(scores) / len(scores), 4)


def evaluate_embedding_similarity(
    predictions: list[str], references: list[str]
) -> float:
    """Cosine similarity between answer embeddings — uses the local embed model."""
    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL)
    pred_embs = embeddings.embed_documents(predictions)
    ref_embs = embeddings.embed_documents(references)
    sims = [_cosine(p, r) for p, r in zip(pred_embs, ref_embs)]
    return round(sum(sims) / len(sims), 4)


# ── Layer 3: Faithfulness ─────────────────────────────────────────────────────


def evaluate_faithfulness(test_cases: list) -> None:
    """Faithfulness via DeepEval — requires OPENAI_API_KEY."""
    from deepeval import evaluate
    from deepeval.metrics import FaithfulnessMetric

    evaluate(test_cases, [FaithfulnessMetric(threshold=THRESHOLD["faithfulness"])])


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    dataset_path = Path(__file__).parent / "golden_dataset.json"
    with open(dataset_path) as f:
        dataset = json.load(f)

    print("=" * 60)
    print("  RMS Chatbot — RAG Evaluation")
    print(f"  Dataset: {len(dataset)} questions")
    print("=" * 60)

    graph = build_graph()
    predictions, references, raw_cases = [], [], []

    print("\nRunning graph on all questions...")
    for item in dataset:
        answer, docs = _run_graph(item["question"], graph)
        predictions.append(answer)
        references.append(item["expected_answer"])
        raw_cases.append({
            "input": item["question"],
            "actual_output": answer,
            "expected_output": item["expected_answer"],
            "retrieval_context": [doc.page_content for doc in docs],
        })

    # ── Layer 1 ───────────────────────────────────────────────────────────────
    print("\n── Layer 1: Retrieval ──────────────────────────────────")
    ret = evaluate_retrieval(dataset)
    if ret:
        print(_row(f"Recall@{config.TOP_K}", ret["recall_at_k"], "recall_at_k"))
        print(_row("MRR", ret["mrr"], "mrr"))
        print(f"       Evaluated on {ret['n']} / {len(dataset)} questions")
    else:
        print("  [SKIP]  No expected_sources in dataset.")

    # ── Layer 2 ───────────────────────────────────────────────────────────────
    print("\n── Layer 2: Answer Quality (no API) ───────────────────")
    rouge = evaluate_rouge_l(predictions, references)
    print(_row("ROUGE-L", rouge, "rouge_l"))

    emb_sim = evaluate_embedding_similarity(predictions, references)
    print(_row("Embedding Cosine Similarity", emb_sim, "embedding_similarity"))

    # ── Layer 3 ───────────────────────────────────────────────────────────────
    print("\n── Layer 3: Faithfulness (LLM judge) ──────────────────")
    if os.getenv("OPENAI_API_KEY"):
        from deepeval.test_case import LLMTestCase

        test_cases = [
            LLMTestCase(
                input=d["input"],
                actual_output=d["actual_output"],
                expected_output=d["expected_output"],
                retrieval_context=d["retrieval_context"],
                context=d["retrieval_context"],
            )
            for d in raw_cases
        ]
        evaluate_faithfulness(test_cases)
    else:
        print("  [SKIP]  OPENAI_API_KEY not set.")
        print("          Export it and re-run for faithfulness scoring.")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
