"""
Three-layer RAG evaluation for the RMS Chatbot.

Evaluates the REAL answers captured from actual conversations
(stored in golden_dataset.json via eval/capture.py). The graph
is NOT re-run — only the retriever is invoked to get context.

Layer 1 — Retrieval (Recall@K, MRR)
Layer 2 — Answer Grounding (Embedding Cosine Similarity)
Layer 3 — Faithfulness (LLM judge, optional — requires OPENAI_API_KEY)

Every run appends a structured entry to eval/eval_log.jsonl.

Run:
    python eval/capture.py   # capture real answers first
    python eval/run_eval.py  # then evaluate
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from langchain_ollama import OllamaEmbeddings
from nodes import get_retriever

LOG_PATH = Path(__file__).parent / "eval_log.jsonl"

THRESHOLD = {
    "recall_at_k": 0.80,
    "mrr": 0.70,
    "answer_grounding": 0.60,
    "faithfulness": 0.70,
}

# ── Helpers ───────────────────────────────────────────────────────────────────


def _cosine(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom else 0.0


def _pass(value: float, key: str) -> bool:
    return value >= THRESHOLD[key]


def _status(value: float, key: str) -> str:
    return "PASS" if _pass(value, key) else "FAIL"


def _row(label: str, value: float, key: str) -> str:
    return (
        f"  [{_status(value, key)}]  {label:<35} {value:.3f}"
        f"  (>= {THRESHOLD[key]})"
    )


# ── Layer 1: Retrieval ────────────────────────────────────────────────────────


def evaluate_retrieval(dataset: list, retriever) -> dict | None:
    items = [d for d in dataset if d.get("expected_sources")]
    if not items:
        return None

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


# ── Layer 2: Answer Grounding ─────────────────────────────────────────────────


def evaluate_answer_grounding(
    answers: list[str],
    contexts: list[list[str]],
    embeddings: OllamaEmbeddings,
) -> float:
    scores = []
    for answer, context_chunks in zip(answers, contexts):
        if not context_chunks:
            scores.append(0.0)
            continue
        answer_emb = embeddings.embed_query(answer)
        context_emb = embeddings.embed_query(" ".join(context_chunks))
        scores.append(_cosine(answer_emb, context_emb))
    return round(sum(scores) / len(scores), 4)


# ── Layer 3: Faithfulness ─────────────────────────────────────────────────────


def evaluate_faithfulness(test_cases: list) -> None:
    from deepeval import evaluate
    from deepeval.metrics import FaithfulnessMetric

    evaluate(test_cases, [FaithfulnessMetric(threshold=THRESHOLD["faithfulness"])])


# ── Logging ───────────────────────────────────────────────────────────────────


def _append_log(entry: dict) -> None:
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"\n  Log saved → {LOG_PATH}")


def _print_log_history() -> None:
    if not LOG_PATH.exists():
        return
    lines = LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    if len(lines) < 2:
        return
    print("\n── Previous runs ───────────────────────────────────────")
    header = f"  {'Timestamp':<22} {'Recall@K':>8} {'MRR':>6} {'Grounding':>10} {'Pass?':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for line in lines[:-1]:          # exclude current run (not yet written)
        e = json.loads(line)
        ret = e.get("retrieval") or {}
        recall = f"{ret.get('recall_at_k', 0):.3f}" if ret else "  n/a "
        mrr    = f"{ret.get('mrr', 0):.3f}"          if ret else "  n/a"
        ground = f"{e.get('answer_grounding', 0):.3f}"
        passed = "YES" if e.get("overall_pass") else "NO "
        ts     = e.get("timestamp", "")[:19].replace("T", " ")
        print(f"  {ts:<22} {recall:>8} {mrr:>6} {ground:>10} {passed:>6}")


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    dataset_path = Path(__file__).parent / "golden_dataset.json"
    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)

    missing = [i + 1 for i, d in enumerate(dataset) if not d.get("expected_answer")]
    if missing:
        print("ERROR: golden_dataset.json has no expected_answer fields.")
        print("Capture real answers first:\n")
        print("  python eval/capture.py\n")
        print(f"Missing on {len(missing)} items: {missing[:5]}{'...' if len(missing) > 5 else ''}")
        sys.exit(1)

    print("=" * 60)
    print("  RMS Chatbot — RAG Evaluation (real captured answers)")
    print(f"  Dataset: {len(dataset)} questions")
    print("=" * 60)

    _print_log_history()

    retriever = get_retriever()
    embeddings = OllamaEmbeddings(model=config.EMBED_MODEL)

    answers = [item["expected_answer"] for item in dataset]
    contexts: list[list[str]] = []

    print("\nRunning retriever on all questions...")
    for item in dataset:
        docs = retriever.invoke(item["question"])
        contexts.append([doc.page_content for doc in docs])

    log_entry: dict = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset_size": len(dataset),
        "llm_model": config.LLM_MODEL,
        "embed_model": config.EMBED_MODEL,
        "top_k": config.TOP_K,
        "thresholds": THRESHOLD,
    }

    # ── Layer 1 ───────────────────────────────────────────────────────────────
    print("\n── Layer 1: Retrieval ──────────────────────────────────")
    ret = evaluate_retrieval(dataset, retriever)
    if ret:
        print(_row(f"Recall@{config.TOP_K}", ret["recall_at_k"], "recall_at_k"))
        print(_row("MRR", ret["mrr"], "mrr"))
        print(f"       Evaluated on {ret['n']} / {len(dataset)} questions")
        log_entry["retrieval"] = {
            "recall_at_k": ret["recall_at_k"],
            "mrr": ret["mrr"],
            "n": ret["n"],
            "recall_pass": _pass(ret["recall_at_k"], "recall_at_k"),
            "mrr_pass": _pass(ret["mrr"], "mrr"),
        }
    else:
        print("  [SKIP]  No expected_sources in dataset.")
        log_entry["retrieval"] = None

    # ── Layer 2 ───────────────────────────────────────────────────────────────
    print("\n── Layer 2: Answer Grounding (no API) ─────────────────")
    grounding = evaluate_answer_grounding(answers, contexts, embeddings)
    print(_row("Answer-Context Cosine Similarity", grounding, "answer_grounding"))
    log_entry["answer_grounding"] = grounding
    log_entry["answer_grounding_pass"] = _pass(grounding, "answer_grounding")

    # ── Layer 3 ───────────────────────────────────────────────────────────────
    print("\n── Layer 3: Faithfulness (LLM judge) ──────────────────")
    log_entry["faithfulness"] = None
    if os.getenv("OPENAI_API_KEY"):
        from deepeval.test_case import LLMTestCase

        test_cases = [
            LLMTestCase(
                input=item["question"],
                actual_output=item["expected_answer"],
                retrieval_context=ctx,
                context=ctx,
            )
            for item, ctx in zip(dataset, contexts)
        ]
        evaluate_faithfulness(test_cases)
    else:
        print("  [SKIP]  OPENAI_API_KEY not set.")
        print("          Export it and re-run for faithfulness scoring.")

    # ── Overall pass/fail ─────────────────────────────────────────────────────
    layer1_pass = (
        log_entry["retrieval"] is None
        or (log_entry["retrieval"]["recall_pass"] and log_entry["retrieval"]["mrr_pass"])
    )
    log_entry["overall_pass"] = layer1_pass and log_entry["answer_grounding_pass"]

    print("\n" + "=" * 60)
    overall = "PASS" if log_entry["overall_pass"] else "FAIL"
    print(f"  Overall: {overall}")
    print("=" * 60)

    _append_log(log_entry)


if __name__ == "__main__":
    main()
