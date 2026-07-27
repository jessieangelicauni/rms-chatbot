"""
Live reference-free RAG evaluation for the RMS Chatbot.

Layer 1 — Retrieval             (Recall@K)
Layer 2 — Contextual Relevancy  (DeepEval ContextualRelevancyMetric, local Ollama judge)
Layer 3 — Answer Relevancy      (DeepEval AnswerRelevancyMetric,     local Ollama judge)
Layer 4 — Faithfulness          (DeepEval FaithfulnessMetric,        local Ollama judge)

Every run appends a structured entry to eval/eval_log.jsonl.

Run:
    python eval/run_eval.py
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from deepeval.models.base_model import DeepEvalBaseLLM
from langchain_ollama import ChatOllama

import config
from graph import build_graph
from state import RMSChatState

LOG_PATH = Path(__file__).parent / "eval_log.jsonl"
DATASET_PATH = Path(__file__).parent / "eval_dataset.json"

THRESHOLD = {
    "recall_at_k": 0.80,
    "contextual_relevancy": 0.70,
    "answer_relevancy": 0.80,
    "faithfulness": 0.70,
}


# ── Ollama judge ──────────────────────────────────────────────────────────────


class OllamaJudge(DeepEvalBaseLLM):
    def __init__(self):
        self._model = ChatOllama(model=config.LLM_MODEL)

    def load_model(self):
        return self._model

    def generate(self, prompt: str) -> str:
        return self._model.invoke(prompt).content

    async def a_generate(self, prompt: str) -> str:
        response = await self._model.ainvoke(prompt)
        return response.content

    def get_model_name(self) -> str:
        return config.LLM_MODEL


# ── Graph runner ──────────────────────────────────────────────────────────────


def run_graph(question: str, graph) -> dict:
    state = RMSChatState(
        messages=[], question=question, documents=[], answer="", route=""
    )
    result = graph.invoke(state)
    docs = result.get("documents", [])
    seen: dict[str, bool] = {}
    for doc in docs:
        src = doc.metadata.get("source", "unknown")
        if src not in seen:
            seen[src] = True
    return {
        "question": question,
        "answer": result["answer"],
        "context_chunks": [doc.page_content for doc in docs],
        "retrieved_sources": list(seen),
    }


# ── Layer 1: Retrieval ────────────────────────────────────────────────────────


def evaluate_retrieval(dataset: list, graph_results: list) -> dict | None:
    items = [
        (item, gr)
        for item, gr in zip(dataset, graph_results)
        if item.get("expected_sources")
    ]
    if not items:
        return None

    recall_scores = []
    for item, gr in items:
        expected = set(item["expected_sources"])
        retrieved = gr["retrieved_sources"]
        recall_scores.append(len(expected & set(retrieved)) / len(expected))

    n = len(items)
    return {
        "recall_at_k": round(sum(recall_scores) / n, 4),
        "n": n,
    }


# ── Layers 2 & 3: DeepEval ───────────────────────────────────────────────────


def evaluate_deepeval(
    graph_results: list, judge: OllamaJudge
) -> tuple[float, float, float]:
    if not graph_results:
        return 0.0, 0.0, 0.0
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
    )
    from deepeval.test_case import LLMTestCase

    contextual_relevancy_metric = ContextualRelevancyMetric(
        threshold=THRESHOLD["contextual_relevancy"], model=judge
    )
    relevancy_metric = AnswerRelevancyMetric(
        threshold=THRESHOLD["answer_relevancy"], model=judge
    )
    faithfulness_metric = FaithfulnessMetric(
        threshold=THRESHOLD["faithfulness"], model=judge
    )

    contextual_relevancy_scores, relevancy_scores, faithfulness_scores = [], [], []
    total = len(graph_results)

    for i, gr in enumerate(graph_results, 1):
        test_case = LLMTestCase(
            input=gr["question"],
            actual_output=gr["answer"],
            retrieval_context=gr["context_chunks"],
        )
        contextual_relevancy_metric.measure(test_case)
        relevancy_metric.measure(test_case)
        faithfulness_metric.measure(test_case)
        contextual_relevancy_scores.append(contextual_relevancy_metric.score)
        relevancy_scores.append(relevancy_metric.score)
        faithfulness_scores.append(faithfulness_metric.score)
        print(
            f"  [{i}/{total}] Ctx.Relevancy: {contextual_relevancy_metric.score:.3f}"
            f" | Relevancy: {relevancy_metric.score:.3f}"
            f" | Faithfulness: {faithfulness_metric.score:.3f}"
        )

    return (
        round(
            sum(contextual_relevancy_scores) / len(contextual_relevancy_scores), 4
        ),
        round(sum(relevancy_scores) / len(relevancy_scores), 4),
        round(sum(faithfulness_scores) / len(faithfulness_scores), 4),
    )


# ── Helpers ───────────────────────────────────────────────────────────────────


def _pass(value: float, key: str) -> bool:
    return value >= THRESHOLD[key]


def _status(value: float, key: str) -> str:
    return "PASS" if _pass(value, key) else "FAIL"


def _row(label: str, value: float, key: str) -> str:
    return (
        f"  [{_status(value, key)}]  {label:<35} {value:.3f}"
        f"  (>= {THRESHOLD[key]})"
    )


def _append_log(entry: dict) -> None:
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"\n  Log saved → {LOG_PATH}")


def _print_log_history() -> None:
    if not LOG_PATH.exists():
        return
    lines = LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    if not lines:
        return
    print("\n── Previous runs ────────────────────────────────────────")
    header = (
        f"  {'Timestamp':<22} {'Recall@K':>8} {'Ctx.Rel':>8}"
        f" {'Relevancy':>10} {'Faith':>6} {'Pass?':>6}"
    )
    print(header)
    print("  " + "-" * len(header))
    for line in lines:
        e = json.loads(line)
        ret = e.get("retrieval") or {}
        recall = f"{ret.get('recall_at_k', 0):.3f}" if ret else "  n/a "
        ctx_rel = f"{e.get('contextual_relevancy', 0):.3f}"
        rel = f"{e.get('answer_relevancy', 0):.3f}"
        faith = f"{e.get('faithfulness', 0):.3f}"
        passed = "YES" if e.get("overall_pass") else "NO "
        ts = e.get("timestamp", "")[:19].replace("T", " ")
        print(f"  {ts:<22} {recall:>8} {ctx_rel:>8} {rel:>10} {faith:>6} {passed:>6}")


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    with open(DATASET_PATH, encoding="utf-8") as f:
        dataset = json.load(f)

    print("=" * 60)
    print("  RMS Chatbot — RAG Evaluation (live)")
    print(f"  Dataset: {len(dataset)} questions")
    print("=" * 60)

    _print_log_history()

    print("\nBuilding graph and running questions...")
    graph = build_graph()
    graph_results = []
    for i, item in enumerate(dataset, 1):
        print(f"  [{i}/{len(dataset)}] {item['question'][:60]}")
        graph_results.append(run_graph(item["question"], graph))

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
    ret = evaluate_retrieval(dataset, graph_results)
    if ret:
        print(_row(f"Recall@{config.TOP_K}", ret["recall_at_k"], "recall_at_k"))
        print(f"       Evaluated on {ret['n']} / {len(dataset)} questions")
        log_entry["retrieval"] = {
            "recall_at_k": ret["recall_at_k"],
            "n": ret["n"],
            "recall_pass": _pass(ret["recall_at_k"], "recall_at_k"),
        }
    else:
        print("  [SKIP]  No expected_sources in dataset.")
        log_entry["retrieval"] = None

    # ── Layers 2, 3 & 4: DeepEval (Ollama judge) ────────────────────────────────
    print(
        "\n── Layers 2, 3 & 4: Contextual Relevancy, Answer Relevancy,"
        " Faithfulness (Ollama judge) ─"
    )
    judge = OllamaJudge()
    contextual_relevancy, answer_relevancy, faithfulness = evaluate_deepeval(
        graph_results, judge
    )

    print("\n── Layer 2: Contextual Relevancy ───────────────────────")
    print(_row("Contextual Relevancy", contextual_relevancy, "contextual_relevancy"))

    print("\n── Layers 3 & 4: Answer Relevancy + Faithfulness ───────")
    print(_row("Answer Relevancy", answer_relevancy, "answer_relevancy"))
    print(_row("Faithfulness", faithfulness, "faithfulness"))

    log_entry["contextual_relevancy"] = contextual_relevancy
    log_entry["contextual_relevancy_pass"] = _pass(
        contextual_relevancy, "contextual_relevancy"
    )
    log_entry["answer_relevancy"] = answer_relevancy
    log_entry["answer_relevancy_pass"] = _pass(answer_relevancy, "answer_relevancy")
    log_entry["faithfulness"] = faithfulness
    log_entry["faithfulness_pass"] = _pass(faithfulness, "faithfulness")

    # ── Overall ───────────────────────────────────────────────────────────────
    layer1_pass = log_entry["retrieval"] is None or log_entry["retrieval"]["recall_pass"]
    log_entry["overall_pass"] = (
        layer1_pass
        and log_entry["contextual_relevancy_pass"]
        and log_entry["answer_relevancy_pass"]
        and log_entry["faithfulness_pass"]
    )

    print("\n" + "=" * 60)
    overall = "PASS" if log_entry["overall_pass"] else "FAIL"
    print(f"  Overall: {overall}")
    print("=" * 60)

    _append_log(log_entry)


if __name__ == "__main__":
    main()
