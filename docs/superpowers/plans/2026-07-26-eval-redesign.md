# Eval Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the capture-then-replay eval workflow with a single-command live evaluator that runs the graph and judges output quality using DeepEval with a local Ollama judge — no expected answers required.

**Architecture:** `run_eval.py` runs `build_graph()`, invokes it once per question, then pipes the live answers and retrieved context through three evaluation layers: Retrieval (Recall@K, MRR), Answer Relevancy (DeepEval), and Faithfulness (DeepEval). Both DeepEval metrics share a single `OllamaJudge(DeepEvalBaseLLM)` wrapper around `ChatOllama(qwen2.5:7b)`.

**Tech Stack:** Python 3.11+, LangGraph, DeepEval, langchain-ollama, pytest

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `eval/golden_dataset.json` | Rename → `eval/eval_dataset.json` | Evaluation questions + optional `expected_sources` |
| `eval/__init__.py` | Create (empty) | Makes `eval/` importable as a package |
| `eval/capture.py` | Delete | No longer needed |
| `eval/run_eval.py` | Rewrite | Live graph run + 3-layer eval + logging |
| `tests/test_eval.py` | Create | Unit tests for `evaluate_retrieval`, `run_graph`, `OllamaJudge` |

---

## Task 1: Rename dataset and make eval/ a package

**Files:**
- Rename: `eval/golden_dataset.json` → `eval/eval_dataset.json`
- Create: `eval/__init__.py`

- [ ] **Step 1: Rename the dataset file**

```bash
git mv eval/golden_dataset.json eval/eval_dataset.json
```

Expected: no output, file moved.

- [ ] **Step 2: Create empty eval/__init__.py**

Create `eval/__init__.py` with empty contents (just a newline). This makes `eval/` importable as `from eval.run_eval import ...`.

- [ ] **Step 3: Verify the rename**

```bash
ls eval/
```

Expected: `eval_dataset.json  __init__.py  capture.py  run_eval.py  eval_log.jsonl` (and `.gitkeep`).

- [ ] **Step 4: Commit**

```bash
git add eval/__init__.py eval/eval_dataset.json
git commit -m "chore: rename golden_dataset.json to eval_dataset.json; make eval/ a package"
```

---

## Task 2: Delete eval/capture.py

**Files:**
- Delete: `eval/capture.py`

- [ ] **Step 1: Delete capture.py**

```bash
git rm eval/capture.py
```

Expected: `rm 'eval/capture.py'`

- [ ] **Step 2: Commit**

```bash
git commit -m "chore: delete capture.py — replaced by live graph invocation in run_eval.py"
```

---

## Task 3: Rewrite eval/run_eval.py

**Files:**
- Create: `tests/test_eval.py`
- Rewrite: `eval/run_eval.py`

### Step 1: Write failing tests

- [ ] **Step 1a: Create tests/test_eval.py**

```python
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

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
        assert judge.get_model_name() == "qwen2.5:7b"
```

- [ ] **Step 1b: Run tests to confirm they fail**

```bash
pytest tests/test_eval.py -v
```

Expected: `ImportError` or `ModuleNotFoundError: No module named 'eval.run_eval'`

### Step 2: Implement eval/run_eval.py

- [ ] **Step 2a: Rewrite eval/run_eval.py**

Replace the entire contents of `eval/run_eval.py` with:

```python
"""
Live reference-free RAG evaluation for the RMS Chatbot.

Layer 1 — Retrieval    (Recall@K, MRR)
Layer 2 — Relevancy    (DeepEval AnswerRelevancyMetric, local Ollama judge)
Layer 3 — Faithfulness (DeepEval FaithfulnessMetric,    local Ollama judge)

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
    "mrr": 0.70,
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
    return {
        "question": question,
        "answer": result["answer"],
        "context_chunks": [doc.page_content for doc in docs],
        "retrieved_sources": list(
            {doc.metadata.get("source", "unknown") for doc in docs}
        ),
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

    recall_scores, mrr_scores = [], []
    for item, gr in items:
        expected = set(item["expected_sources"])
        retrieved = gr["retrieved_sources"]
        recall_scores.append(len(expected & set(retrieved)) / len(expected))
        rr = next(
            (1.0 / (i + 1) for i, src in enumerate(retrieved) if src in expected),
            0.0,
        )
        mrr_scores.append(rr)

    n = len(items)
    return {
        "recall_at_k": round(sum(recall_scores) / n, 4),
        "mrr": round(sum(mrr_scores) / n, 4),
        "n": n,
    }


# ── Layers 2 & 3: DeepEval ───────────────────────────────────────────────────


def evaluate_deepeval(graph_results: list, judge: OllamaJudge) -> tuple[float, float]:
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    relevancy_metric = AnswerRelevancyMetric(
        threshold=THRESHOLD["answer_relevancy"], model=judge
    )
    faithfulness_metric = FaithfulnessMetric(
        threshold=THRESHOLD["faithfulness"], model=judge
    )

    relevancy_scores, faithfulness_scores = [], []
    total = len(graph_results)

    for i, gr in enumerate(graph_results, 1):
        test_case = LLMTestCase(
            input=gr["question"],
            actual_output=gr["answer"],
            retrieval_context=gr["context_chunks"],
        )
        relevancy_metric.measure(test_case)
        faithfulness_metric.measure(test_case)
        relevancy_scores.append(relevancy_metric.score)
        faithfulness_scores.append(faithfulness_metric.score)
        print(
            f"  [{i}/{total}] Relevancy: {relevancy_metric.score:.3f}"
            f" | Faithfulness: {faithfulness_metric.score:.3f}"
        )

    return (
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
        f"  {'Timestamp':<22} {'Recall@K':>8} {'MRR':>6}"
        f" {'Relevancy':>10} {'Faith':>6} {'Pass?':>6}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for line in lines:
        e = json.loads(line)
        ret = e.get("retrieval") or {}
        recall = f"{ret.get('recall_at_k', 0):.3f}" if ret else "  n/a "
        mrr = f"{ret.get('mrr', 0):.3f}" if ret else "  n/a"
        rel = f"{e.get('answer_relevancy', 0):.3f}"
        faith = f"{e.get('faithfulness', 0):.3f}"
        passed = "YES" if e.get("overall_pass") else "NO "
        ts = e.get("timestamp", "")[:19].replace("T", " ")
        print(f"  {ts:<22} {recall:>8} {mrr:>6} {rel:>10} {faith:>6} {passed:>6}")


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

    # ── Layers 2 & 3 ─────────────────────────────────────────────────────────
    print("\n── Layers 2 & 3: Relevancy + Faithfulness (Ollama judge) ─")
    judge = OllamaJudge()
    answer_relevancy, faithfulness = evaluate_deepeval(graph_results, judge)

    print("\n── Results ─────────────────────────────────────────────")
    print(_row("Answer Relevancy", answer_relevancy, "answer_relevancy"))
    print(_row("Faithfulness", faithfulness, "faithfulness"))

    log_entry["answer_relevancy"] = answer_relevancy
    log_entry["answer_relevancy_pass"] = _pass(answer_relevancy, "answer_relevancy")
    log_entry["faithfulness"] = faithfulness
    log_entry["faithfulness_pass"] = _pass(faithfulness, "faithfulness")

    # ── Overall ───────────────────────────────────────────────────────────────
    layer1_pass = log_entry["retrieval"] is None or (
        log_entry["retrieval"]["recall_pass"] and log_entry["retrieval"]["mrr_pass"]
    )
    log_entry["overall_pass"] = (
        layer1_pass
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
```

- [ ] **Step 2b: Run unit tests to confirm they pass**

```bash
pytest tests/test_eval.py -v
```

Expected: `10 passed`

- [ ] **Step 2c: Smoke test — verify imports work without running the graph**

```bash
python -c "from eval.run_eval import OllamaJudge, evaluate_retrieval, run_graph; print('OK')"
```

Expected: `OK`

- [ ] **Step 2d: Run the full evaluator end-to-end**

Requires Ollama running with `qwen2.5:7b` and `nomic-embed-text`, and ChromaDB populated (`python ingest.py`).

```bash
python eval/run_eval.py
```

Expected output structure:
```
============================================================
  RMS Chatbot — RAG Evaluation (live)
  Dataset: N questions
============================================================

Building graph and running questions...
  [1/N] How do I create an EQP group?
  ...

── Layer 1: Retrieval ──────────────────────────────────
  [SKIP]  No expected_sources in dataset.
  (or PASS/FAIL rows if expected_sources present)

── Layers 2 & 3: Relevancy + Faithfulness (Ollama judge) ─
  [1/N] Relevancy: 0.XXX | Faithfulness: 0.XXX
  ...

── Results ─────────────────────────────────────────────
  [PASS/FAIL]  Answer Relevancy                   0.XXX  (>= 0.80)
  [PASS/FAIL]  Faithfulness                       0.XXX  (>= 0.70)

============================================================
  Overall: PASS/FAIL
============================================================

  Log saved → eval/eval_log.jsonl
```

If DeepEval raises a JSON parse error from the Ollama judge, check that `qwen2.5:7b` is responsive: `ollama run qwen2.5:7b "say hello"`. If the model produces malformed JSON, DeepEval falls back to a score of 0.0 — this is expected behaviour for adversarial inputs.

- [ ] **Step 3: Commit**

```bash
git add eval/run_eval.py tests/test_eval.py
git commit -m "feat: rewrite run_eval.py as live reference-free evaluator with DeepEval Ollama judge"
```
