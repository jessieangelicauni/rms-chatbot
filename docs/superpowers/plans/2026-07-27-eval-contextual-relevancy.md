# Eval Contextual Relevancy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace MRR (requires ground-truth `expected_sources`) with DeepEval's `ContextualRelevancyMetric` (reference-free) as a new Layer 2 in the RAG evaluator, so retrieval-ranking quality can be scored on every question regardless of labeling.

**Architecture:** Task 1 removes MRR entirely from `eval/run_eval.py` (Layer 1 becomes Recall@K only, still ground-truth-gated as today). Task 2 adds `ContextualRelevancyMetric` as a new Layer 2, computed alongside the existing Answer Relevancy / Faithfulness metrics in `evaluate_deepeval()` using the same `OllamaJudge`, and wires it through `main()` and the log history printer.

**Tech Stack:** Python, DeepEval (`deepeval==4.1.3`, already installed via `pip install -r requirements.txt`), pytest.

## Global Constraints

- No new third-party dependencies — `deepeval` is already a declared and installed dependency.
- `ContextualRelevancyMetric` must not require `expected_output`/ground truth — verified against the installed `deepeval==4.1.3`: `ContextualRelevancyMetric(threshold: float = 0.5, model: ..., include_reason: bool = True, ...)`, and it's measured via an `LLMTestCase` built only from `input`/`actual_output`/`retrieval_context` — no `expected_output` field is set anywhere in this file.
- Reuse the existing `OllamaJudge` instance — no new judge/model wiring.
- `evaluate_retrieval()`'s ground-truth gating behavior (skipped when no dataset entries have `expected_sources`) is unchanged.
- `eval_log.jsonl` backward compatibility: `_print_log_history()` must keep reading fields via `.get(key, default)` so historical log lines (written before or after this change) don't crash the printer.
- `tests/test_eval.py` must remain runnable with `pytest tests/test_eval.py -v` (deepeval is installed; no test should require a live Ollama server or live Chroma DB — all existing tests mock `ChatOllama` and the DeepEval metric classes).

---

## Reference: current `eval/run_eval.py` (before this plan)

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
    if not graph_results:
        return 0.0, 0.0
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
    print("  " + "-" * len(header))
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

`OllamaJudge`, `run_graph`, and the `_pass`/`_status`/`_row`/`_append_log` helpers are untouched by this plan.

---

### Task 1: Remove MRR — Layer 1 becomes Recall@K only

**Files:**
- Modify: `eval/run_eval.py` (docstring, `THRESHOLD`, `evaluate_retrieval`, `main()`'s Layer 1 block and `overall_pass`, `_print_log_history`)
- Modify: `tests/test_eval.py` (remove MRR-specific tests/assertions)

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces: `evaluate_retrieval(dataset, graph_results) -> dict | None` returning `{"recall_at_k": float, "n": int}` (no `"mrr"` key); `THRESHOLD` dict without a `"mrr"` key; `log_entry["retrieval"]` in `main()` without `mrr`/`mrr_pass` keys. Task 2 builds on this trimmed state.

This is a removal, not a new-feature addition, so there's no meaningful "red" failure to chase — instead, verify the test suite stays green both before and after trimming the implementation.

- [ ] **Step 1: Update the tests to drop MRR-specific coverage**

In `tests/test_eval.py`, delete these two test functions entirely:

```python
def test_evaluate_retrieval_mrr_first_position():
    dataset = [{"question": "q", "expected_sources": ["a.docx"]}]
    result = evaluate_retrieval(dataset, [_gr(["a.docx", "b.docx"])])
    assert result["mrr"] == 1.0


def test_evaluate_retrieval_mrr_second_position():
    dataset = [{"question": "q", "expected_sources": ["b.docx"]}]
    result = evaluate_retrieval(dataset, [_gr(["a.docx", "b.docx"])])
    assert result["mrr"] == 0.5
```

And in `test_evaluate_retrieval_zero_recall`, remove the `mrr` assertion so it reads:

```python
def test_evaluate_retrieval_zero_recall():
    dataset = [{"question": "q", "expected_sources": ["a.docx"]}]
    result = evaluate_retrieval(dataset, [_gr(["c.docx"])])
    assert result["recall_at_k"] == 0.0
```

- [ ] **Step 2: Run the test suite to confirm it's still green against the old implementation**

Run: `pytest tests/test_eval.py -v`
Expected: PASS — all remaining tests pass unchanged (the implementation still computes `mrr` internally, we've just stopped asserting on it).

- [ ] **Step 3: Remove MRR from the implementation**

In `eval/run_eval.py`:

1. In the module docstring, change:
   ```
   Layer 1 — Retrieval    (Recall@K, MRR)
   ```
   to:
   ```
   Layer 1 — Retrieval    (Recall@K)
   ```

2. In `THRESHOLD`, remove the `"mrr": 0.70,` line:
   ```python
   THRESHOLD = {
       "recall_at_k": 0.80,
       "answer_relevancy": 0.80,
       "faithfulness": 0.70,
   }
   ```

3. Replace `evaluate_retrieval` with:
   ```python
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
   ```

4. In `main()`, replace the Layer 1 block:
   ```python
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
   ```

5. In `main()`, replace the `layer1_pass` line (still inside the `# ── Overall ──` block — leave the rest of that block as-is for now, Task 2 changes it further):
   ```python
       layer1_pass = log_entry["retrieval"] is None or log_entry["retrieval"]["recall_pass"]
   ```

6. Replace `_print_log_history`:
   ```python
   def _print_log_history() -> None:
       if not LOG_PATH.exists():
           return
       lines = LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
       if not lines:
           return
       print("\n── Previous runs ────────────────────────────────────────")
       header = (
           f"  {'Timestamp':<22} {'Recall@K':>8}"
           f" {'Relevancy':>10} {'Faith':>6} {'Pass?':>6}"
       )
       print(header)
       print("  " + "-" * len(header))
       for line in lines:
           e = json.loads(line)
           ret = e.get("retrieval") or {}
           recall = f"{ret.get('recall_at_k', 0):.3f}" if ret else "  n/a "
           rel = f"{e.get('answer_relevancy', 0):.3f}"
           faith = f"{e.get('faithfulness', 0):.3f}"
           passed = "YES" if e.get("overall_pass") else "NO "
           ts = e.get("timestamp", "")[:19].replace("T", " ")
           print(f"  {ts:<22} {recall:>8} {rel:>10} {faith:>6} {passed:>6}")
   ```

- [ ] **Step 4: Run the test suite to confirm it's still green after trimming**

Run: `pytest tests/test_eval.py -v`
Expected: PASS — same tests as Step 2, now passing against the trimmed implementation.

- [ ] **Step 5: Commit**

```bash
git add eval/run_eval.py tests/test_eval.py
git commit -m "refactor: remove MRR from eval — Layer 1 becomes Recall@K only"
```

---

### Task 2: Add Layer 2 — Contextual Relevancy (reference-free)

**Files:**
- Modify: `eval/run_eval.py` (docstring, `THRESHOLD`, `evaluate_deepeval`, `main()`'s Layers 2-4 block and `overall_pass`, `_print_log_history`)
- Modify: `tests/test_eval.py` (update `test_evaluate_deepeval_averages_scores`)

**Interfaces:**
- Consumes: `THRESHOLD` dict and `_print_log_history()`/`main()` state as left by Task 1 (no `mrr` anywhere).
- Produces: `evaluate_deepeval(graph_results, judge) -> tuple[float, float, float]` returning `(contextual_relevancy, answer_relevancy, faithfulness)`; `THRESHOLD["contextual_relevancy"] = 0.70`; `log_entry["contextual_relevancy"]` / `log_entry["contextual_relevancy_pass"]` top-level keys in `main()`.

- [ ] **Step 1: Write the failing test**

In `tests/test_eval.py`, replace `test_evaluate_deepeval_averages_scores` with:

```python
def test_evaluate_deepeval_averages_scores():
    from unittest.mock import patch, MagicMock

    mock_contextual = MagicMock()
    mock_contextual.score = 0.7

    mock_relevancy = MagicMock()
    mock_relevancy.score = 0.9

    mock_faithfulness = MagicMock()
    mock_faithfulness.score = 0.8

    with patch("eval.run_eval.ChatOllama"), \
         patch("deepeval.metrics.ContextualRelevancyMetric", return_value=mock_contextual), \
         patch("deepeval.metrics.AnswerRelevancyMetric", return_value=mock_relevancy), \
         patch("deepeval.metrics.FaithfulnessMetric", return_value=mock_faithfulness):
        from eval.run_eval import OllamaJudge, evaluate_deepeval
        judge = OllamaJudge()
        results = [
            {"question": "q1", "answer": "a1", "context_chunks": ["c1"], "retrieved_sources": []},
            {"question": "q2", "answer": "a2", "context_chunks": ["c2"], "retrieved_sources": []},
        ]
        contextual_relevancy, relevancy, faithfulness = evaluate_deepeval(results, judge)
        assert contextual_relevancy == 0.7
        assert relevancy == 0.9
        assert faithfulness == 0.8
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_eval.py -k test_evaluate_deepeval_averages_scores -v`
Expected: FAIL — `ValueError: not enough values to unpack (expected 3, got 2)`, since `evaluate_deepeval` still returns a 2-tuple.

- [ ] **Step 3: Implement Layer 2 and wire it through**

In `eval/run_eval.py`:

1. In the module docstring, replace the layer list:
   ```
   Layer 1 — Retrieval             (Recall@K)
   Layer 2 — Contextual Relevancy  (DeepEval ContextualRelevancyMetric, local Ollama judge)
   Layer 3 — Answer Relevancy      (DeepEval AnswerRelevancyMetric,     local Ollama judge)
   Layer 4 — Faithfulness          (DeepEval FaithfulnessMetric,        local Ollama judge)
   ```

2. In `THRESHOLD`, add the new key:
   ```python
   THRESHOLD = {
       "recall_at_k": 0.80,
       "contextual_relevancy": 0.70,
       "answer_relevancy": 0.80,
       "faithfulness": 0.70,
   }
   ```

3. Replace `evaluate_deepeval` with:
   ```python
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
   ```

4. In `main()`, replace the block from the `# ── Layers 2 & 3 ──` comment through the end of the `# ── Overall ──` block with:
   ```python
       # ── Layers 2, 3 & 4: DeepEval (Ollama judge) ────────────────────────────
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
   ```

5. Replace `_print_log_history` again to add the Contextual Relevancy column:
   ```python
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
   ```

- [ ] **Step 4: Run the test to verify it passes**

Run: `pytest tests/test_eval.py -k test_evaluate_deepeval_averages_scores -v`
Expected: PASS

- [ ] **Step 5: Run the full test file to verify no regressions**

Run: `pytest tests/test_eval.py -v`
Expected: PASS (all tests, including the ones untouched by this task)

- [ ] **Step 6: Commit**

```bash
git add eval/run_eval.py tests/test_eval.py
git commit -m "feat: add reference-free Contextual Relevancy as eval Layer 2"
```

---

## Self-Review Notes

- **Spec coverage:** MRR removal (docstring, `THRESHOLD`, `evaluate_retrieval`, `main()` Layer 1 block, `overall_pass`, `_print_log_history`) — Task 1. `ContextualRelevancyMetric` addition, reusing `OllamaJudge`, running unconditionally on every question, 3-tuple return, `main()` wiring, log schema, log-history column — Task 2. Backward-tolerant log reading (`.get(...)`) preserved in both tasks' versions of `_print_log_history`. Test updates for both removed and added coverage specified exactly, no placeholders.
- **No placeholders:** every step has complete, runnable code.
- **Type/name consistency:** `evaluate_deepeval(graph_results, judge) -> tuple[float, float, float]` is defined once in Task 2 and consumed by `main()`'s unpacking in the same task; `THRESHOLD["contextual_relevancy"]` is defined and used consistently in `evaluate_deepeval`, `_row(...)`, and `_pass(...)` calls.
