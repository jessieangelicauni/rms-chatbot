# Replace MRR with Reference-Free Contextual Relevancy

**Date:** 2026-07-27
**Status:** Approved

## Problem

`evaluate_retrieval()` in `eval/run_eval.py:85-110` computes MRR (Mean Reciprocal Rank) as the reciprocal rank of the first `retrieved_source` that appears in `item["expected_sources"]`. This requires human-labeled ground truth per question. When a dataset entry has no `expected_sources`, MRR (and Recall@K) is silently skipped entirely (`eval/run_eval.py:89-92`) — true for every entry today, since `eval/eval_dataset.json` is currently empty.

This is a blind spot in an evaluator whose stated purpose (per the 2026-07-26 eval redesign) is to be reference-free: a metric that can only run when someone has hand-labeled expected sources contradicts that goal, and silently produces no retrieval-ranking signal at all when labels are absent.

## Goal

Replace MRR with a retrieval-ranking-quality signal that needs no ground truth, runs on every dataset question regardless of labeling, and reuses the evaluator's existing local-LLM judge infrastructure.

## Approach

Drop MRR. Add DeepEval's `ContextualRelevancyMetric` — it judges, via LLM, what fraction of a question's retrieved context is actually relevant to that question. It needs only `input` (question) and `retrieval_context` (retrieved chunks) — no `expected_output` — unlike `ContextualPrecisionMetric`/`ContextualRecallMetric`, which both require ground truth. This is confirmed against the installed `deepeval==4.1.3`:

```python
ContextualRelevancyMetric(threshold: float = 0.5, model: ..., include_reason: bool = True, ...)
```

It reuses the `OllamaJudge` instance already wired up for `AnswerRelevancyMetric` and `FaithfulnessMetric`, and runs unconditionally for every question (not gated behind `expected_sources`), since it doesn't need labels.

## Layer Renumbering

| Layer | Metric | Ground truth required? | Gated? |
|---|---|---|---|
| 1 — Retrieval | Recall@K | Yes (`expected_sources`) | Yes — skipped if no entries have `expected_sources`, unchanged from today |
| 2 — Contextual Relevancy | `ContextualRelevancyMetric` | **No** | No — runs on every question |
| 3 — Answer Relevancy | `AnswerRelevancyMetric` | No | No (unchanged) |
| 4 — Faithfulness | `FaithfulnessMetric` | No | No (unchanged) |

MRR is removed, not replaced 1:1 within Layer 1 — Recall@K is the only metric left in Layer 1, and it stays exactly as-is (still requires and is gated on `expected_sources`). The new metric is inserted as its own layer between Retrieval and Answer Relevancy.

## Code Changes — `eval/run_eval.py`

### Module docstring (lines 1-12)

Update the layer list:
```
Layer 1 — Retrieval             (Recall@K)
Layer 2 — Contextual Relevancy  (DeepEval ContextualRelevancyMetric, local Ollama judge)
Layer 3 — Answer Relevancy      (DeepEval AnswerRelevancyMetric,    local Ollama judge)
Layer 4 — Faithfulness          (DeepEval FaithfulnessMetric,       local Ollama judge)
```

### `THRESHOLD` dict (lines 31-36)

Remove `"mrr": 0.70`. Add `"contextual_relevancy": 0.70` (matches the faithfulness bar).

### `evaluate_retrieval()` (lines 85-110)

Remove `mrr_scores` computation and the `rr = next(...)` block entirely. Returned dict keeps only `recall_at_k` and `n`. Function behavior (gating on `expected_sources`, returning `None` when no items qualify) is otherwise unchanged.

### `evaluate_deepeval()` (lines 116-150)

Instantiate a third metric:
```python
contextual_relevancy_metric = ContextualRelevancyMetric(
    threshold=THRESHOLD["contextual_relevancy"], model=judge
)
```
Measure it in the same per-item loop using the same `test_case` already built (it already carries `input` and `retrieval_context`, which is all this metric needs). Collect a third score list. Update the per-item progress print to show all three scores. Return a 3-tuple `(contextual_relevancy, answer_relevancy, faithfulness)` instead of the current 2-tuple, each rounded to 4 decimals as today.

### `main()` (lines 205-283)

- Unpack the 3-tuple from `evaluate_deepeval()`.
- Add a "Layer 2: Contextual Relevancy" print section (own header + `_row(...)` call), positioned after the Layer 1 retrieval section and before the (renumbered) Layer 3/4 section.
- Rename the existing "Layers 2 & 3" print header to "Layers 3 & 4: Answer Relevancy + Faithfulness".
- `log_entry` gains top-level `contextual_relevancy` and `contextual_relevancy_pass` keys, following the exact flat pattern already used for `answer_relevancy`/`answer_relevancy_pass`.
- `retrieval` sub-dict in `log_entry` drops `mrr`/`mrr_pass` (only `recall_at_k`, `n`, `recall_pass` remain, matching `evaluate_retrieval()`'s reduced return value).
- `overall_pass` computation: `layer1_pass` keeps its current shape but now only checks `recall_pass` (since `mrr_pass` no longer exists); `contextual_relevancy_pass` is added to the final `and` chain alongside `answer_relevancy_pass` and `faithfulness_pass`, unconditionally (matching how those two are already never gated).

### `_print_log_history()` (lines 177-199)

Drop the `MRR` column. Add a `Ctx.Rel` column reading `e.get("contextual_relevancy", 0)` (tolerant of older log lines written before this change, which won't have the key — matches the file's existing `.get(...)` pattern for backward-tolerant reads). Old log lines that do have an `mrr` key are simply not read for that field anymore; no migration of `eval_log.jsonl` is performed or required.

## Testing — `tests/test_eval.py`

- Remove `test_evaluate_retrieval_mrr_first_position` and `test_evaluate_retrieval_mrr_second_position` (MRR-specific, no longer applicable).
- Remove the `assert result["mrr"] == 0.0` line from `test_evaluate_retrieval_zero_recall` (keep the rest of that test — it still validates `recall_at_k == 0.0`).
- Update `test_evaluate_deepeval_averages_scores`: add a mocked `ContextualRelevancyMetric` (e.g. `mock_contextual = MagicMock(); mock_contextual.score = 0.7`) to the `patch(...)` block alongside the existing `AnswerRelevancyMetric`/`FaithfulnessMetric` mocks, and update the call/assertion to unpack and check all three returned scores.
- No other test files are affected — this change is scoped entirely to `eval/run_eval.py` and its direct test file.
- `deepeval` is now installed in the dev environment (`pip install -r requirements.txt`, confirmed working: 41/41 tests passing before this change), so these tests run for real, not "correct on paper."

## Out of Scope

- Recall@K's ground-truth requirement and gating behavior are unchanged.
- `eval/eval_dataset.json` being empty is a separate, pre-existing data problem, not addressed here.
- No changes to `graph.py`, `ingest.py`, or any file outside `eval/run_eval.py` and `tests/test_eval.py`.
