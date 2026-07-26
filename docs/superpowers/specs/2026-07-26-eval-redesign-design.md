# Eval Redesign — Live Reference-Free Evaluation

**Date:** 2026-07-26  
**Status:** Approved

## Problem

The current `run_eval.py` is a replay evaluator. It requires `capture.py` to be run first to populate `expected_answer` fields in `golden_dataset.json`, and errors out without them. This creates a two-step workflow where the chatbot's own outputs become the evaluation baseline — circular and not useful as an independent quality signal.

## Goal

A single-command evaluator that runs the graph live, judges output quality against retrieved context, and requires no pre-captured answers.

## File Changes

| File | Action |
|---|---|
| `eval/run_eval.py` | Full rewrite |
| `eval/capture.py` | Delete |
| `eval/golden_dataset.json` | Rename → `eval_dataset.json` |

`eval_dataset.json` retains `question` and `expected_sources` fields. Any existing `expected_answer` fields are ignored.

## Architecture

### Data Flow

```
load eval_dataset.json
        ↓
build_graph()
        ↓
for each question → graph.invoke() → (answer, retrieved_docs)
        ↓
collect triples: [(question, answer, [doc chunks], [doc sources])]
        ↓
Layer 1 → Layer 2 → Layer 3
        ↓
print results + append to eval/eval_log.jsonl
```

The graph is invoked once per question. Retrieved docs from that same invocation feed all three layers — no second retriever call.

### Ollama Judge

A single `OllamaJudge(DeepEvalBaseLLM)` wrapper class wraps `ChatOllama(model="qwen2.5:7b")`. Both Layer 2 and Layer 3 share this instance.

```python
class OllamaJudge(DeepEvalBaseLLM):
    def load_model(self): ...
    def generate(self, prompt: str) -> str: ...
    async def a_generate(self, prompt: str) -> str: ...
    def get_model_name(self) -> str: return "qwen2.5:7b"
```

## Evaluation Layers

### Layer 1 — Retrieval (Recall@K, MRR)

- **Metrics:** Recall@K, MRR
- **Requires:** `expected_sources` in dataset entries
- **Skipped:** automatically if no entries have `expected_sources`
- **Input:** retrieved source filenames from the graph run (no second retriever call)
- **Thresholds:** Recall@K ≥ 0.80, MRR ≥ 0.70

### Layer 2 — Answer Relevancy (DeepEval)

- **Metric:** `AnswerRelevancyMetric` from DeepEval
- **Judge:** `OllamaJudge` (local qwen2.5:7b)
- **Input:** question + live answer
- **No expected answer required**
- **Threshold:** ≥ 0.80

### Layer 3 — Faithfulness (DeepEval)

- **Metric:** `FaithfulnessMetric` from DeepEval
- **Judge:** `OllamaJudge` (local qwen2.5:7b)
- **Input:** live answer + retrieved context chunks
- **No expected answer required**
- **Threshold:** ≥ 0.70

## Output

### Console

Per-layer PASS/FAIL printed to console. Overall PASS/FAIL at the end.

```
== Layer 1: Retrieval ================
  [PASS]  Recall@4                         0.857  (>= 0.80)
  [PASS]  MRR                              0.792  (>= 0.70)

== Layer 2: Answer Relevancy =========
  [PASS]  Answer Relevancy                 0.831  (>= 0.80)

== Layer 3: Faithfulness =============
  [PASS]  Faithfulness                     0.714  (>= 0.70)

== Overall: PASS =====================
```

### eval_log.jsonl

Each run appends one JSON entry:

```json
{
  "timestamp": "2026-07-26T...",
  "dataset_size": 20,
  "llm_model": "qwen2.5:7b",
  "embed_model": "nomic-embed-text",
  "top_k": 4,
  "thresholds": {...},
  "retrieval": {"recall_at_k": 0.857, "mrr": 0.792, "n": 20, ...},
  "answer_relevancy": 0.831,         // average across all test cases
  "answer_relevancy_pass": true,
  "faithfulness": 0.714,             // average across all test cases
  "faithfulness_pass": true,
  "overall_pass": true
}
```

## Usage

```bash
python eval/run_eval.py
```

No prerequisites. Requires Ollama running locally with `qwen2.5:7b` and `nomic-embed-text` available, and ChromaDB populated via `python ingest.py`.
