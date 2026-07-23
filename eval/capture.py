"""
Capture real chatbot answers and save them as the golden baseline.

Workflow:
  1. python eval/capture.py          -- run all questions, save answers
  2. Review golden_dataset.json      -- edit any bad answers before eval
  3. python eval/run_eval.py         -- evaluate future runs against baseline

Each entry in golden_dataset.json will gain an `expected_answer` field
containing the actual chatbot output and an updated `expected_sources` list
from the real retrieval results.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from graph import build_graph
from state import RMSChatState


def run_graph(question: str, graph) -> tuple[str, list[str]]:
    state = RMSChatState(
        messages=[], question=question, documents=[], answer="", route=""
    )
    result = graph.invoke(state)
    sources = list({
        doc.metadata.get("source", "unknown")
        for doc in result.get("documents", [])
    })
    return result["answer"], sources


def main() -> None:
    dataset_path = Path(__file__).parent / "golden_dataset.json"
    with open(dataset_path, encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"Building graph...")
    graph = build_graph()

    print(f"Capturing answers for {len(dataset)} questions.\n")
    print("=" * 70)

    for i, item in enumerate(dataset, 1):
        question = item["question"]
        print(f"\n[{i}/{len(dataset)}] {question}")
        print("-" * 60)

        answer, sources = run_graph(question, graph)

        item["expected_answer"] = answer
        if sources:
            item["expected_sources"] = sources

        preview = answer[:200] + ("..." if len(answer) > 200 else "")
        print(f"Answer: {preview}")
        print(f"Sources: {sources}")

    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"Saved {len(dataset)} answers to {dataset_path}")
    print("\nNext steps:")
    print("  1. Review golden_dataset.json — edit any incorrect answers")
    print("  2. Run: python eval/run_eval.py")


if __name__ == "__main__":
    main()
