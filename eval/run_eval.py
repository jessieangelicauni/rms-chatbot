import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from deepeval import evaluate
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    HallucinationMetric,
    GEval,
)
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from graph import build_graph
from state import RMSChatState


def run_graph(question: str, graph) -> tuple[str, list[str]]:
    state = RMSChatState(
        messages=[],
        question=question,
        documents=[],
        answer="",
        route="",
    )
    result = graph.invoke(state)
    answer = result["answer"]
    context = [doc.page_content for doc in result.get("documents", [])]
    return answer, context


def main():
    dataset_path = Path(__file__).parent / "golden_dataset.json"
    with open(dataset_path) as f:
        dataset = json.load(f)

    graph = build_graph()

    rms_correctness = GEval(
        name="RMS Correctness",
        criteria=(
            "The answer correctly describes RMS procedures as they would appear "
            "in official RMS manuals. Procedure steps are in the correct order "
            "and no steps are fabricated."
        ),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.80,
    )

    metrics = [
        FaithfulnessMetric(threshold=0.85),
        AnswerRelevancyMetric(threshold=0.80),
        ContextualPrecisionMetric(threshold=0.75),
        ContextualRecallMetric(threshold=0.75),
        HallucinationMetric(threshold=0.15),
        rms_correctness,
    ]

    test_cases = []
    for item in dataset:
        answer, context = run_graph(item["question"], graph)
        test_cases.append(
            LLMTestCase(
                input=item["question"],
                actual_output=answer,
                expected_output=item["expected_answer"],
                retrieval_context=context,
                context=context,
            )
        )

    evaluate(test_cases, metrics)


if __name__ == "__main__":
    main()
