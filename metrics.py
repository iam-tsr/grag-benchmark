"""Dedicated DeepEval metrics for retrieval and answer quality."""

from deepeval.metrics import (
    GEval,
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import SingleTurnParams


def rag_metrics(judge: DeepEvalBaseLLM, *, include_generation: bool) -> list[BaseMetric]:
    metrics: list[BaseMetric] = [
        ContextualRecallMetric(model=judge, eval_mode="llm", async_mode=False),
        ContextualPrecisionMetric(model=judge, eval_mode="llm", async_mode=False),
    ]
    if include_generation:
        metrics.append(
            GEval(
                name="Answer Correctness",
                model=judge,
                async_mode=False,
                evaluation_params=[
                    SingleTurnParams.INPUT,
                    SingleTurnParams.EXPECTED_OUTPUT,
                    SingleTurnParams.ACTUAL_OUTPUT,
                ],
                evaluation_steps=[
                    "Identify the facts the expected answer gives in response to the question.",
                    "Check the actual answer for those facts. Accept equivalent wording.",
                    "Give full credit only for a complete, correct answer. Give partial credit "
                    "for correct but incomplete answers, and penalize errors and contradictions.",
                ],
            )
        )
    return metrics
