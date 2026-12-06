"""Run a RAG pipeline against RAGMix or a compatible Hugging Face dataset."""

import argparse
import json
import os
from collections.abc import Callable, Iterable, Sequence
from importlib import import_module
from itertools import islice
from pathlib import Path
from statistics import fmean

from datasets import Dataset, load_dataset
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.models import DeepEvalBaseLLM, LocalModel
from deepeval.test_case import LLMTestCase

from adapters import build_manuindex, build_openai_generator
from metrics import rag_metrics

type Retriever = Callable[[str, int], Iterable[str]]
type RetrieverFactory = Callable[[Sequence[str]], Retriever]
type Generator = Callable[[str, Sequence[str]], str]

TOP_K = 5


def run_benchmark(
    rows: Dataset,
    build_retriever: RetrieverFactory,
    generate: Generator | None = None,
    *,
    judge: DeepEvalBaseLLM,
    limit: int | None = None,
) -> dict:
    """Index and score the first `limit` rows, or the whole split if unset."""
    columns = set(rows.column_names)
    text_column = "document" if "document" in columns else "context"
    if missing := {text_column, "question", "answer"} - columns:
        raise ValueError(f"Dataset is missing columns: {', '.join(sorted(missing))}")
    count = len(rows) if limit is None else min(limit, len(rows))
    if count <= 0:
        raise ValueError("The benchmark requires at least one question")
    if count < len(rows):
        rows = rows.select(range(count))

    metrics = rag_metrics(judge, include_generation=generate is not None)

    retrieve = build_retriever(list(rows[text_column]))
    cases = []
    questions = rows.select_columns(["question", "answer"])
    for index, row in enumerate(questions):
        question = row["question"]
        ranked = retrieve(question, TOP_K)
        if isinstance(ranked, str):
            raise TypeError("retrieve() must return ranked chunk strings, not a single string")
        chunks = list(islice(ranked, TOP_K))
        output = generate(question, tuple(chunks)) if generate is not None else None
        if generate is not None and not isinstance(output, str):
            raise TypeError("generate() must return an answer string")
        cases.append(LLMTestCase(
            name=f"row-{index}",
            input=question,
            expected_output=row["answer"],
            actual_output=output,
            retrieval_context=chunks,
            additional_metadata={"row": index},
        ))

    result = evaluate(
        test_cases=cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
        cache_config=CacheConfig(write_cache=False),
        display_config=DisplayConfig(print_results=False, show_indicator=False, inspect_after_run=False),
    )
    examples = []
    for case in result.test_results:
        metric_data = case.metrics_data or []
        examples.append({
            **case.metadata,
            "question": case.input,
            "gold_answer": case.expected_output,
            "generated_answer": case.actual_output,
            "retrieved_chunks": case.retrieval_context,
            "scores": {metric.name: metric.score for metric in metric_data},
            "reasons": {metric.name: metric.reason for metric in metric_data},
        })

    return {
        "examples_scored": len(examples),
        "corpus_documents": len(rows),
        "scores": {metric.__name__: fmean(row["scores"][metric.__name__] for row in examples) for metric in metrics},
        "examples": examples,
    }


def _load_callable(spec: str) -> Callable:
    module, separator, name = spec.partition(":")
    if not separator or not module or not name:
        raise ValueError(f"Expected module:function, got {spec!r}")
    target = getattr(import_module(module), name)
    if not callable(target):
        raise TypeError(f"{spec!r} is not callable")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="iam-tsr/ragmix", help="Hugging Face dataset ID")
    parser.add_argument("--config", help="Dataset configuration, if not inferred")
    parser.add_argument("--split", default="test", help="Dataset split (default: test)")
    parser.add_argument("--revision", help="Dataset revision to pin for repeatable runs")
    parser.add_argument("--limit", type=int, help="Index and score only the first N rows")
    parser.add_argument("--retriever", default="manuindex", help="manuindex, or module:factory (default: manuindex)")
    parser.add_argument("--output", type=Path, help="Write a JSON report with aggregate and per-question scores")
    parser.add_argument("--judge-model", help="DeepEval judge model; defaults to --model")
    generation = parser.add_mutually_exclusive_group(required=True)
    generation.add_argument("--model", help="Chat model on the configured OpenAI-compatible endpoint")
    generation.add_argument("--generator", help="Custom generation function as module:function")
    generation.add_argument("--retrieval-only", action="store_true", help="Skip generation scoring")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    judge_model = args.judge_model or args.model
    if not judge_model:
        parser.error("--judge-model is required with --retrieval-only or --generator")

    judge = LocalModel(
        model=judge_model,
        base_url=os.environ.get("RAG_JUDGE_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL", "http://localhost:8080/v1"),
        api_key=os.environ.get("RAG_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY", "local"),
        temperature=0,
        generation_kwargs={"response_format": {"type": "json_object"}},
    )

    builtin_retrievers = {"manuindex": build_manuindex}
    build_retriever = builtin_retrievers.get(args.retriever) or _load_callable(args.retriever)
    generate = None
    if args.model:
        generate = build_openai_generator(args.model)
    elif args.generator:
        generate = _load_callable(args.generator)

    rows = load_dataset(args.dataset, name=args.config, split=args.split, revision=args.revision)
    report = run_benchmark(rows, build_retriever, generate, judge=judge, limit=args.limit)
    print(f"{args.dataset}/{args.split}: {report['examples_scored']} questions, "
          f"{report['corpus_documents']} indexed documents")
    for key, score in report["scores"].items():
        print(f"{key}: {score:.2%}")
    if args.output:
        report["run"] = {
            "dataset": args.dataset,
            "config": rows.info.config_name,
            "split": args.split,
            "revision": args.revision,
            "retriever": args.retriever,
            "generator": args.generator,
            "model": args.model,
            "judge_model": judge_model,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
