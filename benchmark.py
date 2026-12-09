"""Run a RAG pipeline against RAGMix or a compatible Hugging Face dataset."""

import argparse
import json
import os
from collections.abc import Callable, Iterable, Sequence
from importlib import import_module
from itertools import islice
from pathlib import Path
from statistics import fmean
from time import perf_counter
from uuid import uuid4

from datasets import Dataset, load_dataset
from langsmith import Client, evaluate, tracing_context
from langsmith.schemas import Example
from openai import OpenAI

from adapters import MANUINDEX_RETRIEVERS, build_hierarchical_rag, build_openai_generator
from metrics import GENERATION_KEYS, RETRIEVAL_KEYS, Judge, rag_metrics

type Retriever = Callable[[str, int], Iterable[str]]
type RetrieverFactory = Callable[[Sequence[str]], Retriever]
type Generator = Callable[[str, Sequence[str]], str]

TOP_K = 5
BUILTIN_RETRIEVERS = {**MANUINDEX_RETRIEVERS, "hierarchical-rag": build_hierarchical_rag}


def run_benchmark(
    rows: Dataset,
    build_retriever: RetrieverFactory,
    generate: Generator,
    *,
    judge: Judge,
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

    score_keys = RETRIEVAL_KEYS + GENERATION_KEYS

    def target(inputs: dict) -> dict:
        question = inputs["question"]
        started = perf_counter()
        ranked = retrieve(question, TOP_K)
        if isinstance(ranked, str):
            raise TypeError("retrieve() must return ranked chunk strings, not a single string")
        chunks = list(islice(ranked, TOP_K))
        retrieval_time_seconds = perf_counter() - started
        output = generate(question, tuple(chunks))
        if not isinstance(output, str):
            raise TypeError("generate() must return an answer string")
        return {"answer": output, "retrieved_chunks": chunks,
                "retrieval_time_seconds": retrieval_time_seconds}

    questions = rows.select_columns(["question", "answer"])
    data = (
        Example(
            id=uuid4(),
            inputs={"question": row["question"]},
            outputs={"answer": row["answer"]},
            metadata={"row": index},
        )
        for index, row in enumerate(questions)
    )

    with tracing_context(enabled=False, parent=False):
        # Default auto-batching starts a background API capability check even without uploads.
        client = Client(auto_batch_tracing=False, tracing_mode="langsmith")
        retrieve = build_retriever(list(rows[text_column]))
        result = evaluate(
            target,
            data=data,
            evaluators=rag_metrics(judge),
            client=client,
            max_concurrency=0,
            upload_runs=False,
            disable_evaluator_tracing=True,
        )

    examples = []
    for item in result:
        example, run = item["example"], item["run"]
        row = example.metadata["row"]
        if run.error or run.outputs is None:
            raise RuntimeError(f"RAG pipeline failed on row {row}: {run.error or 'no outputs'}")
        feedback = {metric.key: metric for metric in item["evaluation_results"]["results"]}
        for key in score_keys:
            metric = feedback.get(key)
            if metric is None or metric.score is None:
                detail = metric.comment if metric else "see the LangSmith evaluator error above"
                raise RuntimeError(f"{key} failed on row {row}: {detail}")
        examples.append({
            "row": row,
            "question": example.inputs["question"],
            "gold_answer": example.outputs["answer"],
            "generated_answer": run.outputs["answer"],
            "retrieved_chunks": run.outputs["retrieved_chunks"],
            "retrieval_time_seconds": run.outputs["retrieval_time_seconds"],
            "scores": {key: float(feedback[key].score) for key in score_keys},
            "reasons": {key: feedback[key].comment for key in score_keys},
        })

    if len(examples) != count:
        raise RuntimeError(f"Expected results for {count} questions, got {len(examples)}")
    return {
        "examples_scored": len(examples),
        "corpus_documents": len(rows),
        "average_retrieval_time_seconds": fmean(row["retrieval_time_seconds"] for row in examples),
        "scores": {key: fmean(row["scores"][key] for row in examples) for key in score_keys},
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
    parser.add_argument(
        "--retriever", default="manuindex",
        help="manuindex-og, manuindex-light, manuindex-shadow, hierarchical-rag, or module:factory "
             "(default: manuindex, an alias for manuindex-shadow)",
    )
    parser.add_argument("--output", type=Path, help="Write a JSON report with scores and retrieval timing")
    parser.add_argument("--judge-model", help="Judge model; defaults to --model")
    parser.add_argument("--judge-timeout", type=float, default=120,
                        help="Judge HTTP timeout in seconds (default: 120; no retries)")
    generation = parser.add_mutually_exclusive_group(required=True)
    generation.add_argument("--model", help="Chat model on the configured OpenAI-compatible endpoint")
    generation.add_argument("--generator", help="Custom generation function as module:function")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 0 < args.judge_timeout < float("inf"):
        parser.error("--judge-timeout must be positive and finite")
    judge_model = args.judge_model or args.model
    if not judge_model:
        parser.error("--judge-model is required with --generator")

    build_retriever = BUILTIN_RETRIEVERS.get(args.retriever) or _load_callable(args.retriever)
    generate = build_openai_generator(args.model) if args.model else _load_callable(args.generator)

    rows = load_dataset(args.dataset, name=args.config, split=args.split, revision=args.revision)
    with OpenAI(
        base_url=os.environ.get("RAG_JUDGE_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL", "http://localhost:8080/v1"),
        api_key=os.environ.get("RAG_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY", "local"),
        timeout=args.judge_timeout,
        max_retries=0,
    ) as client:
        report = run_benchmark(
            rows, build_retriever, generate, judge=Judge(client, judge_model), limit=args.limit,
        )
    print(f"{args.dataset}/{args.split}: {report['examples_scored']} questions, "
          f"{report['corpus_documents']} indexed documents")
    print(f"Average retrieval time: {report['average_retrieval_time_seconds']:.6f} s/query")
    for key, score in report["scores"].items():
        print(f"{key}: {score:.2%}")
    if args.output:
        report["run"] = {
            "evaluation": "langsmith-local",
            "dataset": args.dataset,
            "config": rows.info.config_name,
            "split": args.split,
            "revision": args.revision,
            "limit": args.limit,
            "retriever": args.retriever,
            "generator": args.generator,
            "model": args.model,
            "judge_model": judge_model,
            "judge_timeout_seconds": args.judge_timeout,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
