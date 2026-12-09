# GRAG benchmark

Evaluate any RAG pipeline with the [LangSmith RAG evaluation pattern](https://docs.langchain.com/langsmith/evaluate-rag-tutorial). The benchmark runs [locally](https://docs.langchain.com/langsmith/local): it does not upload datasets, traces, or scores to LangSmith and does not require a LangSmith API key. Hugging Face and the configured model endpoints can still receive requests.

## Run it

```bash
uv sync

# Use a model ID served by your OpenAI-compatible endpoint.
export OPENAI_BASE_URL='http://localhost:8080/v1'
export OPENAI_API_KEY=local  # use a real key if the endpoint requires one
MODEL='Qwen/Qwen2.5-3B-Instruct-GGUF:Q8_0'
export RAG_SUMMARY_MODEL="$MODEL"

uv run python -m benchmark --dataset neural-bridge/rag-dataset-12000 \
  --model "$MODEL" --limit 5 --output reports/neural-bridge-5.json
```

`--limit N` indexes and scores only the first N rows of the selected split. Omit it to index and score the entire split. The runner builds one index, retrieves up to five ranked chunks per question, and sends the same chunks to generation and evaluation. Gold answers stay evaluator-side. `--output` writes run settings, macro averages, and per-question gold answers, generated answers, ranked chunks, scores, and judge explanations.

By default, `--model` is both the answer model and the judge. Use `--judge-model` to keep the judge fixed when comparing answer models. The judge endpoint must support OpenAI-compatible chat completions with structured output (`response_format.type: json_schema`). Set `RAG_JUDGE_BASE_URL` and `RAG_JUDGE_API_KEY` to override `OPENAI_BASE_URL` and `OPENAI_API_KEY` for judging only. `--judge-timeout` sets the judge HTTP timeout in seconds (default: 120); the judge client does not retry. Pipeline or judge failures do not produce a partial report.

## Hierarchical RAG

```bash
RAG_SUMMARY_MODEL="$MODEL" RAG_EMBEDDING_MODEL=text-embedding-3-small \
  uv run python -m benchmark --retriever hierarchical-rag --model "$MODEL" --limit 5 \
  --output reports/hierarchical-rag.json
```

The retriever uses text directly from the dataset's `document` or `context` column. It builds in-memory FAISS HNSW indexes, ranks document summaries first, then searches their chunks and returns up to five for generation and evaluation. No input files are needed.

Use an embedding model served by the configured OpenAI-compatible endpoint, or set `RAG_EMBEDDING_BASE_URL` and `RAG_EMBEDDING_API_KEY` for a separate embedding endpoint.
Import `ingest`, `retrieve`, and `HierarchicalStore` from `hierarchical_rag`. The implementation lives in `hierarchical_rag/src/`, with indexing and retrieval in `index.py` and FAISS persistence in `store.py`.

## Plug in your pipeline

Expose a factory that receives the corpus texts once and returns a `retrieve(question, k)` callable. Return chunk **text** in rank order, best first. The optional `generate(question, chunks)` callable receives the same top-five chunks being scored and returns the answer text. Neither callable receives gold answers.

For example, if your pipeline module exposes a LangChain-style index and a `generate_answer` function, this adapter converts retrieved documents to strings:

```python
# my_adapter.py
from my_pipeline import build_index, generate_answer


def build_retriever(documents):
    index = build_index(documents)

    def retrieve(question, k):
        return [doc.page_content for doc in index.similarity_search(question, k=k)]

    return retrieve


def generate(question, chunks):
    return generate_answer(question, chunks)
```

```bash
uv run python -m benchmark \
  --retriever my_adapter:build_retriever --generator my_adapter:generate \
  --judge-model "$MODEL" \
  --output reports/custom.json
```

Use `--model` instead of `--generator` to compare retrievers with the same built-in generator. It requests concise, self-contained answers based only on the retrieved excerpts, or an abstention if there is insufficient evidence.

### ManuIndex

Select a built-in ManuIndex variant with `--retriever manuindex-og`, `--retriever manuindex-light`, or `--retriever manuindex-shadow`. Omitting `--retriever` or passing `--retriever manuindex` selects Shadow.

Set `RAG_SUMMARY_MODEL` for the chat endpoint configured above when ingesting documents.

```bash
uv run python -m benchmark --retriever manuindex-light --model "$MODEL" --limit 5 \
  --output reports/manuindex-light.json
```

For Shadow, set `RAG_SHADOW_DATASTORE=manu_index_store` to persist its SQLite index in that directory. Reruns with the same ordered corpus and indexing model settings reuse completed documents, including after an interrupted run. Different corpora or model settings get separate database files. Use a fresh directory if the model behind an unchanged endpoint and model ID has changed. Do not run multiple builders against the same index concurrently.

```bash
RAG_SHADOW_DATASTORE=manu_index_store uv run python -m benchmark \
  --dataset neural-bridge/rag-dataset-12000 --retriever manuindex-shadow \
  --model "$MODEL" --limit 100 --output reports/neural-bridge-shadow-100.json
```

### Other datasets

Use `--dataset owner/name` with optional `--config`, `--split`, and `--revision`. The split must provide a string `document` (or `context`), `question`, and `answer` per row. Pin `--revision` and keep the split, limit, judge, and applicable generation settings fixed across comparisons.

## Metrics

| Report key | Stage | What it checks |
| --- | --- | --- |
| `contextual_recall` | Retrieval | Fraction of reference-answer facts supported by the retrieved chunks collectively. |
| `contextual_precision` | Retrieval | Mean precision at the ranks of chunks judged useful for answering as in the reference. Useful chunks score better near the top. |
| `retrieval_relevance` | Retrieval | Whether any chunk contains information related to the question, without consulting the reference. |
| `answer_correctness` | Generation | Accuracy and completeness against the reference, accepting equivalent wording. Judge grade 0–4, normalized to 0–1. |
| `answer_relevance` | Generation | Whether the answer directly addresses the question and helps answer it, without consulting the reference. |
| `groundedness` | Generation | Whether every factual claim in the answer is supported by the retrieved chunks. An explicit abstention can be grounded without being correct or helpful. |

Every run reports all six scores. Empty retrieval gets zero on the three retrieval metrics. The relevance and groundedness grades are binary per question. Scores are averaged equally across questions; terminal scores are percentages and JSON scores are on a 0–1 scale.

The JSON report records `retrieval_time_seconds` per question and `average_retrieval_time_seconds` across all scored questions. The terminal prints the average. Timing includes the retriever call and consumption of up to five ranked chunks; it excludes indexing, answer generation, and judge scoring.

Contextual recall, contextual precision, and answer correctness retain the intent of the previous DeepEval metrics, but use new judge prompts and a new correctness rubric. Re-run baselines before comparing scores; these are not interchangeable with either DeepEval scores or older lexical AR@5, F1, or generation AR scores.