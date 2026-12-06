# GRAG benchmark

Evaluate retrieval and generation with [DeepEval's RAG metrics](https://deepeval.com/tutorials/rag-qa-agent/evaluation). The metrics use an LLM judge, so they can give credit for equivalent wording rather than requiring a verbatim match.

## Run it

```bash
uv sync

# Use a model ID served by your OpenAI-compatible endpoint.
export OPENAI_BASE_URL='http://localhost:8080/v1'
export OPENAI_API_KEY=local  # use a real key if the endpoint requires one
MODEL='Qwen/Qwen2.5-3B-Instruct-GGUF:Q8_0'
export RAG_SUMMARY_MODEL="$MODEL"

uv run python -m rag_benchmark --dataset neural-bridge/rag-dataset-12000 \
  --model "$MODEL" --limit 5 --output reports/neural-bridge-5.json
```

`--limit N` indexes and scores only the first N rows of the selected split. Omit it to index and score the entire split. All scored questions share the same indexed corpus; compare runs using the same split, limit, and judge. `--output` writes macro averages and per-question gold answers, generated answers, ranked chunks, metric scores, and the judge's reasons. DeepEval can upload test cases if a Confident AI key is configured; leave it unset for a local run.

By default, `--model` serves as both the answer model and the judge. Use `--judge-model` to select a separate judge, especially when comparing answer models. The judge endpoint must support OpenAI-compatible chat completions with JSON mode. Set `RAG_JUDGE_BASE_URL` and `RAG_JUDGE_API_KEY` to override `OPENAI_BASE_URL` and `OPENAI_API_KEY` for judging only. Judge calls add runtime and may incur API costs.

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
uv run python -m rag_benchmark \
  --retriever my_adapter:build_retriever --generator my_adapter:generate \
  --judge-model "$MODEL" \
  --output reports/custom.json
```

Use `--model` instead of `--generator` to compare retrievers with the same built-in generator. It asks for concise, self-contained answers in complete sentences, based only on the retrieved excerpts. To skip answer generation, use `--retrieval-only --judge-model "$MODEL"`; this still runs both retrieval metrics.

### ManuIndex

`--retriever manuindex` uses `ManuIndex.add_document()` and `ManuIndex.search()` with a fresh in-memory datastore. Set `RAG_SUMMARY_MODEL` for the chat endpoint configured above. ManuIndex summarizes and embeds only the selected rows, even in retrieval-only mode.

```bash
uv run python -m rag_benchmark --retriever manuindex --model "$MODEL" --limit 5 \
  --output reports/manuindex.json
```

### Other datasets

Use `--dataset owner/name` with optional `--config`, `--split`, and `--revision`. The split must provide a string `document` (or `context`), `question`, and `answer` per row. Pin `--revision` and keep corpus, split, and generator settings fixed when comparing retrievers.

## Metrics

| DeepEval metric | Evaluates | What it checks |
| --- | --- | --- |
| Contextual Recall | Retrieval | How much of the reference answer is supported by the retrieved chunks. |
| Contextual Precision | Retrieval | Whether chunks that help answer the question rank ahead of irrelevant chunks. |
| Answer Correctness (G-Eval) | Generation | How accurately and completely the generated answer matches the reference, accepting equivalent wording. |

Retrieval metrics use up to five ranked chunks per question. Scores are averaged equally across questions. Terminal scores are percentages; JSON scores are on a 0–1 scale. These scores are not comparable to the old lexical AR@5, F1, or generation AR scores.