# ManuIndex and Hierarchical RAG benchmark comparison: 100 cases

All three reports cover the same 100 questions and reference answers from the `neural-bridge/rag-dataset-12000` test split. Each run used `Qwen/Qwen2.5-3B-Instruct-GGUF:Q8_0` for generation and judging and supplied up to five ranked chunks per question.

| Metric | [OG](neural-bridge-og-100-full-existing-store.json) | [Shadow](neural-bridge-shadow-100.json) | [Hierarchical RAG](neural-bridge-hierarchical-rag-100.json) |
|---|---:|---:|---:|
| Average retrieval time | 16.865 s | 0.135 s | 0.614 s |
| Median retrieval time | 16.613 s | 0.132 s | 0.110 s |
| 95th-percentile retrieval time | 23.264 s | 0.184 s | 0.150 s |
| Worst retrieval time | 28.686 s | 0.678 s | 50.756 s |
| Total retrieval time | 28m 07s | 0m 14s | 1m 01s |
| Contextual recall | 100.00% | 100.00% | 97.83% |
| Contextual precision | 97.78% | 95.71% | 95.21% |
| Retrieval relevance | 97.00% | 96.00% | 91.00% |
| Answer correctness | 66.25% | 68.50% | 59.75% |
| Answer relevance | 87.00% | 87.00% | 64.00% |
| Groundedness | 71.00% | 66.00% | 49.00% |

Retrieval timing includes the retriever call and collection of ranked chunks. It excludes ingestion, generation, and judge scoring. Total retrieval time sums the 100 per-query measurements; it is not end-to-end run time. The 95th percentile uses linear interpolation over those measurements.

**Shadow offered the best speed–quality trade-off in these runs.** It had the highest answer correctness and the lowest mean and worst-case retrieval times. OG scored 5 percentage points higher on groundedness but took 16.73 s longer per query on average.

Compared with the [previous Shadow run](neural-bridge-shadow-100-old.json), mean retrieval fell from 0.729 s to 0.135 s, correctness rose 2.25 points, and groundedness rose 7 points. The embedding endpoint changed, so the speedup is not an algorithm-only comparison. The judge also changed some grades even when the retrieved chunks and generated answer were identical.

**Hierarchical RAG was fastest at the median and p95.** Its median was 22 ms lower than Shadow’s, but one 50.76 s query (report row 95) accounted for 83% of its total retrieval time. It trailed Shadow by 8.75 percentage points on correctness and 17 points on groundedness.

These are single-run, model-judged results on one test subset, not repeated-run estimates. Treat near-perfect recall cautiously: every report includes cases scored as fully recalled even when the judge marked retrieval irrelevant.
