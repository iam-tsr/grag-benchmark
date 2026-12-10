# ManuIndex and Hierarchical RAG benchmark comparison: 100 cases

All four reports cover the same 100 questions and reference answers from the `neural-bridge/rag-dataset-12000` test split. Each run used `Qwen/Qwen2.5-3B-Instruct-GGUF:Q8_0` for generation and judging and supplied up to five ranked chunks per question.

| Metric | [OG](neural-bridge-og-100-full-existing-store.json) | [Shadow](neural-bridge-shadow-100.json) | [Light](neural-bridge-light-100-full-existing-store.json) | [Hierarchical RAG](neural-bridge-hierarchical-rag-100.json) |
|---|---:|---:|---:|---:|
| Average retrieval time | 16.865 s | 0.729 s | 0.699 s | 0.614 s |
| Median retrieval time | 16.613 s | 0.616 s | 0.635 s | 0.110 s |
| 95th-percentile retrieval time | 23.264 s | 1.478 s | 1.396 s | 0.150 s |
| Worst retrieval time | 28.686 s | 1.630 s | 1.564 s | 50.756 s |
| Total retrieval time | 28m 07s | 1m 13s | 1m 10s | 1m 01s |
| Contextual recall | 100.00% | 100.00% | 99.60% | 97.83% |
| Contextual precision | 97.78% | 96.70% | 93.25% | 95.21% |
| Retrieval relevance | 97.00% | 97.00% | 97.00% | 91.00% |
| Answer correctness | 66.25% | 66.25% | 57.50% | 59.75% |
| Answer relevance | 87.00% | 85.00% | 70.00% | 64.00% |
| Groundedness | 71.00% | 59.00% | 37.00% | 49.00% |

Retrieval timing includes the retriever call and collection of ranked chunks. It excludes ingestion, generation, and judge scoring. Total retrieval time sums the 100 per-query measurements; it is not end-to-end run time. The 95th percentile uses linear interpolation over those measurements.

**Shadow offered the best speed–quality trade-off in these runs.** It matched OG on answer correctness at about 1/23 of OG’s average retrieval latency. OG improved groundedness by 12 percentage points at a cost of 16.14 s more retrieval time per query.

**Hierarchical RAG was fastest on typical queries.** Its median was 5.6× faster than Shadow’s, but one 50.76 s query (report row 95) accounted for 83% of its total retrieval time. It trailed Shadow on all six quality metrics. Compared with Light, it gained 2.25 percentage points in correctness and 12 points in groundedness, but lost 6 points on both relevance metrics.

**Light saved about 30 ms per query on average versus Shadow**, but was slower at the median and scored 8.75 points lower on correctness and 22 points lower on groundedness.

These are single-run, model-judged results on one test subset, not repeated-run estimates. Treat near-perfect recall cautiously: every report includes cases scored as fully recalled even when the judge marked retrieval irrelevant.
