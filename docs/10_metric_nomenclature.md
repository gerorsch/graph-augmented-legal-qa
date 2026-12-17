# Metric nomenclature note

Context for any reader / reviewer of this project: the abbreviation **CR**
in this codebase means **Context Relevance** (TruLens / LQ-RAG paper
tradition), NOT Context Recall (RAGAS tradition). The two are different
metrics that happen to share an abbreviation in the RAG-eval literature.

| Abbrev | Our project | Other tradition |
|---|---|---|
| **CR** | Context **Relevance** (TruLens, per-chunk LLM judge) | Context **Recall** (RAGAS, claim-level, requires ground-truth answer) |
| **CP** | not used | Context Precision (RAGAS) |

Why this matters:

- LQ-RAG (Wahidur et al. 2025) defines the **AR / CR / G** triangle using
  TruLens prompts. We follow that convention literally — see
  `src/evaluation/lqrag_judge.py`. Our CR averages the TruLens
  `context_relevance_with_cot_reasons` score over the top-k chunks that
  the reranker selected.
- RAGAS-style papers (e.g. Niimi et al., Document GraphRAG for
  manufacturing, 2025) define CR as Context Recall: "do the retrieved
  chunks cover all the claims the answer needs?". This requires a
  ground-truth answer, which our local single-hop benchmark does NOT
  provide.
- For the multi-hop benchmark we DO have ground truth at the chunk-id
  level (`gold_path.source_chunk_ids`). The metric `path_recall`
  computed in `compute_recall_metrics_from_chunks` is operationally
  analogous to RAGAS Context Recall, but is reported as a separate
  field, never conflated with our judge-based CR.

Concrete operational definition of our CR:

```python
# src/evaluation/lqrag_judge.py
def context_relevance_chunks(self, query: str, chunks: List[str]) -> Tuple[float, list]:
    scores = []
    for ch in chunks:
        s, _ = self.provider.context_relevance_with_cot_reasons(
            question=query, context=ch,
        )
        scores.append(float(s))
    return sum(scores) / len(scores), per_chunk
```

Each chunk in the LLM's final context window gets one judge call,
returning a score in [0, 1]. CR for a query is the arithmetic mean.

In paper text always introduce it with the disambiguator: "Context
Relevance (CR, TruLens)". Drop the disambiguator only after the first
mention in §Evaluation.

When citing other papers that use "CR" for Context Recall, add a footnote
clarifying the distinction. See `THREATS_TO_VALIDITY.md` §O4 for full
discussion.
