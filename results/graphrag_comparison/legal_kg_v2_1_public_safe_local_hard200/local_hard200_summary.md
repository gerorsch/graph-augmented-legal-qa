# A1/B Hard Local Benchmark - legal_kg_v2_1_public_safe

Date: 2026-05-10

Dataset release: `data/releases/legal_kg_v2_1_public_safe`

Result file: `results/graphrag_comparison/legal_kg_v2_1_public_safe_local_hard200/local_hard_test_a1_b.json`

## Query Set

Hard local queries were generated from the same public-safe triple pool as the
local benchmark, but with a prompt asking for explanatory, interpretive,
conditional, or procedural questions rather than direct lookup questions.

| Item | Value |
|---|---:|
| Hard local queries generated | 200 |
| Dev queries | 29 |
| Test queries | 171 |
| Generation failures | 0 |

Generated relation balance:

| Relation | n |
|---|---:|
| `INTERPRETS` | 67 |
| `REFERENCES_STATUTE` | 67 |
| `CITES` | 66 |

Test split relation balance:

| Relation | n |
|---|---:|
| `CITES` | 57 |
| `INTERPRETS` | 57 |
| `REFERENCES_STATUTE` | 57 |

## Benchmark Configuration

| Field | Value |
|---|---|
| Split | `test` |
| Test queries | 171 |
| Generator | `gpt-4o-mini` |
| Judge | `gpt-4o-mini` |
| Embedding model | `wahid028/GIST-Law-Embed` |
| Reranker | `BAAI/bge-reranker-large` |
| Max new tokens | 224 |
| Vector cache | `data/processed/vector_index_legal_kg_v2_1_public_safe_wahid028_gist_law_embed_fbde79c3` |

## Main Results

| Variant | n_ok | AR | CR | G | HR@3 | MRR@3 |
|---|---:|---:|---:|---:|---:|---:|
| A1 BM25+Vector | 171 | 0.959 | 0.752 | 0.738 | 0.807 | 0.665 |
| B + KG | 171 | 0.971 | 0.758 | 0.741 | 0.784 | 0.659 |

Delta B-A1:

| Metric | Delta |
|---|---:|
| AR | +0.012 |
| CR | +0.005 |
| G | +0.003 |
| HR@3 | -0.023 |
| MRR@3 | -0.006 |

## Per-Relation Results

### A1 BM25+Vector

| Relation | n | AR | CR | G | HR@3 | MRR@3 |
|---|---:|---:|---:|---:|---:|---:|
| `CITES` | 57 | 0.971 | 0.682 | 0.715 | 0.737 | 0.599 |
| `INTERPRETS` | 57 | 0.982 | 0.791 | 0.751 | 0.912 | 0.763 |
| `REFERENCES_STATUTE` | 57 | 0.924 | 0.784 | 0.748 | 0.772 | 0.632 |

### B + KG

| Relation | n | AR | CR | G | HR@3 | MRR@3 |
|---|---:|---:|---:|---:|---:|---:|
| `CITES` | 57 | 0.977 | 0.684 | 0.729 | 0.737 | 0.599 |
| `INTERPRETS` | 57 | 1.000 | 0.788 | 0.733 | 0.860 | 0.746 |
| `REFERENCES_STATUTE` | 57 | 0.936 | 0.801 | 0.762 | 0.754 | 0.632 |

## Comparison With Local Benchmark

The hard local tier did not reduce exact-anchor retrieval difficulty. A1
improved from `HR@3=0.737` and `MRR@3=0.611` on the ordinary local benchmark to
`HR@3=0.807` and `MRR@3=0.665` on the hard local benchmark.

The likely reason is lexical anchoring: the hard-query prompt often mentions
the target case/statute and another doctrinal anchor, which gives BM25+Vector
strong retrieval signals even though the question itself asks for a more
complex explanation.

## Interpretation

B improves judge-scored answer relevance, context relevance, and groundedness
slightly, but reduces exact gold-anchor retrieval. The KG channel therefore
does not provide a strong local retrieval advantage in this public-safe graph
configuration.

This experiment partially answers the query-simplicity concern. More complex
wording alone is not enough to expose a graph advantage if the query still
contains explicit entity anchors. A better stress test would use relation-aware
or partially de-lexicalized queries that preserve the gold answer while
removing some exact case/statute names from the question.
