# A1/B Local Benchmark - legal_kg_v2_1_public_safe

Date: 2026-05-10

Dataset release: `data/releases/legal_kg_v2_1_public_safe`

Result file: `results/graphrag_comparison/legal_kg_v2_1_public_safe_local200/local_test_a1_b.json`

## Query Set

Layer 5 local queries were regenerated after the smoke audit.

| Item | Value |
|---|---:|
| Local queries generated | 200 |
| Dev queries | 29 |
| Test queries | 171 |
| Generation failures | 0 |

Relation balance in the generated 200-query set:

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
| Vector cache | `data/processed/vector_index_legal_kg_v2_1_public_safe_wahid028_gist_law_embed_fbde79c3` |

## Main Results

| Variant | n_ok | AR | CR | G | HR@3 | MRR@3 |
|---|---:|---:|---:|---:|---:|---:|
| A1 BM25+Vector | 171 | 0.961 | 0.823 | 0.790 | 0.737 | 0.611 |
| B + KG | 171 | 0.951 | 0.829 | 0.800 | 0.731 | 0.612 |

Delta B-A1:

| Metric | Delta |
|---|---:|
| AR | -0.010 |
| CR | +0.006 |
| G | +0.011 |
| HR@3 | -0.006 |
| MRR@3 | +0.001 |

## Per-Relation Results

### A1 BM25+Vector

| Relation | n | AR | CR | G | HR@3 | MRR@3 |
|---|---:|---:|---:|---:|---:|---:|
| `CITES` | 57 | 0.947 | 0.752 | 0.753 | 0.667 | 0.559 |
| `INTERPRETS` | 57 | 0.959 | 0.840 | 0.803 | 0.895 | 0.743 |
| `REFERENCES_STATUTE` | 57 | 0.977 | 0.875 | 0.813 | 0.649 | 0.532 |

### B + KG

| Relation | n | AR | CR | G | HR@3 | MRR@3 |
|---|---:|---:|---:|---:|---:|---:|
| `CITES` | 57 | 0.947 | 0.760 | 0.756 | 0.667 | 0.559 |
| `INTERPRETS` | 57 | 0.942 | 0.850 | 0.821 | 0.877 | 0.728 |
| `REFERENCES_STATUTE` | 57 | 0.965 | 0.877 | 0.824 | 0.649 | 0.550 |

## Interpretation

The public-safe KG does not produce a large retrieval win over A1. B is essentially tied on exact-anchor retrieval (`HR@3`, `MRR@3`) and slightly improves context relevance and groundedness, while slightly reducing answer relevance.

This is consistent with the design of the public-safe graph: it preserves high-precision structural relations (`CITES`, `REFERENCES_STATUTE`, `INTERPRETS`) but excludes noisier doctrine-bearing relations. The graph is useful as a provenance and anchoring layer, but this A1/B experiment does not show a strong advantage for graph augmentation on local single-hop queries.

For the dataset paper, this is a defensible baseline result: the release provides a reproducible retrieval benchmark and a validated public-safe KG, while richer graph-augmented gains should be framed as future work requiring denser doctrinal edges or the later V6/GNN layer.
