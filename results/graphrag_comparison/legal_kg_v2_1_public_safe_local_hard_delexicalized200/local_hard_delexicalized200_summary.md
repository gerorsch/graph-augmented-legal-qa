# Local Hard De-Lexicalized A1/B Summary

## Run

- release: `data/releases/legal_kg_v2_1_public_safe`
- benchmark: `local_hard_delexicalized`
- generation model: `gpt-4o-mini`
- generator/judge model for A1/B: `gpt-4o-mini`
- target queries: 200
- split: 29 dev / 171 test
- evaluated split: test

The benchmark hides the gold answer entity from the query while preserving the
gold chunk and answer entity as labels. It is intended to test retrieval under
reduced lexical overlap.

## Query Generation

| item | value |
|---|---:|
| candidates | 41,099 |
| selected queries | 200 |
| generation failures | 0 |
| delexicalization rejections | 15 |

Selected relation balance:

| relation | queries |
|---|---:|
| `INTERPRETS` | 67 |
| `REFERENCES_STATUTE` | 67 |
| `CITES` | 66 |

The generated set is balanced across the three public-safe relation families
used for this tier.

## A1/B Results

One query, `ldxv2_0017`, failed in both A1 and B because the LLM judge returned
truncated JSON after all retries. Since the same query failed in both variants,
the comparison remains paired over the remaining 170 items.

| variant | n_ok | failures | AR | CR | G | HR@3 | MRR@3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A1_bm25_vector` | 170 | 1 | 0.939 | 0.825 | 0.787 | 0.541 | 0.432 |
| `B_plus_kg` | 170 | 1 | 0.941 | 0.829 | 0.799 | 0.541 | 0.432 |
| delta B-A1 | - | - | +0.002 | +0.005 | +0.012 | +0.000 | +0.000 |

## Per-Relation Results

### A1

| relation | n | AR | CR | G | HR@3 | MRR@3 |
|---|---:|---:|---:|---:|---:|---:|
| `CITES` | 57 | 0.965 | 0.895 | 0.796 | 0.579 | 0.453 |
| `INTERPRETS` | 57 | 0.877 | 0.712 | 0.749 | 0.649 | 0.512 |
| `REFERENCES_STATUTE` | 56 | 0.976 | 0.869 | 0.816 | 0.393 | 0.330 |

### B

| relation | n | AR | CR | G | HR@3 | MRR@3 |
|---|---:|---:|---:|---:|---:|---:|
| `CITES` | 57 | 0.971 | 0.901 | 0.806 | 0.579 | 0.453 |
| `INTERPRETS` | 57 | 0.877 | 0.713 | 0.764 | 0.649 | 0.512 |
| `REFERENCES_STATUTE` | 56 | 0.976 | 0.875 | 0.828 | 0.393 | 0.330 |

## Comparison to Earlier Tiers

| benchmark | variant | AR | CR | G | HR@3 | MRR@3 |
|---|---|---:|---:|---:|---:|---:|
| `local` | A1 | 0.961 | 0.823 | 0.790 | 0.737 | 0.611 |
| `local` | B | 0.951 | 0.829 | 0.800 | 0.731 | 0.612 |
| `local_hard` | A1 | 0.959 | 0.752 | 0.738 | 0.807 | 0.665 |
| `local_hard` | B | 0.971 | 0.758 | 0.741 | 0.784 | 0.659 |
| `local_hard_delexicalized` | A1 | 0.939 | 0.825 | 0.787 | 0.541 | 0.432 |
| `local_hard_delexicalized` | B | 0.941 | 0.829 | 0.799 | 0.541 | 0.432 |

## Interpretation

The de-lexicalized tier is materially harder for exact gold-anchor retrieval.
Compared with `local_hard`, A1 HR@3 drops from 0.807 to 0.541 and MRR@3 drops
from 0.665 to 0.432. This confirms that the ordinary hard tier still contained
strong lexical shortcuts.

B does not improve HR@3 or MRR@3 over A1 on this tier, which means the current
KG expansion does not recover the hidden gold chunk more often than the baseline
retriever. However, B slightly improves answer-level and grounding metrics:
AR +0.002, CR +0.005, and G +0.012. The per-relation gains are concentrated in
grounding for `INTERPRETS` and `REFERENCES_STATUTE`.

This is a useful negative or modest-result finding: the public-safe KG provides
a clean citation/statute/interpretation backbone, but the current B retriever
does not yet exploit that backbone strongly under lexical obfuscation. This
sets up V6/GNN as the natural next method to test on the same benchmark.
