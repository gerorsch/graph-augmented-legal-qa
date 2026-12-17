# Statistical Analysis — multihop test

Tests: Wilcoxon signed-rank (paired, two-tailed), paired bootstrap mean diff (95% CI, 5000 resamples), sign test, Cliff's delta.

**Holm correction is reported in two columns** to distinguish the exploratory all-pairs family from the pre-registered hypothesis set (B4 fix):
- `Holm (all)`: applied to every (config × metric) overall pair.
- `Holm (pre-reg)`: applied to the pre-registered family only (C, V5_full, V5_lite vs A1 on AR/CR/G — see v5_design.md).

## 1. Overall (all queries)

| Comparison | Metric | n | mean_A | mean_B | Δ paired | CI95 Δ | Wilcoxon p | Sign p | Cliff's δ | Holm (all) | Holm (pre-reg) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|:---:|:---:|
| B_kg_expanded vs A1 — AR | — | 41 | 0.870 | 0.862 | -0.008 | [-0.106, +0.089] | 0.7213 | 1.0000 | -0.021 |  | — |
| B_kg_expanded vs A1 — CR | — | 41 | 0.472 | 0.477 | +0.005 | [-0.033, +0.043] | 0.9199 | 0.6476 | +0.005 |  | — |
| B_kg_expanded vs A1 — G | — | 41 | 0.561 | 0.576 | +0.015 | [-0.060, +0.093] | 0.6807 | 0.4731 | +0.027 |  | — |
| B_kg_expanded vs A1 — entity_recall | — | 41 | 0.309 | 0.333 | +0.024 | [-0.008, +0.065] | nan | 0.3750 | +0.050 |  | — |
| B_kg_expanded vs A1 — path_recall | — | 41 | 0.211 | 0.325 | +0.114 | [+0.049, +0.191] | 0.0077 | 0.0039 | +0.173 |  | — |
| B_kg_expanded vs A1 — relation_recall | — | 41 | 0.024 | 0.024 | +0.000 | [+0.000, +0.000] | nan | nan | +0.000 |  | — |
| B_plus_kg vs A1 — AR | — | 41 | 0.870 | 0.878 | +0.008 | [-0.049, +0.073] | 0.9165 | 1.0000 | +0.003 |  | — |
| B_plus_kg vs A1 — CR | — | 41 | 0.472 | 0.488 | +0.016 | [-0.014, +0.049] | 0.3392 | 0.6636 | +0.023 |  | — |
| B_plus_kg vs A1 — G | — | 41 | 0.561 | 0.583 | +0.022 | [-0.037, +0.087] | 0.8202 | 1.0000 | +0.035 |  | — |
| B_plus_kg vs A1 — entity_recall | — | 41 | 0.309 | 0.325 | +0.016 | [-0.016, +0.049] | nan | 0.6250 | +0.032 |  | — |
| B_plus_kg vs A1 — path_recall | — | 41 | 0.211 | 0.313 | +0.102 | [+0.049, +0.163] | 0.0077 | 0.0039 | +0.166 |  | — |
| B_plus_kg vs A1 — relation_recall | — | 41 | 0.024 | 0.012 | -0.012 | [-0.037, +0.000] | nan | 1.0000 | -0.024 |  | — |
| C_plus_kg_prose_facts vs A1 — AR | — | 41 | 0.870 | 0.878 | +0.008 | [-0.106, +0.122] | 0.9645 | 1.0000 | +0.003 |  |  |
| C_plus_kg_prose_facts vs A1 — CR | — | 41 | 0.472 | 0.509 | +0.038 | [-0.000, +0.076] | 0.0714 | 0.1078 | +0.076 |  |  |
| C_plus_kg_prose_facts vs A1 — G | — | 41 | 0.561 | 0.643 | +0.081 | [-0.020, +0.184] | 0.1982 | 0.8506 | +0.133 |  |  |
| C_plus_kg_prose_facts vs A1 — entity_recall | — | 41 | 0.309 | 0.528 | +0.220 | [+0.130, +0.325] | 0.0003 | 0.0004 | +0.334 | ✓ | ✓ |
| C_plus_kg_prose_facts vs A1 — path_recall | — | 41 | 0.211 | 0.293 | +0.081 | [+0.033, +0.138] | 0.0180 | 0.0156 | +0.147 |  |  |
| C_plus_kg_prose_facts vs A1 — relation_recall | — | 41 | 0.024 | 0.293 | +0.268 | [+0.171, +0.378] | 0.0002 | 0.0000 | +0.421 | ✓ | ✓ |
| V5_chunk_enriched_prose_facts vs A1 — AR | — | 41 | 0.870 | 0.837 | -0.033 | [-0.163, +0.089] | 0.6661 | 0.7744 | -0.030 |  |  |
| V5_chunk_enriched_prose_facts vs A1 — CR | — | 41 | 0.472 | 0.518 | +0.046 | [+0.008, +0.084] | 0.0656 | 0.0755 | +0.104 |  |  |
| V5_chunk_enriched_prose_facts vs A1 — G | — | 41 | 0.561 | 0.562 | +0.001 | [-0.080, +0.085] | 0.8627 | 1.0000 | +0.005 |  |  |
| V5_chunk_enriched_prose_facts vs A1 — entity_recall | — | 41 | 0.309 | 0.390 | +0.081 | [+0.024, +0.146] | 0.0144 | 0.0215 | +0.133 |  |  |
| V5_chunk_enriched_prose_facts vs A1 — path_recall | — | 41 | 0.211 | 0.317 | +0.106 | [+0.049, +0.171] | 0.0077 | 0.0039 | +0.180 |  |  |
| V5_chunk_enriched_prose_facts vs A1 — relation_recall | — | 41 | 0.024 | 0.110 | +0.085 | [+0.024, +0.159] | 0.0277 | 0.0312 | +0.148 |  |  |
| V5_lite_chunk_enriched vs A1 — AR | — | 41 | 0.870 | 0.854 | -0.016 | [-0.130, +0.098] | 0.7557 | 1.0000 | -0.024 |  |  |
| V5_lite_chunk_enriched vs A1 — CR | — | 41 | 0.472 | 0.501 | +0.030 | [-0.011, +0.070] | 0.2796 | 0.4421 | +0.061 |  |  |
| V5_lite_chunk_enriched vs A1 — G | — | 41 | 0.561 | 0.542 | -0.020 | [-0.109, +0.068] | 0.7210 | 0.5413 | -0.023 |  |  |
| V5_lite_chunk_enriched vs A1 — entity_recall | — | 41 | 0.309 | 0.390 | +0.081 | [+0.024, +0.146] | 0.0144 | 0.0215 | +0.133 |  |  |
| V5_lite_chunk_enriched vs A1 — path_recall | — | 41 | 0.211 | 0.317 | +0.106 | [+0.049, +0.171] | 0.0077 | 0.0039 | +0.180 |  |  |
| V5_lite_chunk_enriched vs A1 — relation_recall | — | 41 | 0.024 | 0.110 | +0.085 | [+0.024, +0.159] | 0.0277 | 0.0312 | +0.148 |  |  |

## 2. Subset: status != absent (where KG can theoretically help)

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_kg_expanded vs A1 — AR | 41 | -0.008 | [-0.106, +0.089] | 0.7213 |
| B_kg_expanded vs A1 — CR | 41 | +0.005 | [-0.033, +0.043] | 0.9199 |
| B_kg_expanded vs A1 — G | 41 | +0.015 | [-0.060, +0.093] | 0.6807 |
| B_kg_expanded vs A1 — entity_recall | 41 | +0.024 | [-0.008, +0.065] | nan |
| B_kg_expanded vs A1 — path_recall | 41 | +0.114 | [+0.049, +0.191] | 0.0077 |
| B_kg_expanded vs A1 — relation_recall | 41 | +0.000 | [+0.000, +0.000] | nan |
| B_plus_kg vs A1 — AR | 41 | +0.008 | [-0.049, +0.073] | 0.9165 |
| B_plus_kg vs A1 — CR | 41 | +0.016 | [-0.014, +0.049] | 0.3392 |
| B_plus_kg vs A1 — G | 41 | +0.022 | [-0.037, +0.087] | 0.8202 |
| B_plus_kg vs A1 — entity_recall | 41 | +0.016 | [-0.016, +0.049] | nan |
| B_plus_kg vs A1 — path_recall | 41 | +0.102 | [+0.049, +0.163] | 0.0077 |
| B_plus_kg vs A1 — relation_recall | 41 | -0.012 | [-0.037, +0.000] | nan |
| C_plus_kg_prose_facts vs A1 — AR | 41 | +0.008 | [-0.106, +0.122] | 0.9645 |
| C_plus_kg_prose_facts vs A1 — CR | 41 | +0.038 | [-0.000, +0.076] | 0.0714 |
| C_plus_kg_prose_facts vs A1 — G | 41 | +0.081 | [-0.020, +0.184] | 0.1982 |
| C_plus_kg_prose_facts vs A1 — entity_recall | 41 | +0.220 | [+0.130, +0.325] | 0.0003 |
| C_plus_kg_prose_facts vs A1 — path_recall | 41 | +0.081 | [+0.033, +0.138] | 0.0180 |
| C_plus_kg_prose_facts vs A1 — relation_recall | 41 | +0.268 | [+0.171, +0.378] | 0.0002 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 41 | -0.033 | [-0.163, +0.089] | 0.6661 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 41 | +0.046 | [+0.008, +0.084] | 0.0656 |
| V5_chunk_enriched_prose_facts vs A1 — G | 41 | +0.001 | [-0.080, +0.085] | 0.8627 |
| V5_chunk_enriched_prose_facts vs A1 — entity_recall | 41 | +0.081 | [+0.024, +0.146] | 0.0144 |
| V5_chunk_enriched_prose_facts vs A1 — path_recall | 41 | +0.106 | [+0.049, +0.171] | 0.0077 |
| V5_chunk_enriched_prose_facts vs A1 — relation_recall | 41 | +0.085 | [+0.024, +0.159] | 0.0277 |
| V5_lite_chunk_enriched vs A1 — AR | 41 | -0.016 | [-0.130, +0.098] | 0.7557 |
| V5_lite_chunk_enriched vs A1 — CR | 41 | +0.030 | [-0.011, +0.070] | 0.2796 |
| V5_lite_chunk_enriched vs A1 — G | 41 | -0.020 | [-0.109, +0.068] | 0.7210 |
| V5_lite_chunk_enriched vs A1 — entity_recall | 41 | +0.081 | [+0.024, +0.146] | 0.0144 |
| V5_lite_chunk_enriched vs A1 — path_recall | 41 | +0.106 | [+0.049, +0.171] | 0.0077 |
| V5_lite_chunk_enriched vs A1 — relation_recall | 41 | +0.085 | [+0.024, +0.159] | 0.0277 |

## 3. By seed_coverage_status

## 4. By relation_type (n ≥ 10)

### `?`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|

## Notes

- Cliff's δ interpretation: |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, ≥ 0.474 large.
- Holm-Bonferroni applied across all (pair × metric) tests in section 1.
- Bootstrap CIs use 5000 resamples, percentile method, seed=42.