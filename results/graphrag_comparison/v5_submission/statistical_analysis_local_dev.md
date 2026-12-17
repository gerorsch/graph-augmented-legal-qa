# Statistical Analysis — local dev

Tests: Wilcoxon signed-rank (paired, two-tailed), paired bootstrap mean diff (95% CI, 5000 resamples), sign test, Cliff's delta. Holm-Bonferroni correction across pairs × metrics within "overall".

## 1. Overall (all queries)

| Comparison | Metric | n | mean_A | mean_B | Δ paired | CI95 Δ | Wilcoxon p | Sign p | Cliff's δ | Holm-sig (α=0.05) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|:---:|
| B_plus_kg vs A1 — AR | — | 30 | 0.733 | 0.678 | -0.056 | [-0.189, +0.067] | 0.3525 | 1.0000 | -0.069 |  |
| B_plus_kg vs A1 — CR | — | 30 | 0.615 | 0.663 | +0.048 | [+0.007, +0.093] | 0.0332 | 0.1185 | +0.089 |  |
| B_plus_kg vs A1 — G | — | 30 | 0.683 | 0.768 | +0.085 | [-0.029, +0.212] | 0.3343 | 1.0000 | +0.060 |  |
| C_plus_kg_prose_facts vs A1 — AR | — | 30 | 0.733 | 0.689 | -0.044 | [-0.178, +0.089] | 0.4990 | 1.0000 | -0.038 |  |
| C_plus_kg_prose_facts vs A1 — CR | — | 30 | 0.615 | 0.707 | +0.093 | [+0.033, +0.163] | 0.0105 | 0.0213 | +0.159 |  |
| C_plus_kg_prose_facts vs A1 — G | — | 30 | 0.683 | 0.772 | +0.089 | [-0.093, +0.267] | 0.2868 | 0.3323 | +0.129 |  |
| V5_chunk_enriched_prose_facts vs A1 — AR | — | 30 | 0.733 | 0.756 | +0.022 | [-0.133, +0.178] | 0.8590 | 1.0000 | +0.011 |  |
| V5_chunk_enriched_prose_facts vs A1 — CR | — | 30 | 0.615 | 0.659 | +0.044 | [+0.004, +0.093] | 0.1159 | 0.2668 | +0.072 |  |
| V5_chunk_enriched_prose_facts vs A1 — G | — | 30 | 0.683 | 0.739 | +0.056 | [-0.104, +0.214] | 0.3795 | 0.7905 | +0.089 |  |

## 2. Subset: status != absent (where KG can theoretically help)

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 21 | -0.111 | [-0.286, +0.048] | 0.2084 |
| B_plus_kg vs A1 — CR | 21 | +0.058 | [+0.005, +0.122] | 0.0754 |
| B_plus_kg vs A1 — G | 21 | +0.065 | [-0.060, +0.207] | 0.4446 |
| C_plus_kg_prose_facts vs A1 — AR | 21 | -0.095 | [-0.286, +0.079] | 0.3454 |
| C_plus_kg_prose_facts vs A1 — CR | 21 | +0.132 | [+0.048, +0.222] | 0.0120 |
| C_plus_kg_prose_facts vs A1 — G | 21 | +0.226 | [+0.075, +0.396] | 0.0150 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 21 | -0.048 | [-0.238, +0.127] | 0.5541 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 21 | +0.058 | [-0.000, +0.127] | 0.1536 |
| V5_chunk_enriched_prose_facts vs A1 — G | 21 | +0.056 | [-0.124, +0.227] | 0.4148 |

## 3. By seed_coverage_status

### `ok`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 11 | -0.212 | [-0.455, +0.000] | nan |
| B_plus_kg vs A1 — CR | 11 | +0.010 | [-0.030, +0.051] | nan |
| B_plus_kg vs A1 — G | 11 | -0.108 | [-0.219, -0.023] | nan |
| C_plus_kg_prose_facts vs A1 — AR | 11 | -0.212 | [-0.424, +0.000] | nan |
| C_plus_kg_prose_facts vs A1 — CR | 11 | +0.030 | [-0.040, +0.101] | 0.4631 |
| C_plus_kg_prose_facts vs A1 — G | 11 | +0.098 | [-0.089, +0.327] | 0.4631 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 11 | -0.091 | [-0.212, +0.000] | nan |
| V5_chunk_enriched_prose_facts vs A1 — CR | 11 | +0.000 | [-0.040, +0.040] | nan |
| V5_chunk_enriched_prose_facts vs A1 — G | 11 | -0.144 | [-0.350, +0.026] | nan |

### `miss_paraphrase`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 7 | +0.095 | [+0.000, +0.286] | nan |
| B_plus_kg vs A1 — CR | 7 | +0.048 | [-0.032, +0.159] | nan |
| B_plus_kg vs A1 — G | 7 | +0.341 | [+0.095, +0.603] | nan |
| C_plus_kg_prose_facts vs A1 — AR | 7 | +0.143 | [+0.000, +0.429] | nan |
| C_plus_kg_prose_facts vs A1 — CR | 7 | +0.222 | [+0.095, +0.381] | 0.0277 |
| C_plus_kg_prose_facts vs A1 — G | 7 | +0.452 | [+0.190, +0.714] | nan |
| V5_chunk_enriched_prose_facts vs A1 — AR | 7 | +0.095 | [-0.333, +0.524] | nan |
| V5_chunk_enriched_prose_facts vs A1 — CR | 7 | +0.095 | [-0.016, +0.222] | nan |
| V5_chunk_enriched_prose_facts vs A1 — G | 7 | +0.321 | [+0.036, +0.619] | nan |

### `absent`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 9 | +0.074 | [+0.000, +0.222] | nan |
| B_plus_kg vs A1 — CR | 9 | +0.025 | [-0.025, +0.074] | nan |
| B_plus_kg vs A1 — G | 9 | +0.130 | [-0.065, +0.389] | nan |
| C_plus_kg_prose_facts vs A1 — AR | 9 | +0.074 | [+0.000, +0.222] | nan |
| C_plus_kg_prose_facts vs A1 — CR | 9 | +0.000 | [-0.037, +0.037] | nan |
| C_plus_kg_prose_facts vs A1 — G | 9 | -0.231 | [-0.620, +0.185] | nan |
| V5_chunk_enriched_prose_facts vs A1 — AR | 9 | +0.185 | [+0.000, +0.444] | nan |
| V5_chunk_enriched_prose_facts vs A1 — CR | 9 | +0.012 | [-0.025, +0.049] | nan |
| V5_chunk_enriched_prose_facts vs A1 — G | 9 | +0.057 | [-0.241, +0.372] | nan |

## 4. By relation_type (n ≥ 10)

## Notes

- Cliff's δ interpretation: |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, ≥ 0.474 large.
- Holm-Bonferroni applied across all (pair × metric) tests in section 1.
- Bootstrap CIs use 5000 resamples, percentile method, seed=42.