# Statistical Analysis — local dev

Tests: Wilcoxon signed-rank (paired, two-tailed), paired bootstrap mean diff (95% CI, 5000 resamples), sign test, Cliff's delta. Holm-Bonferroni correction across pairs × metrics within "overall".

## 1. Overall (all queries)

| Comparison | Metric | n | mean_A | mean_B | Δ paired | CI95 Δ | Wilcoxon p | Sign p | Cliff's δ | Holm-sig (α=0.05) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|:---:|
| B_plus_kg vs A1 — AR | — | 30 | 0.722 | 0.689 | -0.033 | [-0.156, +0.078] | 0.7837 | 1.0000 | -0.031 |  |
| B_plus_kg vs A1 — CR | — | 30 | 0.630 | 0.644 | +0.015 | [-0.019, +0.052] | 0.6293 | 1.0000 | +0.013 |  |
| B_plus_kg vs A1 — G | — | 30 | 0.676 | 0.649 | -0.027 | [-0.144, +0.090] | 0.7404 | 1.0000 | -0.019 |  |
| C_plus_kg_prose_facts vs A1 — AR | — | 30 | 0.722 | 0.800 | +0.078 | [-0.056, +0.222] | 0.2787 | 0.5811 | +0.103 |  |
| C_plus_kg_prose_facts vs A1 — CR | — | 30 | 0.630 | 0.719 | +0.089 | [+0.033, +0.148] | 0.0060 | 0.0490 | +0.193 | ✓ |
| C_plus_kg_prose_facts vs A1 — G | — | 30 | 0.676 | 0.756 | +0.081 | [-0.036, +0.212] | 0.3046 | 0.5034 | +0.148 |  |

## 2. Subset: status != absent (where KG can theoretically help)

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 21 | -0.048 | [-0.190, +0.079] | 0.4838 |
| B_plus_kg vs A1 — CR | 21 | +0.026 | [-0.016, +0.069] | 0.3739 |
| B_plus_kg vs A1 — G | 21 | +0.048 | [-0.065, +0.179] | 0.6101 |
| C_plus_kg_prose_facts vs A1 — AR | 21 | +0.143 | [-0.000, +0.302] | 0.1551 |
| C_plus_kg_prose_facts vs A1 — CR | 21 | +0.122 | [+0.048, +0.196] | 0.0083 |
| C_plus_kg_prose_facts vs A1 — G | 21 | +0.120 | [-0.031, +0.294] | 0.3560 |

## 3. By seed_coverage_status

### `ok`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 11 | -0.121 | [-0.333, +0.091] | nan |
| B_plus_kg vs A1 — CR | 11 | +0.020 | [-0.030, +0.061] | 0.9165 |
| B_plus_kg vs A1 — G | 11 | -0.047 | [-0.182, +0.071] | 0.4469 |
| C_plus_kg_prose_facts vs A1 — AR | 11 | +0.030 | [-0.121, +0.182] | nan |
| C_plus_kg_prose_facts vs A1 — CR | 11 | +0.071 | [+0.010, +0.131] | 0.0935 |
| C_plus_kg_prose_facts vs A1 — G | 11 | -0.013 | [-0.168, +0.167] | 0.6784 |

### `miss_paraphrase`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 7 | -0.000 | [-0.143, +0.143] | nan |
| B_plus_kg vs A1 — CR | 7 | +0.000 | [-0.063, +0.079] | nan |
| B_plus_kg vs A1 — G | 7 | +0.238 | [+0.048, +0.524] | nan |
| C_plus_kg_prose_facts vs A1 — AR | 7 | +0.333 | [-0.000, +0.714] | nan |
| C_plus_kg_prose_facts vs A1 — CR | 7 | +0.159 | [+0.016, +0.333] | 0.1282 |
| C_plus_kg_prose_facts vs A1 — G | 7 | +0.333 | [+0.036, +0.679] | 0.1159 |

### `absent`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 9 | +0.000 | [-0.296, +0.222] | nan |
| B_plus_kg vs A1 — CR | 9 | -0.012 | [-0.074, +0.062] | nan |
| B_plus_kg vs A1 — G | 9 | -0.204 | [-0.444, +0.000] | nan |
| C_plus_kg_prose_facts vs A1 — AR | 9 | -0.074 | [-0.333, +0.148] | nan |
| C_plus_kg_prose_facts vs A1 — CR | 9 | +0.012 | [-0.037, +0.074] | nan |
| C_plus_kg_prose_facts vs A1 — G | 9 | -0.012 | [-0.198, +0.136] | nan |

## 4. By relation_type (n ≥ 10)

## Notes

- Cliff's δ interpretation: |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, ≥ 0.474 large.
- Holm-Bonferroni applied across all (pair × metric) tests in section 1.
- Bootstrap CIs use 5000 resamples, percentile method, seed=42.