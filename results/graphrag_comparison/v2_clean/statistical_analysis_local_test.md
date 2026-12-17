# Statistical Analysis — local test

Tests: Wilcoxon signed-rank (paired, two-tailed), paired bootstrap mean diff (95% CI, 5000 resamples), sign test, Cliff's delta. Holm-Bonferroni correction across pairs × metrics within "overall".

## 1. Overall (all queries)

| Comparison | Metric | n | mean_A | mean_B | Δ paired | CI95 Δ | Wilcoxon p | Sign p | Cliff's δ | Holm-sig (α=0.05) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|:---:|
| B_plus_kg vs A1 — AR | — | 168 | 0.766 | 0.778 | +0.012 | [-0.044, +0.067] | 0.8081 | 0.9050 | +0.003 |  |
| B_plus_kg vs A1 — CR | — | 168 | 0.646 | 0.665 | +0.019 | [+0.000, +0.040] | 0.2640 | 1.0000 | +0.032 |  |
| B_plus_kg vs A1 — G | — | 168 | 0.653 | 0.671 | +0.018 | [-0.020, +0.059] | 0.8951 | 0.6306 | +0.003 |  |
| C_plus_kg_prose_facts vs A1 — AR | — | 170 | 0.765 | 0.786 | +0.022 | [-0.035, +0.076] | 0.7533 | 0.9142 | -0.002 |  |
| C_plus_kg_prose_facts vs A1 — CR | — | 170 | 0.647 | 0.720 | +0.073 | [+0.049, +0.101] | 0.0000 | 0.0000 | +0.168 | ✓ |
| C_plus_kg_prose_facts vs A1 — G | — | 170 | 0.651 | 0.734 | +0.084 | [+0.045, +0.125] | 0.0001 | 0.0045 | +0.185 | ✓ |

## 2. Subset: status != absent (where KG can theoretically help)

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 123 | +0.027 | [-0.033, +0.092] | 0.4660 |
| B_plus_kg vs A1 — CR | 123 | +0.026 | [+0.002, +0.054] | 0.1343 |
| B_plus_kg vs A1 — G | 123 | +0.020 | [-0.025, +0.070] | 0.9348 |
| C_plus_kg_prose_facts vs A1 — AR | 125 | +0.032 | [-0.029, +0.096] | 0.5804 |
| C_plus_kg_prose_facts vs A1 — CR | 125 | +0.098 | [+0.067, +0.132] | 0.0000 |
| C_plus_kg_prose_facts vs A1 — G | 125 | +0.109 | [+0.060, +0.159] | 0.0000 |

## 3. By seed_coverage_status

### `ok`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 61 | +0.000 | [-0.093, +0.093] | 0.8913 |
| B_plus_kg vs A1 — CR | 61 | +0.016 | [-0.009, +0.047] | 0.4852 |
| B_plus_kg vs A1 — G | 61 | -0.010 | [-0.071, +0.055] | 0.3261 |
| C_plus_kg_prose_facts vs A1 — AR | 63 | +0.005 | [-0.079, +0.095] | 0.8443 |
| C_plus_kg_prose_facts vs A1 — CR | 63 | +0.106 | [+0.071, +0.145] | 0.0000 |
| C_plus_kg_prose_facts vs A1 — G | 63 | +0.088 | [+0.030, +0.147] | 0.0072 |

### `miss_form`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 28 | +0.012 | [-0.083, +0.119] | 0.7548 |
| B_plus_kg vs A1 — CR | 28 | +0.032 | [-0.020, +0.099] | 0.5049 |
| B_plus_kg vs A1 — G | 28 | +0.041 | [-0.050, +0.141] | 0.4813 |
| C_plus_kg_prose_facts vs A1 — AR | 28 | +0.036 | [-0.071, +0.155] | 0.8564 |
| C_plus_kg_prose_facts vs A1 — CR | 28 | +0.087 | [+0.016, +0.175] | 0.0787 |
| C_plus_kg_prose_facts vs A1 — G | 28 | +0.081 | [-0.030, +0.199] | 0.1664 |

### `miss_paraphrase`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 34 | +0.088 | [-0.020, +0.206] | 0.1467 |
| B_plus_kg vs A1 — CR | 34 | +0.039 | [-0.013, +0.105] | 0.2330 |
| B_plus_kg vs A1 — G | 34 | +0.056 | [-0.041, +0.158] | 0.3221 |
| C_plus_kg_prose_facts vs A1 — AR | 34 | +0.078 | [-0.049, +0.196] | 0.2432 |
| C_plus_kg_prose_facts vs A1 — CR | 34 | +0.092 | [+0.023, +0.167] | 0.0111 |
| C_plus_kg_prose_facts vs A1 — G | 34 | +0.171 | [+0.068, +0.274] | 0.0029 |

### `absent`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 45 | -0.030 | [-0.148, +0.089] | 0.4955 |
| B_plus_kg vs A1 — CR | 45 | -0.000 | [-0.022, +0.025] | 0.6002 |
| B_plus_kg vs A1 — G | 45 | +0.015 | [-0.039, +0.077] | 0.8838 |
| C_plus_kg_prose_facts vs A1 — AR | 45 | -0.007 | [-0.126, +0.111] | 0.7628 |
| C_plus_kg_prose_facts vs A1 — CR | 45 | +0.005 | [-0.015, +0.025] | 0.8871 |
| C_plus_kg_prose_facts vs A1 — G | 45 | +0.013 | [-0.058, +0.087] | 0.7096 |

## 4. By relation_type (n ≥ 10)

### `CITES`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 40 | -0.008 | [-0.142, +0.117] | 0.8139 |
| B_plus_kg vs A1 — CR | 40 | +0.042 | [-0.000, +0.094] | 0.2635 |
| B_plus_kg vs A1 — G | 40 | +0.004 | [-0.072, +0.091] | 0.8813 |
| C_plus_kg_prose_facts vs A1 — AR | 40 | -0.008 | [-0.125, +0.108] | 0.7532 |
| C_plus_kg_prose_facts vs A1 — CR | 40 | +0.047 | [-0.000, +0.111] | 0.1955 |
| C_plus_kg_prose_facts vs A1 — G | 40 | +0.052 | [-0.039, +0.144] | 0.2641 |

### `DEFINES`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 40 | -0.042 | [-0.158, +0.075] | 0.3869 |
| B_plus_kg vs A1 — CR | 40 | -0.019 | [-0.042, +0.000] | 0.1823 |
| B_plus_kg vs A1 — G | 40 | +0.018 | [-0.046, +0.087] | 0.9571 |
| C_plus_kg_prose_facts vs A1 — AR | 40 | -0.025 | [-0.133, +0.083] | 0.6926 |
| C_plus_kg_prose_facts vs A1 — CR | 40 | +0.061 | [+0.031, +0.094] | 0.0024 |
| C_plus_kg_prose_facts vs A1 — G | 40 | +0.092 | [+0.029, +0.152] | 0.0083 |

### `HAS_ELEMENT`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 9 | +0.000 | [-0.148, +0.148] | nan |
| B_plus_kg vs A1 — CR | 9 | +0.012 | [-0.062, +0.111] | nan |
| B_plus_kg vs A1 — G | 9 | +0.007 | [-0.103, +0.105] | 0.7353 |
| C_plus_kg_prose_facts vs A1 — AR | 10 | -0.100 | [-0.300, +0.067] | 0.2945 |
| C_plus_kg_prose_facts vs A1 — CR | 10 | -0.056 | [-0.122, -0.000] | nan |
| C_plus_kg_prose_facts vs A1 — G | 10 | +0.066 | [-0.068, +0.220] | 0.5754 |

### `REFERENCES_STATUTE`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 45 | +0.067 | [-0.037, +0.178] | 0.2396 |
| B_plus_kg vs A1 — CR | 45 | +0.052 | [+0.005, +0.109] | 0.1154 |
| B_plus_kg vs A1 — G | 45 | +0.050 | [-0.042, +0.149] | 0.9022 |
| C_plus_kg_prose_facts vs A1 — AR | 45 | +0.096 | [-0.015, +0.215] | 0.1412 |
| C_plus_kg_prose_facts vs A1 — CR | 45 | +0.119 | [+0.059, +0.188] | 0.0002 |
| C_plus_kg_prose_facts vs A1 — G | 45 | +0.135 | [+0.044, +0.233] | 0.0078 |

## Notes

- Cliff's δ interpretation: |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, ≥ 0.474 large.
- Holm-Bonferroni applied across all (pair × metric) tests in section 1.
- Bootstrap CIs use 5000 resamples, percentile method, seed=42.