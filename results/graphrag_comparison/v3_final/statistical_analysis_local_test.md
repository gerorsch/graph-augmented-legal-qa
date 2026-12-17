# Statistical Analysis — local test

Tests: Wilcoxon signed-rank (paired, two-tailed), paired bootstrap mean diff (95% CI, 5000 resamples), sign test, Cliff's delta. Holm-Bonferroni correction across pairs × metrics within "overall".

## 1. Overall (all queries)

| Comparison | Metric | n | mean_A | mean_B | Δ paired | CI95 Δ | Wilcoxon p | Sign p | Cliff's δ | Holm-sig (α=0.05) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|:---:|
| B_plus_kg vs A1 — AR | — | 168 | 0.760 | 0.780 | +0.020 | [-0.038, +0.079] | 0.6136 | 0.7080 | +0.012 |  |
| B_plus_kg vs A1 — CR | — | 168 | 0.646 | 0.665 | +0.019 | [+0.000, +0.040] | 0.2640 | 1.0000 | +0.032 |  |
| B_plus_kg vs A1 — G | — | 168 | 0.653 | 0.671 | +0.018 | [-0.020, +0.059] | 0.8951 | 0.6306 | +0.003 |  |
| C_plus_kg_prose_facts vs A1 — AR | — | 170 | 0.759 | 0.784 | +0.025 | [-0.035, +0.086] | 0.5220 | 0.7407 | +0.006 |  |
| C_plus_kg_prose_facts vs A1 — CR | — | 170 | 0.647 | 0.720 | +0.073 | [+0.049, +0.101] | 0.0000 | 0.0000 | +0.168 | ✓ |
| C_plus_kg_prose_facts vs A1 — G | — | 170 | 0.651 | 0.734 | +0.084 | [+0.045, +0.125] | 0.0001 | 0.0045 | +0.185 | ✓ |

## 2. Subset: status != absent (where KG can theoretically help)

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 123 | +0.046 | [-0.019, +0.114] | 0.2160 |
| B_plus_kg vs A1 — CR | 123 | +0.026 | [+0.002, +0.054] | 0.1343 |
| B_plus_kg vs A1 — G | 123 | +0.020 | [-0.025, +0.070] | 0.9348 |
| C_plus_kg_prose_facts vs A1 — AR | 125 | +0.037 | [-0.029, +0.107] | 0.4108 |
| C_plus_kg_prose_facts vs A1 — CR | 125 | +0.098 | [+0.067, +0.132] | 0.0000 |
| C_plus_kg_prose_facts vs A1 — G | 125 | +0.109 | [+0.060, +0.159] | 0.0000 |

## 3. By seed_coverage_status

### `ok`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 61 | +0.011 | [-0.087, +0.109] | 0.7276 |
| B_plus_kg vs A1 — CR | 61 | +0.016 | [-0.009, +0.047] | 0.4852 |
| B_plus_kg vs A1 — G | 61 | -0.010 | [-0.071, +0.055] | 0.3261 |
| C_plus_kg_prose_facts vs A1 — AR | 63 | +0.005 | [-0.095, +0.106] | 0.8722 |
| C_plus_kg_prose_facts vs A1 — CR | 63 | +0.106 | [+0.071, +0.145] | 0.0000 |
| C_plus_kg_prose_facts vs A1 — G | 63 | +0.088 | [+0.030, +0.147] | 0.0072 |

### `miss_form`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 28 | +0.048 | [-0.048, +0.155] | 0.5337 |
| B_plus_kg vs A1 — CR | 28 | +0.032 | [-0.020, +0.099] | 0.5049 |
| B_plus_kg vs A1 — G | 28 | +0.041 | [-0.050, +0.141] | 0.4813 |
| C_plus_kg_prose_facts vs A1 — AR | 28 | +0.036 | [-0.071, +0.167] | 0.6293 |
| C_plus_kg_prose_facts vs A1 — CR | 28 | +0.087 | [+0.016, +0.175] | 0.0787 |
| C_plus_kg_prose_facts vs A1 — G | 28 | +0.081 | [-0.030, +0.199] | 0.1664 |

### `miss_paraphrase`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 34 | +0.108 | [-0.020, +0.245] | 0.1842 |
| B_plus_kg vs A1 — CR | 34 | +0.039 | [-0.013, +0.105] | 0.2330 |
| B_plus_kg vs A1 — G | 34 | +0.056 | [-0.041, +0.158] | 0.3221 |
| C_plus_kg_prose_facts vs A1 — AR | 34 | +0.098 | [-0.039, +0.235] | 0.1873 |
| C_plus_kg_prose_facts vs A1 — CR | 34 | +0.092 | [+0.023, +0.167] | 0.0111 |
| C_plus_kg_prose_facts vs A1 — G | 34 | +0.171 | [+0.068, +0.274] | 0.0029 |

### `absent`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 45 | -0.052 | [-0.170, +0.067] | 0.3279 |
| B_plus_kg vs A1 — CR | 45 | -0.000 | [-0.022, +0.025] | 0.6002 |
| B_plus_kg vs A1 — G | 45 | +0.015 | [-0.039, +0.077] | 0.8838 |
| C_plus_kg_prose_facts vs A1 — AR | 45 | -0.007 | [-0.141, +0.126] | 0.8446 |
| C_plus_kg_prose_facts vs A1 — CR | 45 | +0.005 | [-0.015, +0.025] | 0.8871 |
| C_plus_kg_prose_facts vs A1 — G | 45 | +0.013 | [-0.058, +0.087] | 0.7096 |

## 4. By relation_type (n ≥ 10)

### `CITES`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 40 | +0.008 | [-0.117, +0.133] | 0.9442 |
| B_plus_kg vs A1 — CR | 40 | +0.042 | [-0.000, +0.094] | 0.2635 |
| B_plus_kg vs A1 — G | 40 | +0.004 | [-0.072, +0.091] | 0.8813 |
| C_plus_kg_prose_facts vs A1 — AR | 40 | -0.000 | [-0.117, +0.117] | 0.8589 |
| C_plus_kg_prose_facts vs A1 — CR | 40 | +0.047 | [-0.000, +0.111] | 0.1955 |
| C_plus_kg_prose_facts vs A1 — G | 40 | +0.052 | [-0.039, +0.144] | 0.2641 |

### `DEFINES`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 40 | +0.008 | [-0.125, +0.133] | 0.9584 |
| B_plus_kg vs A1 — CR | 40 | -0.019 | [-0.042, +0.000] | 0.1823 |
| B_plus_kg vs A1 — G | 40 | +0.018 | [-0.046, +0.087] | 0.9571 |
| C_plus_kg_prose_facts vs A1 — AR | 40 | +0.058 | [-0.067, +0.183] | 0.5019 |
| C_plus_kg_prose_facts vs A1 — CR | 40 | +0.061 | [+0.031, +0.094] | 0.0024 |
| C_plus_kg_prose_facts vs A1 — G | 40 | +0.092 | [+0.029, +0.152] | 0.0083 |

### `HAS_ELEMENT`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 9 | -0.148 | [-0.370, +0.037] | nan |
| B_plus_kg vs A1 — CR | 9 | +0.012 | [-0.062, +0.111] | nan |
| B_plus_kg vs A1 — G | 9 | +0.007 | [-0.103, +0.105] | 0.7353 |
| C_plus_kg_prose_facts vs A1 — AR | 10 | -0.067 | [-0.233, +0.100] | nan |
| C_plus_kg_prose_facts vs A1 — CR | 10 | -0.056 | [-0.122, -0.000] | nan |
| C_plus_kg_prose_facts vs A1 — G | 10 | +0.066 | [-0.068, +0.220] | 0.5754 |

### `REFERENCES_STATUTE`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 45 | +0.074 | [-0.030, +0.185] | 0.2461 |
| B_plus_kg vs A1 — CR | 45 | +0.052 | [+0.005, +0.109] | 0.1154 |
| B_plus_kg vs A1 — G | 45 | +0.050 | [-0.042, +0.149] | 0.9022 |
| C_plus_kg_prose_facts vs A1 — AR | 45 | +0.059 | [-0.059, +0.185] | 0.3380 |
| C_plus_kg_prose_facts vs A1 — CR | 45 | +0.119 | [+0.059, +0.188] | 0.0002 |
| C_plus_kg_prose_facts vs A1 — G | 45 | +0.135 | [+0.044, +0.233] | 0.0078 |

## Notes

- Cliff's δ interpretation: |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, ≥ 0.474 large.
- Holm-Bonferroni applied across all (pair × metric) tests in section 1.
- Bootstrap CIs use 5000 resamples, percentile method, seed=42.