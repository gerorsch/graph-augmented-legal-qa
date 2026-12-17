# Statistical Analysis — local test

Tests: Wilcoxon signed-rank (paired, two-tailed), paired bootstrap mean diff (95% CI, 5000 resamples), sign test, Cliff's delta. Holm-Bonferroni correction across pairs × metrics within "overall".

## 1. Overall (all queries)

| Comparison | Metric | n | mean_A | mean_B | Δ paired | CI95 Δ | Wilcoxon p | Sign p | Cliff's δ | Holm-sig (α=0.05) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|:---:|
| B_plus_kg vs A1 — AR | — | 170 | 0.794 | 0.745 | -0.049 | [-0.106, +0.006] | 0.0990 | 0.0919 | -0.069 |  |
| B_plus_kg vs A1 — CR | — | 170 | 0.620 | 0.638 | +0.018 | [-0.001, +0.040] | 0.3827 | 1.0000 | +0.030 |  |
| B_plus_kg vs A1 — G | — | 170 | 0.709 | 0.726 | +0.017 | [-0.038, +0.073] | 0.7680 | 0.7465 | +0.015 |  |
| C_plus_kg_prose_facts vs A1 — AR | — | 170 | 0.794 | 0.737 | -0.057 | [-0.127, +0.010] | 0.1090 | 0.1409 | -0.068 |  |
| C_plus_kg_prose_facts vs A1 — CR | — | 170 | 0.620 | 0.682 | +0.062 | [+0.038, +0.089] | 0.0000 | 0.0001 | +0.117 | ✓ |
| C_plus_kg_prose_facts vs A1 — G | — | 170 | 0.709 | 0.786 | +0.076 | [+0.018, +0.134] | 0.0111 | 0.0725 | +0.101 |  |

## 2. Subset: status != absent (where KG can theoretically help)

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 125 | -0.029 | [-0.091, +0.032] | 0.3261 |
| B_plus_kg vs A1 — CR | 125 | +0.023 | [-0.002, +0.052] | 0.4790 |
| B_plus_kg vs A1 — G | 125 | +0.038 | [-0.030, +0.106] | 0.4603 |
| C_plus_kg_prose_facts vs A1 — AR | 125 | -0.013 | [-0.088, +0.061] | 0.7333 |
| C_plus_kg_prose_facts vs A1 — CR | 125 | +0.080 | [+0.048, +0.115] | 0.0000 |
| C_plus_kg_prose_facts vs A1 — G | 125 | +0.131 | [+0.066, +0.197] | 0.0003 |

## 3. By seed_coverage_status

### `ok`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 63 | -0.021 | [-0.111, +0.074] | 0.5316 |
| B_plus_kg vs A1 — CR | 63 | +0.009 | [-0.026, +0.046] | 0.6680 |
| B_plus_kg vs A1 — G | 63 | +0.072 | [-0.030, +0.177] | 0.2554 |
| C_plus_kg_prose_facts vs A1 — AR | 63 | -0.048 | [-0.138, +0.048] | 0.2763 |
| C_plus_kg_prose_facts vs A1 — CR | 63 | +0.065 | [+0.030, +0.101] | 0.0022 |
| C_plus_kg_prose_facts vs A1 — G | 63 | +0.189 | [+0.091, +0.286] | 0.0007 |

### `miss_form`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 28 | -0.012 | [-0.107, +0.095] | 0.9165 |
| B_plus_kg vs A1 — CR | 28 | +0.040 | [-0.012, +0.111] | 0.3525 |
| B_plus_kg vs A1 — G | 28 | -0.007 | [-0.104, +0.101] | 0.4846 |
| C_plus_kg_prose_facts vs A1 — AR | 28 | -0.000 | [-0.167, +0.167] | 0.9188 |
| C_plus_kg_prose_facts vs A1 — CR | 28 | +0.083 | [+0.004, +0.179] | 0.1398 |
| C_plus_kg_prose_facts vs A1 — G | 28 | -0.027 | [-0.150, +0.086] | 0.6496 |

### `miss_paraphrase`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 34 | -0.059 | [-0.176, +0.049] | 0.3139 |
| B_plus_kg vs A1 — CR | 34 | +0.036 | [-0.010, +0.088] | 0.2013 |
| B_plus_kg vs A1 — G | 34 | +0.010 | [-0.121, +0.137] | 0.8313 |
| C_plus_kg_prose_facts vs A1 — AR | 34 | +0.039 | [-0.127, +0.206] | 0.6465 |
| C_plus_kg_prose_facts vs A1 — CR | 34 | +0.105 | [+0.033, +0.180] | 0.0063 |
| C_plus_kg_prose_facts vs A1 — G | 34 | +0.155 | [+0.053, +0.268] | 0.0148 |

### `absent`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 45 | -0.104 | [-0.237, +0.022] | 0.1475 |
| B_plus_kg vs A1 — CR | 45 | +0.005 | [-0.015, +0.022] | 0.3627 |
| B_plus_kg vs A1 — G | 45 | -0.042 | [-0.119, +0.030] | 0.4631 |
| C_plus_kg_prose_facts vs A1 — AR | 45 | -0.178 | [-0.319, -0.044] | 0.0210 |
| C_plus_kg_prose_facts vs A1 — CR | 45 | +0.012 | [-0.012, +0.037] | 0.1925 |
| C_plus_kg_prose_facts vs A1 — G | 45 | -0.077 | [-0.187, +0.030] | 0.1997 |

## 4. By relation_type (n ≥ 10)

### `CITES`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 40 | -0.042 | [-0.167, +0.075] | 0.5940 |
| B_plus_kg vs A1 — CR | 40 | +0.033 | [+0.000, +0.078] | 0.0409 |
| B_plus_kg vs A1 — G | 40 | -0.037 | [-0.134, +0.063] | 0.4955 |
| C_plus_kg_prose_facts vs A1 — AR | 40 | -0.100 | [-0.258, +0.042] | 0.1961 |
| C_plus_kg_prose_facts vs A1 — CR | 40 | +0.044 | [+0.008, +0.089] | 0.0209 |
| C_plus_kg_prose_facts vs A1 — G | 40 | -0.073 | [-0.212, +0.065] | 0.3165 |

### `DEFINES`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 40 | +0.008 | [-0.100, +0.125] | 0.9165 |
| B_plus_kg vs A1 — CR | 40 | -0.008 | [-0.033, +0.017] | 0.2012 |
| B_plus_kg vs A1 — G | 40 | +0.045 | [-0.049, +0.144] | 0.4432 |
| C_plus_kg_prose_facts vs A1 — AR | 40 | +0.058 | [-0.033, +0.167] | 0.3505 |
| C_plus_kg_prose_facts vs A1 — CR | 40 | +0.067 | [+0.031, +0.103] | 0.0067 |
| C_plus_kg_prose_facts vs A1 — G | 40 | +0.058 | [-0.020, +0.140] | 0.1930 |

### `HAS_ELEMENT`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 10 | -0.000 | [-0.133, +0.133] | nan |
| B_plus_kg vs A1 — CR | 10 | +0.000 | [-0.056, +0.067] | nan |
| B_plus_kg vs A1 — G | 10 | -0.030 | [-0.358, +0.317] | 1.0000 |
| C_plus_kg_prose_facts vs A1 — AR | 10 | -0.033 | [-0.233, +0.167] | nan |
| C_plus_kg_prose_facts vs A1 — CR | 10 | -0.033 | [-0.122, +0.044] | 0.6002 |
| C_plus_kg_prose_facts vs A1 — G | 10 | +0.213 | [-0.008, +0.497] | 0.2489 |

### `REFERENCES_STATUTE`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 45 | -0.141 | [-0.267, -0.022] | 0.0328 |
| B_plus_kg vs A1 — CR | 45 | +0.054 | [-0.002, +0.119] | 0.2012 |
| B_plus_kg vs A1 — G | 45 | +0.082 | [-0.037, +0.210] | 0.3263 |
| C_plus_kg_prose_facts vs A1 — AR | 45 | -0.126 | [-0.281, +0.030] | 0.1570 |
| C_plus_kg_prose_facts vs A1 — CR | 45 | +0.111 | [+0.042, +0.190] | 0.0038 |
| C_plus_kg_prose_facts vs A1 — G | 45 | +0.194 | [+0.076, +0.321] | 0.0069 |

## Notes

- Cliff's δ interpretation: |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, ≥ 0.474 large.
- Holm-Bonferroni applied across all (pair × metric) tests in section 1.
- Bootstrap CIs use 5000 resamples, percentile method, seed=42.