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
| V5_chunk_enriched_prose_facts vs A1 — AR | — | 170 | 0.794 | 0.788 | -0.006 | [-0.076, +0.063] | 0.9009 | 1.0000 | -0.003 |  |
| V5_chunk_enriched_prose_facts vs A1 — CR | — | 170 | 0.620 | 0.652 | +0.032 | [+0.008, +0.058] | 0.0170 | 0.3557 | +0.050 |  |
| V5_chunk_enriched_prose_facts vs A1 — G | — | 170 | 0.709 | 0.765 | +0.055 | [-0.004, +0.112] | 0.0789 | 0.3966 | +0.056 |  |

## 2. Subset: status != absent (where KG can theoretically help)

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 125 | -0.029 | [-0.091, +0.032] | 0.3261 |
| B_plus_kg vs A1 — CR | 125 | +0.023 | [-0.002, +0.052] | 0.4790 |
| B_plus_kg vs A1 — G | 125 | +0.038 | [-0.030, +0.106] | 0.4603 |
| C_plus_kg_prose_facts vs A1 — AR | 125 | -0.013 | [-0.088, +0.061] | 0.7333 |
| C_plus_kg_prose_facts vs A1 — CR | 125 | +0.080 | [+0.048, +0.115] | 0.0000 |
| C_plus_kg_prose_facts vs A1 — G | 125 | +0.131 | [+0.066, +0.197] | 0.0003 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 125 | +0.011 | [-0.067, +0.088] | 0.8122 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 125 | +0.041 | [+0.011, +0.074] | 0.0250 |
| V5_chunk_enriched_prose_facts vs A1 — G | 125 | +0.088 | [+0.020, +0.157] | 0.0138 |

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
| V5_chunk_enriched_prose_facts vs A1 — AR | 63 | -0.063 | [-0.175, +0.053] | 0.2871 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 63 | +0.019 | [-0.023, +0.063] | 0.5255 |
| V5_chunk_enriched_prose_facts vs A1 — G | 63 | +0.160 | [+0.065, +0.253] | 0.0023 |

### `miss_form`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 28 | -0.012 | [-0.107, +0.095] | 0.9165 |
| B_plus_kg vs A1 — CR | 28 | +0.040 | [-0.012, +0.111] | 0.3525 |
| B_plus_kg vs A1 — G | 28 | -0.007 | [-0.104, +0.101] | 0.4846 |
| C_plus_kg_prose_facts vs A1 — AR | 28 | -0.000 | [-0.167, +0.167] | 0.9188 |
| C_plus_kg_prose_facts vs A1 — CR | 28 | +0.083 | [+0.004, +0.179] | 0.1398 |
| C_plus_kg_prose_facts vs A1 — G | 28 | -0.027 | [-0.150, +0.086] | 0.6496 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 28 | +0.024 | [-0.155, +0.190] | 0.7213 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 28 | +0.040 | [-0.036, +0.123] | 0.4236 |
| V5_chunk_enriched_prose_facts vs A1 — G | 28 | -0.118 | [-0.255, -0.003] | 0.0938 |

### `miss_paraphrase`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 34 | -0.059 | [-0.176, +0.049] | 0.3139 |
| B_plus_kg vs A1 — CR | 34 | +0.036 | [-0.010, +0.088] | 0.2013 |
| B_plus_kg vs A1 — G | 34 | +0.010 | [-0.121, +0.137] | 0.8313 |
| C_plus_kg_prose_facts vs A1 — AR | 34 | +0.039 | [-0.127, +0.206] | 0.6465 |
| C_plus_kg_prose_facts vs A1 — CR | 34 | +0.105 | [+0.033, +0.180] | 0.0063 |
| C_plus_kg_prose_facts vs A1 — G | 34 | +0.155 | [+0.053, +0.268] | 0.0148 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 34 | +0.137 | [+0.010, +0.275] | 0.0663 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 34 | +0.082 | [+0.026, +0.144] | 0.0106 |
| V5_chunk_enriched_prose_facts vs A1 — G | 34 | +0.126 | [-0.000, +0.259] | 0.0664 |

### `absent`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 45 | -0.104 | [-0.237, +0.022] | 0.1475 |
| B_plus_kg vs A1 — CR | 45 | +0.005 | [-0.015, +0.022] | 0.3627 |
| B_plus_kg vs A1 — G | 45 | -0.042 | [-0.119, +0.030] | 0.4631 |
| C_plus_kg_prose_facts vs A1 — AR | 45 | -0.178 | [-0.319, -0.044] | 0.0210 |
| C_plus_kg_prose_facts vs A1 — CR | 45 | +0.012 | [-0.012, +0.037] | 0.1925 |
| C_plus_kg_prose_facts vs A1 — G | 45 | -0.077 | [-0.187, +0.030] | 0.1997 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 45 | -0.052 | [-0.185, +0.081] | 0.4777 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 45 | +0.007 | [-0.012, +0.030] | 0.4755 |
| V5_chunk_enriched_prose_facts vs A1 — G | 45 | -0.036 | [-0.141, +0.070] | 0.4781 |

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
| V5_chunk_enriched_prose_facts vs A1 — AR | 40 | +0.008 | [-0.125, +0.133] | 0.8589 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 40 | +0.047 | [+0.006, +0.097] | 0.0392 |
| V5_chunk_enriched_prose_facts vs A1 — G | 40 | -0.011 | [-0.131, +0.116] | 0.7761 |

### `DEFINES`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 40 | +0.008 | [-0.100, +0.125] | 0.9165 |
| B_plus_kg vs A1 — CR | 40 | -0.008 | [-0.033, +0.017] | 0.2012 |
| B_plus_kg vs A1 — G | 40 | +0.045 | [-0.049, +0.144] | 0.4432 |
| C_plus_kg_prose_facts vs A1 — AR | 40 | +0.058 | [-0.033, +0.167] | 0.3505 |
| C_plus_kg_prose_facts vs A1 — CR | 40 | +0.067 | [+0.031, +0.103] | 0.0067 |
| C_plus_kg_prose_facts vs A1 — G | 40 | +0.058 | [-0.020, +0.140] | 0.1930 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 40 | +0.042 | [-0.092, +0.183] | 0.6155 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 40 | -0.019 | [-0.067, +0.025] | 0.3560 |
| V5_chunk_enriched_prose_facts vs A1 — G | 40 | +0.060 | [-0.030, +0.161] | 0.3048 |

### `HAS_ELEMENT`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 10 | -0.000 | [-0.133, +0.133] | nan |
| B_plus_kg vs A1 — CR | 10 | +0.000 | [-0.056, +0.067] | nan |
| B_plus_kg vs A1 — G | 10 | -0.030 | [-0.358, +0.317] | 1.0000 |
| C_plus_kg_prose_facts vs A1 — AR | 10 | -0.033 | [-0.233, +0.167] | nan |
| C_plus_kg_prose_facts vs A1 — CR | 10 | -0.033 | [-0.122, +0.044] | 0.6002 |
| C_plus_kg_prose_facts vs A1 — G | 10 | +0.213 | [-0.008, +0.497] | 0.2489 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 10 | +0.100 | [-0.133, +0.333] | nan |
| V5_chunk_enriched_prose_facts vs A1 — CR | 10 | +0.011 | [-0.044, +0.078] | nan |
| V5_chunk_enriched_prose_facts vs A1 — G | 10 | +0.149 | [-0.047, +0.391] | 0.2489 |

### `REFERENCES_STATUTE`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 45 | -0.141 | [-0.267, -0.022] | 0.0328 |
| B_plus_kg vs A1 — CR | 45 | +0.054 | [-0.002, +0.119] | 0.2012 |
| B_plus_kg vs A1 — G | 45 | +0.082 | [-0.037, +0.210] | 0.3263 |
| C_plus_kg_prose_facts vs A1 — AR | 45 | -0.126 | [-0.281, +0.030] | 0.1570 |
| C_plus_kg_prose_facts vs A1 — CR | 45 | +0.111 | [+0.042, +0.190] | 0.0038 |
| C_plus_kg_prose_facts vs A1 — G | 45 | +0.194 | [+0.076, +0.321] | 0.0069 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 45 | -0.111 | [-0.274, +0.052] | 0.2684 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 45 | +0.074 | [+0.012, +0.141] | 0.0299 |
| V5_chunk_enriched_prose_facts vs A1 — G | 45 | +0.099 | [-0.039, +0.239] | 0.2319 |

## Notes

- Cliff's δ interpretation: |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, ≥ 0.474 large.
- Holm-Bonferroni applied across all (pair × metric) tests in section 1.
- Bootstrap CIs use 5000 resamples, percentile method, seed=42.