# Statistical Analysis — local test

Tests: Wilcoxon signed-rank (paired, two-tailed), paired bootstrap mean diff (95% CI, 5000 resamples), sign test, Cliff's delta.

**Holm correction is reported in two columns** to distinguish the exploratory all-pairs family from the pre-registered hypothesis set (B4 fix):
- `Holm (all)`: applied to every (config × metric) overall pair.
- `Holm (pre-reg)`: applied to the pre-registered family only (C, V5_full, V5_lite vs A1 on AR/CR/G — see v5_design.md).

## 1. Overall (all queries)

| Comparison | Metric | n | mean_A | mean_B | Δ paired | CI95 Δ | Wilcoxon p | Sign p | Cliff's δ | Holm (all) | Holm (pre-reg) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|:---:|:---:|
| B_kg_expanded vs A1 — AR | — | 170 | 0.820 | 0.816 | -0.004 | [-0.055, +0.045] | 0.8693 | 1.0000 | +0.002 |  | — |
| B_kg_expanded vs A1 — CR | — | 170 | 0.615 | 0.627 | +0.012 | [-0.011, +0.037] | 0.3126 | 0.2354 | +0.018 |  | — |
| B_kg_expanded vs A1 — G | — | 170 | 0.749 | 0.745 | -0.004 | [-0.047, +0.038] | 0.9651 | 1.0000 | -0.001 |  | — |
| B_plus_kg vs A1 — AR | — | 170 | 0.820 | 0.816 | -0.004 | [-0.049, +0.041] | 0.7800 | 0.8450 | +0.002 |  | — |
| B_plus_kg vs A1 — CR | — | 170 | 0.615 | 0.639 | +0.024 | [+0.003, +0.046] | 0.1148 | 0.4030 | +0.035 |  | — |
| B_plus_kg vs A1 — G | — | 170 | 0.749 | 0.773 | +0.025 | [-0.015, +0.062] | 0.1633 | 0.2327 | +0.034 |  | — |
| C_plus_kg_prose_facts vs A1 — AR | — | 170 | 0.820 | 0.820 | -0.000 | [-0.053, +0.053] | 0.7398 | 0.7608 | -0.015 |  |  |
| C_plus_kg_prose_facts vs A1 — CR | — | 170 | 0.615 | 0.687 | +0.072 | [+0.046, +0.101] | 0.0000 | 0.0000 | +0.140 | ✓ | ✓ |
| C_plus_kg_prose_facts vs A1 — G | — | 170 | 0.749 | 0.835 | +0.086 | [+0.041, +0.133] | 0.0004 | 0.0015 | +0.141 | ✓ | ✓ |
| V5_chunk_enriched_prose_facts vs A1 — AR | — | 170 | 0.820 | 0.794 | -0.025 | [-0.086, +0.037] | 0.3627 | 0.5682 | -0.042 |  |  |
| V5_chunk_enriched_prose_facts vs A1 — CR | — | 170 | 0.615 | 0.653 | +0.038 | [+0.010, +0.069] | 0.0184 | 0.0315 | +0.069 |  |  |
| V5_chunk_enriched_prose_facts vs A1 — G | — | 170 | 0.749 | 0.774 | +0.025 | [-0.024, +0.073] | 0.2262 | 0.4426 | +0.052 |  |  |
| V5_lite_chunk_enriched vs A1 — AR | — | 170 | 0.820 | 0.798 | -0.022 | [-0.084, +0.041] | 0.5027 | 0.4011 | -0.045 |  |  |
| V5_lite_chunk_enriched vs A1 — CR | — | 170 | 0.615 | 0.646 | +0.031 | [+0.005, +0.060] | 0.0207 | 0.0929 | +0.054 |  |  |
| V5_lite_chunk_enriched vs A1 — G | — | 170 | 0.749 | 0.776 | +0.027 | [-0.019, +0.074] | 0.2490 | 0.4426 | +0.060 |  |  |

## 2. Subset: status != absent (where KG can theoretically help)

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_kg_expanded vs A1 — AR | 125 | +0.011 | [-0.045, +0.069] | 0.6938 |
| B_kg_expanded vs A1 — CR | 125 | +0.020 | [-0.006, +0.049] | 0.1628 |
| B_kg_expanded vs A1 — G | 125 | +0.015 | [-0.038, +0.068] | 0.5626 |
| B_plus_kg vs A1 — AR | 125 | -0.011 | [-0.069, +0.051] | 0.6865 |
| B_plus_kg vs A1 — CR | 125 | +0.033 | [+0.007, +0.062] | 0.0914 |
| B_plus_kg vs A1 — G | 125 | +0.035 | [-0.016, +0.088] | 0.1542 |
| C_plus_kg_prose_facts vs A1 — AR | 125 | +0.024 | [-0.043, +0.093] | 0.7220 |
| C_plus_kg_prose_facts vs A1 — CR | 125 | +0.092 | [+0.060, +0.128] | 0.0000 |
| C_plus_kg_prose_facts vs A1 — G | 125 | +0.116 | [+0.056, +0.178] | 0.0002 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 125 | -0.019 | [-0.093, +0.061] | 0.5704 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 125 | +0.042 | [+0.007, +0.080] | 0.0370 |
| V5_chunk_enriched_prose_facts vs A1 — G | 125 | +0.018 | [-0.043, +0.082] | 0.4952 |
| V5_lite_chunk_enriched vs A1 — AR | 125 | -0.029 | [-0.109, +0.053] | 0.4882 |
| V5_lite_chunk_enriched vs A1 — CR | 125 | +0.034 | [+0.002, +0.069] | 0.0376 |
| V5_lite_chunk_enriched vs A1 — G | 125 | +0.025 | [-0.033, +0.084] | 0.4617 |

## 3. By seed_coverage_status

### `ok`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_kg_expanded vs A1 — AR | 63 | -0.032 | [-0.122, +0.053] | 0.4703 |
| B_kg_expanded vs A1 — CR | 63 | +0.021 | [-0.014, +0.056] | 0.1470 |
| B_kg_expanded vs A1 — G | 63 | +0.008 | [-0.068, +0.087] | 0.8489 |
| B_plus_kg vs A1 — AR | 63 | -0.011 | [-0.095, +0.069] | 0.7837 |
| B_plus_kg vs A1 — CR | 63 | +0.028 | [-0.002, +0.062] | 0.1693 |
| B_plus_kg vs A1 — G | 63 | +0.052 | [-0.026, +0.131] | 0.2758 |
| C_plus_kg_prose_facts vs A1 — AR | 63 | -0.021 | [-0.116, +0.074] | 0.4553 |
| C_plus_kg_prose_facts vs A1 — CR | 63 | +0.079 | [+0.041, +0.118] | 0.0003 |
| C_plus_kg_prose_facts vs A1 — G | 63 | +0.111 | [+0.021, +0.204] | 0.0173 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 63 | -0.048 | [-0.159, +0.063] | 0.3304 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 63 | +0.039 | [-0.004, +0.078] | 0.0168 |
| V5_chunk_enriched_prose_facts vs A1 — G | 63 | +0.029 | [-0.058, +0.122] | 0.6005 |
| V5_lite_chunk_enriched vs A1 — AR | 63 | -0.074 | [-0.190, +0.042] | 0.2312 |
| V5_lite_chunk_enriched vs A1 — CR | 63 | +0.037 | [-0.004, +0.076] | 0.0204 |
| V5_lite_chunk_enriched vs A1 — G | 63 | +0.042 | [-0.043, +0.131] | 0.4388 |

### `miss_form`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_kg_expanded vs A1 — AR | 28 | +0.048 | [-0.071, +0.167] | 0.3525 |
| B_kg_expanded vs A1 — CR | 28 | +0.008 | [-0.056, +0.075] | 0.8589 |
| B_kg_expanded vs A1 — G | 28 | -0.050 | [-0.152, +0.036] | 0.3983 |
| B_plus_kg vs A1 — AR | 28 | -0.012 | [-0.143, +0.107] | 0.9326 |
| B_plus_kg vs A1 — CR | 28 | +0.036 | [-0.024, +0.123] | 0.7598 |
| B_plus_kg vs A1 — G | 28 | -0.026 | [-0.148, +0.078] | 1.0000 |
| C_plus_kg_prose_facts vs A1 — AR | 28 | +0.024 | [-0.119, +0.155] | 0.8127 |
| C_plus_kg_prose_facts vs A1 — CR | 28 | +0.099 | [+0.028, +0.194] | 0.0262 |
| C_plus_kg_prose_facts vs A1 — G | 28 | +0.056 | [-0.034, +0.148] | 0.2076 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 28 | +0.036 | [-0.119, +0.202] | 0.6891 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 28 | +0.052 | [-0.028, +0.151] | 0.7764 |
| V5_chunk_enriched_prose_facts vs A1 — G | 28 | -0.025 | [-0.161, +0.094] | 1.0000 |
| V5_lite_chunk_enriched vs A1 — AR | 28 | +0.060 | [-0.095, +0.214] | 0.4446 |
| V5_lite_chunk_enriched vs A1 — CR | 28 | +0.040 | [-0.032, +0.131] | 0.7241 |
| V5_lite_chunk_enriched vs A1 — G | 28 | -0.020 | [-0.130, +0.081] | 0.8613 |

### `miss_paraphrase`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_kg_expanded vs A1 — AR | 34 | +0.059 | [-0.039, +0.176] | nan |
| B_kg_expanded vs A1 — CR | 34 | +0.029 | [-0.020, +0.085] | 0.2443 |
| B_kg_expanded vs A1 — G | 34 | +0.081 | [-0.009, +0.176] | 0.1386 |
| B_plus_kg vs A1 — AR | 34 | -0.010 | [-0.137, +0.118] | 0.9165 |
| B_plus_kg vs A1 — CR | 34 | +0.039 | [-0.010, +0.095] | 0.2446 |
| B_plus_kg vs A1 — G | 34 | +0.053 | [-0.006, +0.130] | 0.2076 |
| C_plus_kg_prose_facts vs A1 — AR | 34 | +0.108 | [-0.039, +0.255] | 0.1536 |
| C_plus_kg_prose_facts vs A1 — CR | 34 | +0.111 | [+0.036, +0.190] | 0.0056 |
| C_plus_kg_prose_facts vs A1 — G | 34 | +0.176 | [+0.059, +0.299] | 0.0069 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 34 | -0.010 | [-0.167, +0.147] | 1.0000 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 34 | +0.039 | [-0.042, +0.127] | 0.5360 |
| V5_chunk_enriched_prose_facts vs A1 — G | 34 | +0.034 | [-0.059, +0.147] | 0.4412 |
| V5_lite_chunk_enriched vs A1 — AR | 34 | -0.020 | [-0.196, +0.157] | 0.9375 |
| V5_lite_chunk_enriched vs A1 — CR | 34 | +0.023 | [-0.046, +0.098] | 0.5971 |
| V5_lite_chunk_enriched vs A1 — G | 34 | +0.029 | [-0.069, +0.142] | 0.5286 |

### `absent`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_kg_expanded vs A1 — AR | 45 | -0.044 | [-0.133, +0.044] | nan |
| B_kg_expanded vs A1 — CR | 45 | -0.010 | [-0.052, +0.032] | 0.5872 |
| B_kg_expanded vs A1 — G | 45 | -0.056 | [-0.133, +0.006] | 0.1424 |
| B_plus_kg vs A1 — AR | 45 | +0.015 | [+0.000, +0.044] | nan |
| B_plus_kg vs A1 — CR | 45 | -0.002 | [-0.025, +0.020] | 0.9375 |
| B_plus_kg vs A1 — G | 45 | -0.003 | [-0.030, +0.019] | nan |
| C_plus_kg_prose_facts vs A1 — AR | 45 | -0.067 | [-0.141, -0.007] | nan |
| C_plus_kg_prose_facts vs A1 — CR | 45 | +0.015 | [-0.015, +0.047] | 0.4326 |
| C_plus_kg_prose_facts vs A1 — G | 45 | +0.003 | [-0.044, +0.052] | 0.8785 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 45 | -0.044 | [-0.133, +0.037] | 0.3454 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 45 | +0.027 | [-0.012, +0.069] | 0.2213 |
| V5_chunk_enriched_prose_facts vs A1 — G | 45 | +0.044 | [-0.030, +0.116] | 0.1159 |
| V5_lite_chunk_enriched vs A1 — AR | 45 | +0.000 | [-0.059, +0.067] | nan |
| V5_lite_chunk_enriched vs A1 — CR | 45 | +0.025 | [-0.015, +0.067] | 0.3343 |
| V5_lite_chunk_enriched vs A1 — G | 45 | +0.033 | [-0.040, +0.105] | 0.2094 |

## 4. By relation_type (n ≥ 10)

### `CITES`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_kg_expanded vs A1 — AR | 40 | -0.025 | [-0.100, +0.050] | nan |
| B_kg_expanded vs A1 — CR | 40 | +0.014 | [-0.042, +0.069] | 0.5509 |
| B_kg_expanded vs A1 — G | 40 | -0.043 | [-0.133, +0.032] | 0.4069 |
| B_plus_kg vs A1 — AR | 40 | +0.025 | [+0.000, +0.075] | nan |
| B_plus_kg vs A1 — CR | 40 | +0.042 | [+0.011, +0.081] | 0.0208 |
| B_plus_kg vs A1 — G | 40 | -0.022 | [-0.060, +0.009] | nan |
| C_plus_kg_prose_facts vs A1 — AR | 40 | +0.000 | [-0.075, +0.075] | nan |
| C_plus_kg_prose_facts vs A1 — CR | 40 | +0.056 | [+0.014, +0.106] | 0.0185 |
| C_plus_kg_prose_facts vs A1 — G | 40 | +0.035 | [-0.026, +0.109] | 0.3743 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 40 | +0.000 | [-0.100, +0.100] | nan |
| V5_chunk_enriched_prose_facts vs A1 — CR | 40 | +0.067 | [+0.019, +0.119] | 0.0079 |
| V5_chunk_enriched_prose_facts vs A1 — G | 40 | +0.086 | [+0.021, +0.160] | 0.0208 |
| V5_lite_chunk_enriched vs A1 — AR | 40 | +0.025 | [-0.050, +0.125] | nan |
| V5_lite_chunk_enriched vs A1 — CR | 40 | +0.069 | [+0.022, +0.122] | 0.0076 |
| V5_lite_chunk_enriched vs A1 — G | 40 | +0.086 | [+0.018, +0.163] | 0.0262 |

### `DEFINES`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_kg_expanded vs A1 — AR | 40 | +0.058 | [-0.033, +0.150] | 0.2411 |
| B_kg_expanded vs A1 — CR | 40 | -0.003 | [-0.033, +0.025] | 0.7333 |
| B_kg_expanded vs A1 — G | 40 | +0.010 | [-0.075, +0.089] | 0.5761 |
| B_plus_kg vs A1 — AR | 40 | +0.058 | [-0.042, +0.158] | 0.2361 |
| B_plus_kg vs A1 — CR | 40 | -0.003 | [-0.019, +0.014] | 0.3743 |
| B_plus_kg vs A1 — G | 40 | +0.051 | [-0.001, +0.109] | 0.1029 |
| C_plus_kg_prose_facts vs A1 — AR | 40 | +0.083 | [-0.042, +0.208] | 0.2443 |
| C_plus_kg_prose_facts vs A1 — CR | 40 | +0.061 | [+0.028, +0.097] | 0.0110 |
| C_plus_kg_prose_facts vs A1 — G | 40 | +0.138 | [+0.061, +0.232] | 0.0022 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 40 | +0.075 | [-0.058, +0.208] | 0.3794 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 40 | +0.003 | [-0.050, +0.053] | 0.8202 |
| V5_chunk_enriched_prose_facts vs A1 — G | 40 | +0.014 | [-0.093, +0.120] | 0.6701 |
| V5_lite_chunk_enriched vs A1 — AR | 40 | +0.075 | [-0.050, +0.208] | 0.3066 |
| V5_lite_chunk_enriched vs A1 — CR | 40 | +0.006 | [-0.036, +0.047] | 0.5349 |
| V5_lite_chunk_enriched vs A1 — G | 40 | +0.039 | [-0.047, +0.131] | 0.4432 |

### `HAS_ELEMENT`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_kg_expanded vs A1 — AR | 10 | +0.000 | [+0.000, +0.000] | nan |
| B_kg_expanded vs A1 — CR | 10 | +0.011 | [-0.067, +0.100] | 0.5541 |
| B_kg_expanded vs A1 — G | 10 | +0.042 | [-0.025, +0.150] | nan |
| B_plus_kg vs A1 — AR | 10 | +0.000 | [+0.000, +0.000] | nan |
| B_plus_kg vs A1 — CR | 10 | -0.011 | [-0.056, +0.033] | nan |
| B_plus_kg vs A1 — G | 10 | +0.039 | [-0.033, +0.150] | nan |
| C_plus_kg_prose_facts vs A1 — AR | 10 | -0.233 | [-0.467, +0.000] | nan |
| C_plus_kg_prose_facts vs A1 — CR | 10 | +0.011 | [-0.100, +0.122] | 0.5754 |
| C_plus_kg_prose_facts vs A1 — G | 10 | +0.058 | [-0.142, +0.308] | nan |
| V5_chunk_enriched_prose_facts vs A1 — AR | 10 | -0.167 | [-0.400, +0.000] | nan |
| V5_chunk_enriched_prose_facts vs A1 — CR | 10 | +0.011 | [-0.089, +0.100] | 0.7353 |
| V5_chunk_enriched_prose_facts vs A1 — G | 10 | +0.075 | [-0.075, +0.300] | nan |
| V5_lite_chunk_enriched vs A1 — AR | 10 | -0.200 | [-0.433, +0.000] | nan |
| V5_lite_chunk_enriched vs A1 — CR | 10 | +0.044 | [-0.056, +0.144] | 0.3105 |
| V5_lite_chunk_enriched vs A1 — G | 10 | +0.075 | [-0.075, +0.300] | nan |

### `REFERENCES_STATUTE`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_kg_expanded vs A1 — AR | 45 | -0.044 | [-0.163, +0.074] | 0.5940 |
| B_kg_expanded vs A1 — CR | 45 | +0.020 | [-0.035, +0.081] | 0.6733 |
| B_kg_expanded vs A1 — G | 45 | +0.056 | [-0.045, +0.163] | 0.3945 |
| B_plus_kg vs A1 — AR | 45 | -0.119 | [-0.244, -0.007] | 0.0665 |
| B_plus_kg vs A1 — CR | 45 | +0.057 | [-0.002, +0.126] | 0.1702 |
| B_plus_kg vs A1 — G | 45 | +0.058 | [-0.065, +0.182] | 0.3491 |
| C_plus_kg_prose_facts vs A1 — AR | 45 | -0.044 | [-0.163, +0.074] | 0.4769 |
| C_plus_kg_prose_facts vs A1 — CR | 45 | +0.126 | [+0.057, +0.205] | 0.0011 |
| C_plus_kg_prose_facts vs A1 — G | 45 | +0.170 | [+0.052, +0.288] | 0.0100 |
| V5_chunk_enriched_prose_facts vs A1 — AR | 45 | -0.141 | [-0.267, -0.015] | 0.0597 |
| V5_chunk_enriched_prose_facts vs A1 — CR | 45 | +0.077 | [+0.002, +0.158] | 0.1207 |
| V5_chunk_enriched_prose_facts vs A1 — G | 45 | +0.022 | [-0.093, +0.142] | 0.5277 |
| V5_lite_chunk_enriched vs A1 — AR | 45 | -0.148 | [-0.289, -0.000] | 0.0759 |
| V5_lite_chunk_enriched vs A1 — CR | 45 | +0.035 | [-0.032, +0.109] | 0.5435 |
| V5_lite_chunk_enriched vs A1 — G | 45 | +0.005 | [-0.107, +0.119] | 0.8446 |

## Notes

- Cliff's δ interpretation: |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, ≥ 0.474 large.
- Holm-Bonferroni applied across all (pair × metric) tests in section 1.
- Bootstrap CIs use 5000 resamples, percentile method, seed=42.