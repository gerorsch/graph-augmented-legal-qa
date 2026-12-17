# Statistical Analysis — multihop test

Tests: Wilcoxon signed-rank (paired, two-tailed), paired bootstrap mean diff (95% CI, 5000 resamples), sign test, Cliff's delta. Holm-Bonferroni correction across pairs × metrics within "overall".

## 1. Overall (all queries)

| Comparison | Metric | n | mean_A | mean_B | Δ paired | CI95 Δ | Wilcoxon p | Sign p | Cliff's δ | Holm-sig (α=0.05) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|:---:|
| B_plus_kg vs A1 — AR | — | 41 | 0.602 | 0.675 | +0.073 | [-0.065, +0.203] | 0.2312 | 0.2295 | +0.104 |  |
| B_plus_kg vs A1 — CR | — | 41 | 0.564 | 0.591 | +0.027 | [+0.003, +0.054] | 0.1033 | 0.2101 | +0.055 |  |
| B_plus_kg vs A1 — G | — | 41 | 0.645 | 0.574 | -0.071 | [-0.137, -0.007] | 0.0457 | 0.0410 | -0.190 |  |
| C_plus_kg_prose_facts vs A1 — AR | — | 41 | 0.602 | 0.691 | +0.089 | [-0.049, +0.228] | 0.2919 | 0.3269 | +0.120 |  |
| C_plus_kg_prose_facts vs A1 — CR | — | 41 | 0.564 | 0.621 | +0.057 | [+0.019, +0.098] | 0.0152 | 0.0522 | +0.136 |  |
| C_plus_kg_prose_facts vs A1 — G | — | 41 | 0.645 | 0.651 | +0.006 | [-0.054, +0.062] | 0.5170 | 0.8555 | +0.049 |  |

## 2. Subset: status != absent (where KG can theoretically help)

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 41 | +0.073 | [-0.065, +0.203] | 0.2312 |
| B_plus_kg vs A1 — CR | 41 | +0.027 | [+0.003, +0.054] | 0.1033 |
| B_plus_kg vs A1 — G | 41 | -0.071 | [-0.137, -0.007] | 0.0457 |
| C_plus_kg_prose_facts vs A1 — AR | 41 | +0.089 | [-0.049, +0.228] | 0.2919 |
| C_plus_kg_prose_facts vs A1 — CR | 41 | +0.057 | [+0.019, +0.098] | 0.0152 |
| C_plus_kg_prose_facts vs A1 — G | 41 | +0.006 | [-0.054, +0.062] | 0.5170 |

## 3. By seed_coverage_status

## 4. By relation_type (n ≥ 10)

### `?`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|

## Notes

- Cliff's δ interpretation: |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, ≥ 0.474 large.
- Holm-Bonferroni applied across all (pair × metric) tests in section 1.
- Bootstrap CIs use 5000 resamples, percentile method, seed=42.