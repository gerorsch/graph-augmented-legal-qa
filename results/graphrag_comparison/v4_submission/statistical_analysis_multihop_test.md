# Statistical Analysis — multihop test

Tests: Wilcoxon signed-rank (paired, two-tailed), paired bootstrap mean diff (95% CI, 5000 resamples), sign test, Cliff's delta. Holm-Bonferroni correction across pairs × metrics within "overall".

## 1. Overall (all queries)

| Comparison | Metric | n | mean_A | mean_B | Δ paired | CI95 Δ | Wilcoxon p | Sign p | Cliff's δ | Holm-sig (α=0.05) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|:---:|
| B_plus_kg vs A1 — AR | — | 41 | 0.756 | 0.748 | -0.008 | [-0.146, +0.130] | 0.7628 | 1.0000 | -0.020 |  |
| B_plus_kg vs A1 — CR | — | 41 | 0.458 | 0.504 | +0.046 | [+0.014, +0.079] | 0.0041 | 0.0266 | +0.082 | ✓ |
| B_plus_kg vs A1 — G | — | 41 | 0.571 | 0.665 | +0.094 | [-0.000, +0.191] | 0.0697 | 0.2962 | +0.149 |  |
| C_plus_kg_prose_facts vs A1 — AR | — | 41 | 0.756 | 0.772 | +0.016 | [-0.106, +0.138] | 1.0000 | 0.5811 | +0.039 |  |
| C_plus_kg_prose_facts vs A1 — CR | — | 41 | 0.458 | 0.491 | +0.033 | [-0.005, +0.070] | 0.0736 | 0.1078 | +0.060 |  |
| C_plus_kg_prose_facts vs A1 — G | — | 41 | 0.571 | 0.663 | +0.091 | [+0.001, +0.185] | 0.0631 | 0.2962 | +0.131 |  |

## 2. Subset: status != absent (where KG can theoretically help)

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|
| B_plus_kg vs A1 — AR | 41 | -0.008 | [-0.146, +0.130] | 0.7628 |
| B_plus_kg vs A1 — CR | 41 | +0.046 | [+0.014, +0.079] | 0.0041 |
| B_plus_kg vs A1 — G | 41 | +0.094 | [-0.000, +0.191] | 0.0697 |
| C_plus_kg_prose_facts vs A1 — AR | 41 | +0.016 | [-0.106, +0.138] | 1.0000 |
| C_plus_kg_prose_facts vs A1 — CR | 41 | +0.033 | [-0.005, +0.070] | 0.0736 |
| C_plus_kg_prose_facts vs A1 — G | 41 | +0.091 | [+0.001, +0.185] | 0.0631 |

## 3. By seed_coverage_status

## 4. By relation_type (n ≥ 10)

### `?`

| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |
|---|---:|---:|---|---:|

## Notes

- Cliff's δ interpretation: |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, ≥ 0.474 large.
- Holm-Bonferroni applied across all (pair × metric) tests in section 1.
- Bootstrap CIs use 5000 resamples, percentile method, seed=42.