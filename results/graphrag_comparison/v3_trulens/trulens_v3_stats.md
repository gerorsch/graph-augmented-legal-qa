# v3 A/B/C TruLens statistical analysis

Paired set: **218** queries judged in all three configs (full n: A=219, B=218, C=219).

## Headline means (each config's full set)

| config | AR | CR | G |
|---|--:|--:|--:|
| A | 0.763 | 0.720 | 0.785 |
| B | 0.795 | 0.727 | 0.794 |
| C | 0.776 | 0.728 | 0.803 |

## Paired comparisons (Holm-Bonferroni across 9 tests)

| comparison | metric | Δ mean | 95% CI | Wilcoxon p | Cliff's δ | sig |
|---|---|--:|---|--:|--:|:--:|
| B-A | AR | +0.029 | [-0.009, +0.069] | 0.1356 | +0.043 | no |
| B-A | CR | +0.006 | [-0.008, +0.019] | 0.5546 | +0.008 | no |
| B-A | G | +0.008 | [-0.021, +0.036] | 0.4454 | +0.011 | no |
| C-A | AR | +0.014 | [-0.026, +0.058] | 0.5757 | +0.019 | no |
| C-A | CR | +0.007 | [-0.007, +0.022] | 0.1774 | +0.015 | no |
| C-A | G | +0.018 | [-0.009, +0.045] | 0.3532 | +0.024 | no |
| C-B | AR | -0.015 | [-0.043, +0.014] | 0.1921 | -0.025 | no |
| C-B | CR | +0.002 | [-0.011, +0.013] | 0.5519 | +0.007 | no |
| C-B | G | +0.010 | [-0.012, +0.032] | 0.4497 | +0.013 | no |
