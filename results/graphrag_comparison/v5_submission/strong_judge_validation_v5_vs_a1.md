# Strong-judge validation — Claude Sonnet 4.6

Items judged: 60 (local=30, multihop=10, global=20).
Failures: 0.
Judge model: `claude-sonnet-4-6`.

## Local + multi-hop

| Bench | Pref Strong A1 | Pref Strong C | Pref Strong Tie | Halluc A1 | Halluc C |
|---|---:|---:|---:|---:|---:|
| local | 11 | 7 | 12 | 17 | 16 |
| multihop | 3 | 1 | 6 | 9 | 6 |

## Mean correctness / groundedness (1-5 scale)

| Bench | Correct A1 | Correct C | Ground A1 | Ground C |
|---|---:|---:|---:|---:|
| local | 2.53 | 2.60 | 2.13 | 2.33 |
| multihop | 2.10 | 1.90 | 1.80 | 1.50 |

## Global (D vs A1)

| Criterion | Strong: A1 | Strong: D | Tie |
|---|---:|---:|---:|
| comprehensiveness | 0 | 20 | 0 |
| diversity | 0 | 20 | 0 |
| empowerment | 0 | 20 | 0 |
| directness | 5 | 14 | 1 |

**Agreement with v2 judge (gpt-4o-mini):** 20/20 items.

## Headline

- Strong-judge preferences should not invert the v3/v4 headline claims:
  C ≥ A1 on local (esp. CR/G); D ≥ A1 on broad sensemaking; A1 competitive on directness under length control.
- Disagreement >40% on any single criterion is a flag for the discussion section.