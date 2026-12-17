# Strong-judge validation — Claude Sonnet 4.6

Items judged: 60 (local=30, multihop=10, global=20).
Failures: 0.
Judge model: `claude-sonnet-4-6`.

## Local + multi-hop

| Bench | Pref Strong A1 | Pref Strong C | Pref Strong Tie | Halluc A1 | Halluc C |
|---|---:|---:|---:|---:|---:|
| local | 11 | 12 | 7 | 18 | 10 |
| multihop | 4 | 3 | 3 | 8 | 5 |

## Mean correctness / groundedness (1-5 scale)

| Bench | Correct A1 | Correct C | Ground A1 | Ground C |
|---|---:|---:|---:|---:|
| local | 2.63 | 2.80 | 2.40 | 2.90 |
| multihop | 2.20 | 2.20 | 1.90 | 2.00 |

## Global (D vs A1)

| Criterion | Strong: A1 | Strong: D | Tie |
|---|---:|---:|---:|
| comprehensiveness | 0 | 20 | 0 |
| diversity | 0 | 20 | 0 |
| empowerment | 0 | 20 | 0 |
| directness | 4 | 16 | 0 |

**Agreement with v2 judge (gpt-4o-mini):** 20/20 items.

## Headline

- Strong-judge preferences should not invert the v3/v4 headline claims:
  C ≥ A1 on local (esp. CR/G); D ≥ A1 on broad sensemaking; A1 competitive on directness under length control.
- Disagreement >40% on any single criterion is a flag for the discussion section.