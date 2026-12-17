# Strong-judge validation — Claude Sonnet 4.6

Items judged: 40 (local=30, multihop=10, global=0).
Failures: 0.
Judge model: `claude-sonnet-4-6`.
Candidate compared against A1: `B_kg_expanded`.

**Note**: in the prompt template the candidate is labeled 'Answer C', so the JSONL field `expected.preference` carries values 'A' / 'C' / 'tie'. The column header below uses the actual candidate name (`B_kg_expanded`) for clarity.

## Local + multi-hop

| Bench | Pref Strong A1 | Pref Strong B_kg_expanded | Pref Strong Tie | Halluc A1 | Halluc B_kg_expanded |
|---|---:|---:|---:|---:|---:|
| local | 3 | 3 | 24 | 19 | 16 |
| multihop | 1 | 0 | 9 | 6 | 7 |

## Mean correctness / groundedness (1-5 scale)

| Bench | Correct A1 | Correct B_kg_expanded | Ground A1 | Ground B_kg_expanded |
|---|---:|---:|---:|---:|
| local | 2.73 | 2.97 | 2.43 | 2.70 |
| multihop | 2.20 | 2.20 | 1.90 | 1.80 |

## Headline

- Strong-judge preferences should not invert the v3/v4 headline claims:
  C ≥ A1 on local (esp. CR/G); D ≥ A1 on broad sensemaking; A1 competitive on directness under length control.
- Disagreement >40% on any single criterion is a flag for the discussion section.