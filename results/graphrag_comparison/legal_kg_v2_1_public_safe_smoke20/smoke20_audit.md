# Smoke20 Audit - legal_kg_v2_1_public_safe

Date: 2026-05-10

Scope: manual sanity audit of the 17 `test` local queries used in the first A1/B smoke run.

## Summary

The smoke run is usable as a pipeline check, but it should not be treated as the final benchmark sample. Most queries are answerable and aligned with their public-safe relation, but two items deserve special handling before scaling:

| query_id | status | reason |
|---|---|---|
| `lqv2_0020` | reject | The query asks how the Fourteenth Amendment affects federal preemption of Washington oil tanker regulations. The supporting issue is Supremacy Clause / federal preemption / Commerce Clause, not the Fourteenth Amendment. This is a malformed gold anchor. |
| `lqv2_0011` | suspect | The query asks how the Fifth Amendment relates to searches in closely regulated industries. This likely conflates the Fifth Amendment with Fourth Amendment administrative-search doctrine. Keep only if source inspection confirms the gold anchor. |

## Metric Symptoms

`lqv2_0020` is also the weakest item metrically:

| query_id | relation | hit_gold_top3 | AR | CR | G |
|---|---|---:|---:|---:|---:|
| `lqv2_0020` | `REFERENCES_STATUTE` | false | 0.333 | 0.444 | 0.556 |
| `lqv2_0011` | `REFERENCES_STATUTE` | true | 0.667 | 0.333 | 0.667 |

Several other queries miss the exact gold chunk while still retrieving semantically equivalent duplicate material from another source. These are not necessarily invalid, but they show that HR@3 should be interpreted as exact-anchor recall rather than semantic recall.

## Decision For Larger Run

Proceed with a larger local benchmark, but treat this smoke run as a calibration artifact only.

For the larger run:

- keep only public-safe relations: `CITES`, `REFERENCES_STATUTE`, `INTERPRETS`;
- use stronger relation balancing, because the public-safe KG has only three relation families;
- inspect low-scoring items after the larger run before using the table in the paper.
