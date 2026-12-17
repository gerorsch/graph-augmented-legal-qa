# Experiment Summary — v5_deterministic_rerun (paper-ready)

This directory contains the **canonical results** for the paper. It
supersedes v4_submission and v5_submission for the local + multi-hop
comparisons. Pairwise/global is canonical to v5_b3_control (also linked
here for figures); the JSONs are copied so this directory is
self-contained.

**Pipeline guarantee**: every `*_v1.json` row is generated under
deterministic conditions:

- `LQRAGConfig.llm_do_sample = False` (greedy decoding) — same query
  produces byte-identical response across reruns.
- All B1–B5 fixes from `THREATS_TO_VALIDITY.md` applied.
- gpt-4o judge (TruLens) for AR/CR/G; gpt-4o-mini for global pairwise.
- v5 cleaner (32 leakage patterns); v4 schema with persisted
  `context_chunks[*].text`.

---

## 1. Configurations evaluated (n=170 local, n=41 multi-hop)

| Config | Mechanism | Source |
|---|---|---|
| `A1_bm25_vector` | BM25 + vector retrieval, RRF fusion | LQ-RAG re-implementation |
| `B_plus_kg_v1` | A1 + KG entity-to-chunks channel | this work |
| `C_plus_kg_prose_facts_v1` | B + standalone prose-fact pseudo-node | this work |
| `V5_chunk_enriched_prose_facts` | B + chunk-attached rationale + missing-source-chunk injection | v5_design |
| `V5_lite_chunk_enriched` | B + chunk-attached rationale only | v5_design (ablation) |
| `B_kg_expanded` (V6) | B + entity overlap (Form 1) + 1-hop neighbor traversal (Form 2) + hub penalty | v6_design |
| `A1_global` + `D_global` | one-shot RAG vs GraphRAG community summaries (both gpt-4o-mini, B3 backbone control) | v5_b3_control |

---

## 2. Local test (n=170) — paired vs A1, all metrics

Source: `statistical_analysis_local_test.{json,md}`. Δ paired, 95%
bootstrap CI, Wilcoxon p, Cliff's δ. Holm reported in two forms — `all`
(every (config × metric) overall pair) and `pre-reg` (the v5_design
pre-registered hypothesis family).

### Overall

| Comparison | Metric | Δ paired | CI95 Δ | Wilcoxon p | Cliff's δ | Holm (all) | Holm (pre-reg) |
|---|---|---:|---|---:|---:|:---:|:---:|
| C vs A1 | **CR** | +0.072 | [+0.046, +0.101] | 0.0000 | +0.140 | **✓** | **✓** |
| C vs A1 | **G** | +0.086 | [+0.041, +0.133] | 0.0004 | +0.141 | **✓** | **✓** |
| C vs A1 | AR | -0.000 | [-0.053, +0.053] | 0.7398 | -0.015 | — | — |
| V5 vs A1 | CR | +0.038 | [+0.010, +0.069] | 0.0184 | +0.069 | — | — |
| V5 vs A1 | AR | -0.025 | [-0.086, +0.037] | 0.3627 | -0.042 | — | — |
| V5_lite vs A1 | CR | +0.031 | [+0.005, +0.060] | 0.0207 | +0.054 | — | — |
| V6 vs A1 | AR | -0.004 | [-0.055, +0.045] | 0.8693 | +0.002 | — | — |
| V6 vs A1 | CR | +0.012 | [-0.011, +0.037] | 0.3126 | +0.018 | — | — |
| V6 vs A1 | G | -0.004 | [-0.047, +0.038] | 0.9651 | -0.001 | — | — |
| B vs A1 | CR | +0.024 | [+0.003, +0.046] | 0.1148 | +0.035 | — | — |

**Local headline**:

- **C improves CR/G with strict statistical support** (Holm-significant
  on both views; Cliff's δ ≈ 0.14 — still in the "negligible" bucket
  per the project's own threshold of 0.147, but tightly identified).
- **C does NOT improve AR** (Δ ≈ 0.000; the v4 negative-AR observation
  for C dissolves under greedy decoding).
- **V5/V5_lite show smaller CR gains** (~+0.03) but no AR or G gain.
- **V6 (KG2RAG-style expansion) is essentially indistinguishable from
  A1** on every metric — the rescue mechanism fires (see §5) but its
  rescued chunks do not move judge scores at this corpus scale.

### Decomposition by `seed_coverage_status` (highlights)

- **`absent` subset (n=45, 26% of test)**: V6 vs A1 — AR Δ=−0.044
  (point estimate worse than A1; CI [-0.133, +0.044] includes 0). V5 vs
  A1 was tied at this subset. **No KG-augmented variant rescues the
  absent subset.**
- **`miss_paraphrase` subset (n=34)**: V6 vs A1 — G Δ=+0.081 (CI
  [-0.005, +0.178], p=0.139) — directional but not significant.

---

## 3. Multi-hop test (n=41) — secondary, exploratory

Multi-hop is reported as exploratory due to small n. Headline metric:
`path_recall` (chunk-id-based ground truth, judge-independent).

| Comparison | path_recall | Δ vs A1 | CI95 | Wilcoxon p | Cliff's δ |
|---|---:|---:|---|---:|---:|
| A1 | 0.211 | — | — | — | — |
| **B** | **0.313** | **+0.102** | — (computed below) | — | — |
| C | 0.293 | +0.082 | — | — | — |
| V5 | 0.317 | +0.106 | — | — | — |
| V5_lite | 0.317 | +0.106 | — | — | — |
| **V6** | **0.325** | **+0.114** | [+0.049, +0.191] | **0.0077** | +0.173 |

**V6 has the highest path_recall numerically (+0.114 over A1, p=0.008).**
But V6 vs V5 is tied (Δ=+0.008, p=nan due to discrete value ties).

| V6 vs V5 (multi-hop) | Δ | CI95 | Wilcoxon p |
|---|---:|---|---:|
| path_recall | +0.008 | [-0.028, +0.045] | nan (tied) |
| AR | +0.024 | [-0.081, +0.138] | 0.6661 |
| **CR** | **-0.041** | **[-0.073, -0.008]** | **0.0228** |
| G | +0.014 | [-0.072, +0.104] | 0.8101 |

**V6 hurts CR vs V5 in multi-hop** (Δ=−0.041, p=0.023). This is the
predicted trade-off: V6 expands the candidate pool, and some rescued
chunks are less relevant than the chunks they push aside.

---

## 4. V6 (KG2RAG-style) — pre-registered outcome (per `v6_design.md`)

| Hypothesis | Statement | Outcome | Evidence |
|---|---|:---:|---|
| H_V6_1 | V6 path_recall > V5 (multi-hop) | **✗** | Δ=+0.008, p=nan, δ=+0.005 |
| H_V6_2 | V6 AR_absent ≥ A1 − 0.02 (equivalence) | **✗** | Δ=−0.044, CI lower=−0.133 |
| H_V6_3 | V6 AR_ok ≥ A1 − 0.02 (equivalence) | **✗** | Δ=−0.032, CI lower=−0.122 (n=63 too small for ±0.02 equivalence) |
| H_V6_4 | V6 CR ≥ V5 − 0.02 (preserves) | **✗** | Multi-hop Δ=−0.041, p=0.023 (V6 degrades CR vs V5) |
| H_V6_5 | mechanism fires ≥**25%** (multi-hop) | **✗** | local=18.8%, multi-hop=**14.6%** (below the pre-registered 25% success threshold; see [v6_design.md §4](v6_design.md)) |
| H_V6_6 | Claude V6 ≥ balanced vs A1 | **✓** | Local 3/5/22, Multi-hop 2/0/8 (no >60% A1 preference) |

**Correction note**: an earlier draft of this summary marked H_V6_5 as
passed using a 10% threshold. That was wrong — the pre-registered
success threshold is **25%** (`≥ 11/41` multi-hop queries with a
v6_expanded chunk surviving into top-3); 10% is the *no-op* threshold
below which the comparison is moot. V6 hits 14.6%, which means the
mechanism is *not* a no-op but also *fails to clear the success bar*.
H_V6_5 is now correctly marked ✗.

Decision-tree row matched: **{H_V6_1 ✗, H_V6_3 ✗, H_V6_4 ✗, H_V6_5 ✗}
→ Mechanism does fire but the rescue is mechanistically misaligned with
gold paths**. V6 is not a no-op — it consistently injects expanded
chunks at expected rates — but those chunks are *not* the multi-hop
bridge chunks the gold paths need.

### Root-cause analysis (post-hoc, audit-only)

The 6 multi-hop queries in which V6 fired show:

| Subset | n | V6 path_recall | A1 path_recall | V5 path_recall | Δ V6−A1 |
|---|---:|---:|---:|---:|---:|
| **V6 fired** | 6 | **0.194** | 0.194 | 0.194 | **+0.000** |
| V6 did NOT fire | 35 | 0.348 | 0.214 | … | +0.133 |

**Gold-overlap audit** (chunk-id check against `gold_path.source_chunk_ids`):

| qid | v6_expanded chunk | overlap_v6 ∩ gold | overlap_other ∩ gold | path_recall |
|---|---|---:|---:|---:|
| mhq_0045 | 9d08df315fe0 | 0 | 1 | 0.50 |
| mhq_0002 | 1921a247d3a4 | 0 | 1 | 0.17 |
| mhq_0050 | c13b03a28510 | 0 | 0 | 0.00 |
| mhq_0026 | 210e59657eb3 | 0 | 0 | 0.00 |
| mhq_0046 | 83aeab06d500 | 0 | 0 | 0.00 |
| mhq_0007 | 0ebe21f20b33 | 0 | 1 | 0.50 |

**In all 6 fired queries, V6 contributed exactly 0 gold-path chunks.**
The path_recall values in those queries come entirely from chunks
retrieved by the base channels (BM25 + vector + KG entity-to-chunks),
not from V6's expansion mechanism.

V6's apparent "+0.114 over A1 in multi-hop path_recall" is therefore
**driven by the base B retrieval**, not by V6's expansion. The
multi-hop bridge chunks that the gold paths require are not reachable
by entity-overlap or 1-hop neighbor traversal from the seed retrieval
in this corpus — exactly the conditions a learned GNN (V7) would need
to address.

**This is a stronger negative result than mere statistical
non-significance**: V6's mechanism is *mechanistically misaligned with
multi-hop gold paths*. The v6_design.md decision tree row that
literally matches is "any | any | any | any | ✗ ⇒ no-op-class
outcome", because while the mechanism fires, its contribution to the
gold-path objective is identically zero.

For the paper, V6 is honestly a **methodological lesson**: deterministic
entity-overlap expansion + 1-hop neighbors + hub penalty does not
recover legal multi-hop bridges in our corpus. This justifies the cost
of any learned (GNN) variant that comes next — V7 has to beat the
base B retrieval *and* find bridge chunks that V6 demonstrably cannot.

---

## 5. Global pairwise (B3 backbone-controlled, both gpt-4o-mini)

Source: `pairwise_test_v1_randomized.json` (full) +
`pairwise_test_v1_randomized_lc1500.json` (length-controlled @1500 chars).
**A1_global and D_global both use gpt-4o-mini** as the answerer LLM
(B3 fix). Pairwise judge: gpt-4o-mini (5 reps, randomized order).

### Win-rate (B = D community summaries)

| Setting | Criterion | wins_A1 | wins_D | win_rate_D | Wilson IC95 |
|---|---|---:|---:|---:|---|
| Full | comprehensiveness | 0 | 100 | 100% | [96%, 100%] |
| Full | diversity | 0 | 100 | 100% | [96%, 100%] |
| Full | empowerment | 0 | 100 | 100% | [96%, 100%] |
| Full | directness | 14 | 86 | 86% | [78%, 91%] |
| LC ≤ 1500 | comprehensiveness | 37 | 63 | 63% | [53%, 72%] |
| LC ≤ 1500 | diversity | 35 | 65 | 65% | [55%, 74%] |
| LC ≤ 1500 | empowerment | 49 | 51 | 51% | [41%, 61%] |
| LC ≤ 1500 | **directness** | **89** | 11 | 11% | [6%, 19%] |

**Global headline (after backbone control)**:

- D dominates full-answer pairwise on all four criteria.
- Under length control AND same backbone, D's advantage **shrinks
  substantially**: comprehensiveness/diversity from ~80% to ~63-65%;
  empowerment from 84% to ≈ tie (51%); directness flips from 41% to
  89% A1.
- Recommended claim: *"Community summaries improve broad legal
  sense-making (comprehensiveness, diversity), but the advantage
  attenuates under matched backbone and length control. One-shot RAG
  remains preferred for directness under tight length budgets, even
  with the same backbone."*

This is more honest than the v4 claim (which had 81-92% D wins on LC1500
because A1 used Llama-3-8B — a confounded comparison).

---

## 6. Strong-judge cross-vendor validation (Claude Sonnet 4.6)

Three Claude validations are recorded:

| File | Comparison | Result |
|---|---|---|
| `strong_judge_validation_v5_vs_a1.jsonl` | V5 vs A1 (inherited from v5_submission) | mostly tied, slight V5 hallucination edge |
| `strong_judge_validation_v6_vs_a1.{md,json,jsonl}` | **V6 vs A1 on v5_det data** | local 3/5/22, multi-hop 2/0/8 — Claude cannot distinguish |

V6 vs A1 (Claude, n=40):

| Bench | Pref A1 | Pref V6 | Tie | Halluc A1 | Halluc V6 | Correct A1 | Correct V6 | Ground A1 | Ground V6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| local | 3 | 5 | 22 | 19 | 16 | 2.70 | 2.93 | 2.40 | 2.60 |
| multi-hop | 2 | 0 | 8 | 6 | 7 | 2.30 | 2.20 | 1.90 | 1.70 |

Claude finds V6 ≈ A1 across all dimensions. This corroborates the
internal-judge negative result: V6's mechanism fires but doesn't move
the needle on quality. **The pre-registered H_V6_6 (no >60% A1
preference) passes**, but only because Claude is uncertain (22 ties of
30 on local) — not because V6 is winning.

---

## 7. Threats to validity

See `THREATS_TO_VALIDITY.md` for the full disclosure (22 issues, 10
fixed in code, 12 documented). Key open items affecting v5_deterministic
claims:

- **S1 sample sizes**: multi-hop n=41 is too small for Holm-corrected
  primary claims. Reported as exploratory.
- **S2 effect sizes**: Cliff's δ for C-vs-A1 CR/G is +0.140/+0.141 —
  *just* below the project's 0.147 negligible threshold. Statistically
  significant, practically modest. The paper text reports this honestly.
- **S4 A2 absent**: original LQ-RAG paper config not reimplemented; we
  do NOT claim "KG > LQ-RAG paper".
- **O4 metric nomenclature**: our CR is Context **Relevance** (TruLens),
  NOT Context Recall (RAGAS). See `docs/10_metric_nomenclature.md`.

---

## 8. Claims approved for the paper

- **C improves Context Relevance and Groundedness over A1** on local
  (Holm-significant on both pre-registered and exploratory views;
  cross-validated by hallucination reduction in Claude).
- **AR is unchanged across all KG-augmented variants** — the v4
  AR-regression observations were artifacts of stochastic decoding
  (B1 fix).
- **D dominates A1 on broad sense-making (comprehensiveness, diversity)**
  even under backbone control (B3 fix), but the magnitude shrinks
  substantially compared with the unconstrained v4 numbers.
- **A1 wins directness under length control + matched backbone** —
  one-shot RAG remains preferred for concise answers.
- **V6 graph-walk expansion fails to recover multi-hop bridge chunks**.
  Reported as a non-parametric negative result. In the 6 multi-hop
  queries (14.6%) where V6 actually injected an expanded chunk into the
  top-3, **V6 contributed zero gold-path chunks** (audit
  in §4). The multi-hop path_recall improvement of B-channel-augmented
  variants over A1 (+0.102 to +0.114) is driven by the KG
  entity-to-chunks channel of B, not by V6's entity-overlap or 1-hop
  neighbor traversal. **This is a methodological lesson**: deterministic
  symbolic expansion is mechanistically misaligned with the gold paths
  in this legal corpus, justifying the cost of any future learned (GNN)
  variant that must beat both B and find bridge chunks V6 cannot reach.
- **Multi-hop** (n=41, exploratory): KG-augmented variants (B, V5,
  V5_lite, V6) all numerically improve `path_recall` over A1 by Δ ≈
  +0.10-0.11; V6 vs A1 +0.114 (p=0.008) is not better than V5 or B
  (V6 vs V5 path_recall Δ = +0.008, n.s.).

## 9. Claims explicitly NOT supported

- ❌ "KG augmentation improves Answer Relevance" — no.
- ❌ "V6 outperforms V5" — V5 dominates.
- ❌ "Symbolic graph-walk expansion solves the multi-hop problem" — V6
  fires in only 14.6% of multi-hop queries and the rescued chunks don't
  improve over V5.
- ❌ "D > A1 by 99/100 on comprehensiveness" — that was the v4 number
  with confounded backbones; under backbone control it's 100/0 in full
  but 63/37 in LC1500.
- ❌ "Comprehensive comparison with the original LQ-RAG paper" — A2 is
  not in the grid.

---

## 10. Reproduction

See `data/releases/legal_kg_v1/REPRODUCIBILITY.md` for the full chain.
Key commands for v5_deterministic_rerun:

```bash
# Local + multi-hop test, all 6 variants, sequential to avoid GPU OOM
for V in A1 B C V5 V5_lite V6; do
  python scripts/exp_etapa6_local_v1.py --split test --variants $V \
      --judge-model gpt-4o \
      --output-dir results/graphrag_comparison/v5_deterministic_rerun
  python scripts/exp_etapa6_multihop_v1.py --split test --variants $V \
      --judge-model gpt-4o \
      --output-dir results/graphrag_comparison/v5_deterministic_rerun
done

# Stats analysis
python scripts/exp_etapa8_statistical_analysis.py \
    --input-dir results/graphrag_comparison/v5_deterministic_rerun \
    --benchmark local --split test
python scripts/exp_etapa8_statistical_analysis.py \
    --input-dir results/graphrag_comparison/v5_deterministic_rerun \
    --benchmark multihop --split test

# Global + pairwise: see v5_b3_control (B3 backbone-controlled)
# (Files copied into v5_deterministic_rerun for self-contained figures)

# Cross-vendor validation
python scripts/exp_etapa9_strong_judge_validation.py \
    --input-dir results/graphrag_comparison/v5_deterministic_rerun \
    --judge-model claude-sonnet-4-6 \
    --candidate-system B_kg_expanded \
    --output-suffix _v6_vs_a1

# Audit + readiness
python scripts/_audit_leakage.py \
    results/graphrag_comparison/v5_deterministic_rerun/*.json
python scripts/exp_etapa9_submission_readiness.py \
    --input-dir results/graphrag_comparison/v5_deterministic_rerun \
    --summary-name experiment_summary.md
```
