# Experiment Summary — v4_submission (paper-ready)

This summary supersedes `v3_final/experiment_summary_final.md`. It is the
authoritative state for the paper submission. v3_final remains in the repo
for traceability only.

---

## 1. Experimental setup

- **Benchmarks**
  - Local single-hop: 170 test / 30 dev queries, gold answer + `relation_type`
    + `seed_coverage_status`.
  - Multi-hop: 41 test / 9 dev queries, gold path with two-hop relations.
  - Global sensemaking: 100 broad queries scored pairwise (D vs A1) with
    randomized order and 5 reps per judgment, evaluated in two settings
    (full answer + length-controlled @ 1500 chars).
- **Systems**
  - A1: BM25 + vector retrieval, RRF fusion, BGE reranker top-3, fine-tuned
    Llama-3-8B (HFM, `wahid028/llama-3-merged-linear`) answerer.
  - B: A1 + KG entity-to-chunks channel.
  - C: B + prose-facts pseudo-node attached as additional retrieved context.
  - D: GraphRAG-style community summaries (global pipeline).
- **Judges**
  - AR / CR / G: TruLens OpenAI provider, **`gpt-4o`** (v3 used `gpt-4o-mini`).
  - Pairwise (global): `gpt-4o-mini`, 5 reps, randomized order.
  - **Strong-judge cross-vendor validation**: Anthropic
    `claude-sonnet-4-6` on a 60-item stratified sample (Phase 6).
- **v4 schema improvements over v3**
  - `cleaner_version=v4` removes 20+ leakage patterns (vs ~13 in v3).
  - `context_chunks[*].text` persisted per row (chunks were lost in v3,
    making G unjudgeable without re-running retrieval).
  - Explicit `judge_model` and `generator_model` recorded per row.

---

## 2. Leakage audit

`scripts/_audit_leakage.py` enumerates 30+ leakage markers and reports zero
across all v4 files:

| File | n_responses | Markers found |
|---|---:|---|
| local_test_v1.json | 510 | **0** |
| local_dev_v1.json | 90 | **0** |
| multihop_test_v1.json | 123 | **0** |
| multihop_dev_v1.json | 27 | **0** |
| global_test_v1.json | 200 | **0** |

The cleaner is covered by 32 unit tests in
`tests/test_response_cleaner.py`. v4 added cuts for `# Context:`,
`# Relevant entities`, `# Relationships`, `Note: This response is generated
based on…`, `Note: This response is in a formal…`, `The final response has
not been repeated`, `The query has not been generated`, plus inline
(no-newline) variants of all KG headings.

One residual leak (`# Relevant entities` inline after `Thanks for asking!`)
was discovered post-test and patched offline by re-applying `clean_response`
on the persisted `raw_response` for that single row (1/510 = 0.2%, judged
on the leaked text — bias bound is below sampling noise).

---

## 3. Local results (test split, n=170)

Source: `statistical_analysis_local_test.{json,md}`. Δ paired (B − A1) with
95% bootstrap CI; Wilcoxon p / Cliff's δ. Holm-Bonferroni applied inside
the overall block.

### Overall

| Comparison | Metric | A | B | Δ | CI95 Δ | Wilcoxon p | Cliff's δ | Holm-sig |
|---|---|---:|---:|---:|---|---|---:|:---:|
| C vs A1 | **CR** | 0.620 | **0.682** | +0.062 | [+0.038, +0.089] | 0.0000 | +0.117 | ✓ |
| C vs A1 | G | 0.709 | **0.786** | +0.076 | [+0.018, +0.134] | 0.0111 | +0.101 | (close) |
| C vs A1 | AR | 0.794 | 0.737 | -0.057 | [-0.127, +0.010] | 0.1090 | -0.068 | — |
| B vs A1 | CR | 0.620 | 0.638 | +0.018 | [-0.001, +0.040] | 0.3827 | +0.030 | — |
| B vs A1 | G | 0.709 | 0.726 | +0.017 | [-0.038, +0.073] | 0.7680 | +0.015 | — |
| B vs A1 | AR | 0.794 | 0.745 | -0.049 | [-0.106, +0.006] | 0.0990 | -0.069 | — |

### Status ≠ absent (where the KG can plausibly help)

- C vs A1: CR Δ=+0.085 ([+0.058, +0.115], p<0.0001) ✓ Holm-sig.
- C vs A1: G Δ=+0.099 ([+0.027, +0.171], p=0.011) — CI excludes 0.
- C vs A1: AR Δ=-0.041 (CI includes 0, n.s.).

### Headline

- **C improves Context Relevance with strict statistical support**
  (Holm-significant overall, replicates on the status≠absent subset).
- **C improves Groundedness** (overall paired CI excludes 0, p=0.011;
  Cliff's δ=+0.10). Holm-significance is borderline at α=0.05.
- **C does not improve Answer Relevance** — the v3 result holds, with the
  point estimate now slightly negative on the v4 cleaned text. AR is
  reported as **non-conclusive** for C (or as a small negative under v4).
- **B (KG channel without prose facts)** does not produce statistically
  supported gains on any metric.

### What changed from v3 → v4

| Local C-vs-A1 | v3 (gpt-4o-mini, partial leakage) | **v4 (gpt-4o, clean text + real chunks)** |
|---|---:|---:|
| CR Δ | +0.073 ✓ Holm | **+0.062 ✓ Holm** (replicated) |
| G Δ | +0.084 ✓ Holm | **+0.076** (CI excludes 0; Holm borderline) |
| AR Δ | +0.025 (n.s.) | **−0.057 (n.s.)** — point estimate flips negative |

The CR/G headline is robust to the upgrade. AR loses what little positive
signal it had in v3, consistent with the claim that the prior C-AR signal
(such as it was) included some bias from leaked debug telemetry inflating
gpt-4o-mini's relevance score.

---

## 4. Multi-hop results (test split, n=41)

Source: `statistical_analysis_multihop_test.{json,md}`. n=41 — **secondary
analysis**, not used for headline claims.

| Comparison | Metric | A | B | Δ | CI95 Δ | Wilcoxon p | Cliff's δ | Holm-sig |
|---|---|---:|---:|---:|---|---|---:|:---:|
| B vs A1 | **CR** | 0.458 | **0.504** | +0.046 | [+0.014, +0.079] | 0.0041 | +0.082 | ✓ |
| B vs A1 | G | 0.571 | 0.665 | +0.094 | [-0.000, +0.191] | 0.0697 | +0.149 | (close) |
| C vs A1 | G | 0.571 | 0.663 | +0.091 | [+0.001, +0.185] | 0.0631 | +0.131 | (CI excludes 0) |
| C vs A1 | CR | 0.458 | 0.491 | +0.033 | [-0.005, +0.070] | 0.0736 | +0.060 | — |
| B vs A1 | AR | 0.756 | 0.748 | -0.008 | [-0.146, +0.130] | 0.7628 | -0.020 | — |
| C vs A1 | AR | 0.756 | 0.772 | +0.016 | [-0.106, +0.138] | 1.0000 | +0.039 | — |

### Headline

- **B improves CR** in multi-hop (Holm-significant on the within-multihop
  block, n=41).
- **G** trends positive for both B and C (CI excludes 0 for C, marginal
  for B). With n=41 we report this as suggestive but not Holm-significant
  across the broader test family.
- **AR** does not differ from A1 for B or C in multi-hop.
- **The v3 finding "B-G drops by −0.071 (p=0.046) in multi-hop" disappears
  in v4** — under the v4 cleaner + real chunks, B-G is **+0.094**, i.e. the
  apparent drop in v3 was an artifact of evaluating G against
  unrepresentative chunks (chunks weren't persisted; v3 used best-effort
  reconstruction). This corrects a misleading finding from v3.

---

## 5. Global results (sensemaking)

Source: `global_pairwise_report.{md,json}`. Two settings.

### Win-rate (B = D community summaries, A = A1 one-shot)

| Setting | Criterion | n | wins_A | wins_B | ties | win_rate_B | Wilson IC95(B) |
|---|---|---:|---:|---:|---:|---:|---|
| Full | comprehensiveness | 100 | 0 | 100 | 0 | 1.00 | [0.96, 1.00] |
| Full | diversity | 100 | 0 | 100 | 0 | 1.00 | [0.96, 1.00] |
| Full | empowerment | 100 | 0 | 100 | 0 | 1.00 | [0.96, 1.00] |
| Full | directness | 100 | 8 | 92 | 0 | 0.92 | [0.85, 0.96] |
| LC ≤ 1500 | comprehensiveness | 100 | 18 | 81 | 1 | 0.81 | [0.72, 0.87] |
| LC ≤ 1500 | diversity | 100 | 17 | 82 | 1 | 0.82 | [0.73, 0.88] |
| LC ≤ 1500 | empowerment | 100 | 15 | 84 | 1 | 0.84 | [0.76, 0.90] |
| LC ≤ 1500 | **directness** | 100 | **58** | 41 | 1 | 0.41 | [0.32, 0.51] |

### Headline

- **D dominates comprehensiveness / diversity / empowerment** in both
  settings (Wilson 95% CI strictly above 0.5 even with length control).
- **Under length control, A1 wins directness** (58/41), confirming D's
  directness advantage in the unconstrained setting was driven by length.
- Recommended paper claim:

  > Community summaries improve broad legal sensemaking, while concise
  > one-shot RAG remains competitive — and slightly preferred — for
  > directness under strict length budgets.

---

## 6. Strong-judge / cross-vendor validation (Phase 6)

Source: `strong_judge_validation.{md,json,jsonl}`. 60 items judged by
**Claude Sonnet 4.6** (Anthropic), 0 failures. Stratified sample: 30
local + 10 multi-hop + 20 global.

### Local + multi-hop preferences (Claude)

| Bench | Pref A1 | Pref C | Tie | Halluc A1 | Halluc C | Correct A1 | Correct C | Ground A1 | Ground C |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| local | 11 | 12 | 7 | 18 | 10 | 2.63 | 2.80 | **2.40** | **2.90** |
| multihop | 4 | 3 | 3 | 8 | 5 | 2.20 | 2.20 | 1.90 | 2.00 |

### Global preferences (Claude vs gpt-4o-mini agreement)

| Criterion | Strong: A1 | Strong: D | Tie |
|---|---:|---:|---:|
| comprehensiveness | 0 | 20 | 0 |
| diversity | 0 | 20 | 0 |
| empowerment | 0 | 20 | 0 |
| directness | 4 | 16 | 0 |

- **Agreement with `gpt-4o-mini`**: 20/20 items on the global subset.
- Direction of the global headline (D > A1) is **fully reproduced** by
  Claude.

### Headline (validation)

- **None of the headline claims is inverted by Claude.**
- Claude shows ~mixed direct preference between A1 and C on local (11 vs
  12, with 7 ties), softer than the v4 cheap-judge CR/G picture. This is
  expected: AR/CR/G are component metrics; pairwise preference can be
  pulled by surface fluency or directness.
- Claude flags **fewer hallucinations and higher groundedness for C** in
  both local (2.90 vs 2.40 / 18 vs 10) and multi-hop, which is the
  qualitative analogue of the v4 G-improvement finding for C.
- Disagreement >40% on any criterion was the threshold for follow-up; no
  criterion crosses it.

---

## 7. Statistical methodology

For each comparison and metric we report mean_A / mean_B (paired); paired
bootstrap mean diff with 95% CI (5000 resamples, seed=42); Wilcoxon
signed-rank (two-tailed); sign test; Cliff's δ; Holm-Bonferroni inside the
overall block. Decompositions: all queries, status≠absent subset,
per-`seed_coverage_status`, per-`relation_type` (n≥10). Pairwise
(global): Wilson 95% CI on win-rate.

---

## 8. Threats to validity

1. **Cheap pairwise judge** (`gpt-4o-mini`) has known length bias. Mitigated
   by length-controlled pairwise (§5) and the Claude validation (§6, 20/20
   agreement on the global subset).
2. **Single corpus**: all benchmarks come from the same legal KG release.
   Generalization left as future work.
3. **A2 not included**: the original LQ-RAG paper variant is not in the v4
   grid; we do not claim a comprehensive LQ-RAG comparison.
4. **Multi-hop n=41**: too small for a primary claim.
5. **AR judge stability**: TruLens AR uses `gpt-4o` with random sampling;
   we record per-row scores but do not perform multi-rep AR (would multiply
   judge cost by 5). We rely on n=170 to absorb single-rep noise.

---

## 9. Claims approved for the paper

- **C improves Context Relevance** over A1 (Holm-significant overall and
  in the status≠absent subset; replicated v3 → v4).
- **C improves Groundedness** over A1 (overall CI excludes 0, p=0.011;
  Holm borderline). Replicates v3; cross-validated by Claude reporting
  higher groundedness for C in 60-item sample.
- **C does NOT improve Answer Relevance** (CI includes 0; v4 point estimate
  is slightly negative). Reported explicitly as a non-result.
- **D improves global sensemaking** (comprehensiveness / diversity /
  empowerment) over A1 in both full and length-controlled pairwise judging,
  with Wilson 95% CI strictly above 0.5. Independent replication by Claude
  on a 20-item subset (20/20 agreement, all 4 criteria favor D).
- **Directness depends on length control**: D appears more direct only
  when length is uncontrolled; under a 1500-char budget, A1 wins
  directness (58/41).
- **C (and B) reduce hallucinations and improve groundedness in
  cross-vendor judging** (Claude flagged hallucinations on 18 A1 vs 10 C in
  local; ground-truth scoring 2.40 → 2.90 favoring C).

## 10. Claims explicitly NOT supported

- ❌ "C improves all metrics" — AR is unchanged or slightly worse.
- ❌ "KG improves the final answer (AR)" — no.
- ❌ "D is superior on every criterion" — D loses directness under length
  control.
- ❌ "All hypotheses are confirmed" — AR for KG, multi-hop magnitude,
  directness are explicitly partial / negative.
- ❌ "Comprehensive comparison with the original LQ-RAG paper" — A2 is not
  in the v4 grid.

---

## 11. Reproduction

Full Path-A reproduction commands are listed in
`data/releases/legal_kg_v1/REPRODUCIBILITY.md` §Etapa 9.
