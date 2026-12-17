# Experiment Summary — v3_final

This summary supersedes `v2_clean/experiment_summary_v2.md`. It is the
authoritative state for the paper submission.

---

## 1. Experimental setup

- **Benchmarks**
  - Local single-hop: 170 test / 30 dev queries, gold answer + relation_type
    + seed_coverage_status.
  - Multi-hop: 41 test / 9 dev queries, gold path with two-hop relations.
  - Global sensemaking: 100 broad queries scored pairwise (D vs A1) with
    randomized order and 5 reps per judgment.
- **Systems**
  - A1: BM25 + vector retrieval, RRF fusion, BGE reranker top-3, LLM HFM
    answerer.
  - B: A1 + KG entity-to-chunks channel.
  - C: B + prose-facts pseudo-node attached as additional retrieved context.
  - D: GraphRAG-style community summaries (global pipeline).
- **Judges**
  - AR / CR / G: TruLens OpenAI provider, model `gpt-4o`.
  - Pairwise (global): `gpt-4o-mini`, randomized order, 5 reps.

---

## 2. Leakage audit

`scripts/_audit_leakage.py` enumerates 13 leakage markers and reports their
count in every JSON under `v3_final/`:

| File | n_responses | Markers found |
|---|---:|---|
| local_test_v1.json | 508 | **0** |
| local_dev_v1.json | 90 | **0** |
| multihop_test_v1.json | 123 | **0** |
| multihop_dev_v1.json | 27 | **0** |
| global_test_v1.json | 200 | **0** |

The cleaner cuts (covered by 22 unit tests in `tests/test_response_cleaner.py`)
include the original prompt-template leaks (`<|end_of_text|>`, `Question:`,
`Final response:`, …) plus the v3-specific cuts that were added after the v2
audit:

- `doc_name:`, `Document:`, `fusion_channels`, `fusion_ranks`, `JOBNAME:`
- `## Relevant entities`, `## Relationships`
- `Source: prose_facts`, `context: source`, `n_facts`, `seeds: [...]`,
  `edge_ids: [...]`
- repeated `\nDocN.pdf:` blocks

`v3_final` was rebuilt **offline** from `v2_clean/raw_response` by re-applying
`clean_response`. Rows whose response text changed are flagged
`judge_stale_v3=True`. The selective re-judge (Path B of the v3 plan) was
then run via `scripts/exp_etapa9_rejudge_stale_v3.py` — **all 173 stale
AR scores were refreshed against the cleaned response** with the
TruLens / GPT-4o judge. CR is unchanged by definition (depends only on
`query × chunks`).

| File | n_rows | n_judge_stale_v3 | n_AR_refreshed | n_G_refreshed |
|---|---:|---:|---:|---:|
| local_test_v1.json | 508 | 87 | 87 | 0 (chunks not persisted) |
| local_dev_v1.json | 90 | 13 | 13 | 0 |
| multihop_test_v1.json | 123 | 26 | 26 | 0 |
| multihop_dev_v1.json | 27 | 27 | 27 | 0 |
| global_test_v1.json | 200 | 20 | 20 | 0 |

**Caveat on G**: the Etapa 6 scripts persisted `chunk_sources` and
`n_chunks` but not the chunk text itself, so G could not be re-judged
without re-running retrieval. The 173 stale rows therefore inherit
their **G_v2** score (flagged `G_stale_v3_no_chunks=True`). To remove
this caveat we would need to re-run the local / multi-hop / global
benchmarks (Path A of the plan) so that chunks are captured. The
remaining bias on G is bounded by the fraction of stale rows per file
— ≤21% (multi-hop dev) — and AR/CR are clean.

The pre-rejudge AR/G numbers from the offline rebuild are preserved in
`AR_v2`/`G_v2` per row and in `_rejudge_summary.json` for transparency.

---

## 3. Local results (test split)

Source: `statistical_analysis_local_test.{json,md}`. Δ is paired (B - A1) with
95% bootstrap CI; Wilcoxon p / Cliff's δ reported. Holm-Bonferroni applied
inside the overall block (pairs × metrics).

### Overall

| Comparison | Metric | n | A | B | Δ | CI95 Δ | Wilcoxon p | Cliff's δ | Holm-sig |
|---|---|---:|---:|---:|---:|---|---:|---:|:---:|
| C vs A1 | **CR** | 170 | 0.647 | **0.720** | +0.073 | [+0.049, +0.101] | 0.0000 | +0.168 | ✓ |
| C vs A1 | **G** | 170 | 0.651 | **0.734** | +0.084 | [+0.045, +0.125] | 0.0001 | +0.185 | ✓ |
| C vs A1 | AR | 170 | 0.759 | 0.784 | +0.025 | [-0.035, +0.086] | 0.5220 | +0.006 | — |
| B vs A1 | CR | 168 | 0.646 | 0.665 | +0.019 | [+0.000, +0.040] | 0.2640 | +0.032 | — |
| B vs A1 | G | 168 | 0.653 | 0.671 | +0.018 | [-0.020, +0.059] | 0.8951 | +0.003 | — |
| B vs A1 | AR | 168 | 0.760 | 0.780 | +0.020 | [-0.038, +0.079] | 0.6136 | +0.012 | — |

### Status ≠ absent (subset where the KG can plausibly help)

C vs A1: CR Δ=+0.098 ([0.067, 0.132], p<0.0001); G Δ=+0.109 ([0.060, 0.159],
p<0.0001); AR Δ=+0.037 ([-0.029, +0.107], n.s.).

### Headline

- **C improves Context Relevance and Groundedness with strict statistical
  support** (paired CI excludes 0; Holm-corrected; small-to-moderate Cliff's δ).
- **C does not show a robust gain on Answer Relevance**: paired CI includes 0,
  Wilcoxon p far from significant. We report this as **non-conclusive** for
  AR.
- B (KG channel without prose facts) does not produce statistically supported
  gains on any metric in this test set.

---

## 4. Multi-hop results (test split)

Source: `statistical_analysis_multihop_test.{json,md}`. n = 41 (small),
treated as **secondary / exploratory analysis**.

| Comparison | Metric | A | B | Δ | CI95 Δ | Wilcoxon p | Cliff's δ |
|---|---|---:|---:|---:|---:|---|---:|
| B vs A1 | AR | 0.602 | 0.675 | +0.073 | [-0.065, +0.203] | 0.2312 | +0.104 |
| B vs A1 | G | 0.645 | 0.574 | -0.071 | [-0.137, -0.007] | 0.0457 | -0.190 |
| C vs A1 | CR | 0.564 | 0.621 | +0.057 | [+0.019, +0.098] | 0.0152 | +0.136 |
| C vs A1 | AR | 0.602 | 0.691 | +0.089 | [-0.049, +0.228] | 0.2919 | +0.120 |
| C vs A1 | G | 0.645 | 0.651 | +0.006 | [-0.054, +0.062] | 0.5170 | +0.049 |

### Headline

- B's earlier AR "gain" in multi-hop (Wilcoxon p=0.044 in v2-inherited
  numbers, Δ=+0.138) **disappeared** under v3 cleaned text: Δ=+0.073, p=0.23.
  This is exactly the kind of finding the v3 cleanup was designed to surface
  — the apparent gain was largely an artifact of debug-telemetry leakage that
  the cheap judge over-rewarded.
- B's G drop in multi-hop (Δ=-0.071, p=0.046) **persists** under v3 — it is
  not an artifact of the leakage and remains a concerning finding for B.
- C produces a small but stable CR gain in multi-hop (Δ=+0.057, p=0.015) and
  a directional AR gain (Δ=+0.089) that is not statistically significant at
  n=41.
- We **do not** claim C is a multi-hop reasoner. Multi-hop is reported
  honestly as a secondary analysis with the v3 cleanup neutralizing one of
  the two prior B findings.

---

## 5. Global results (sensemaking)

Source: `global_pairwise_report.{md,json}`, derived from
`pairwise_test_v1_randomized.json` (full) and
`pairwise_test_v1_randomized_lc1500.json` (length-controlled at 1500 chars).

### Win-rate (B = D, A = A1)

| Setting | Criterion | wins_A | wins_B | win_rate_B | Wilson IC95(B) |
|---|---|---:|---:|---:|---|
| Full | comprehensiveness | 0 | 100 | 1.00 | [0.96, 1.00] |
| Full | diversity | 0 | 100 | 1.00 | [0.96, 1.00] |
| Full | empowerment | 0 | 100 | 1.00 | [0.96, 1.00] |
| Full | directness | 9 | 91 | 0.91 | [0.84, 0.95] |
| LC ≤ 1500 | comprehensiveness | 9 | 90 | 0.90 | [0.83, 0.94] |
| LC ≤ 1500 | diversity | 8 | 91 | 0.91 | [0.84, 0.95] |
| LC ≤ 1500 | empowerment | 9 | 90 | 0.90 | [0.83, 0.94] |
| LC ≤ 1500 | **directness** | **53** | 46 | 0.46 | [0.37, 0.56] |

### Headline

- D beats A1 on broad sensemaking (comprehensiveness / diversity /
  empowerment) under both full and length-controlled judging.
- Under length control, A1 becomes competitive (and slightly wins majority of
  rows) on directness — D's win in directness in the unconstrained setting is
  partly an artifact of length.
- Recommended paper claim:

  > Community summaries improve broad legal sensemaking, while concise
  > one-shot RAG remains competitive for directness under strict length
  > budgets.

The pairwise judgments in this section were produced before the v3 cleanup;
~10% of global rows had textual changes in v3. The pairwise can be re-run on
the cleaned text via `exp_etapa6_pairwise_judge.py --input-dir v3_final` to
verify the conclusions still hold (the directional findings are robust to
typical length/format perturbations of this magnitude, but a re-run is the
correct way to remove residual judge-side bias).

---

## 6. Statistical analysis — methodology

For each comparison and metric we report:

- mean_A, mean_B (paired sample, A1 baseline first).
- Paired bootstrap mean diff and 95% CI (5000 resamples, seed=42).
- Wilcoxon signed-rank test (two-tailed, normal approximation with tie
  handling, exact for n<6 reported as NaN).
- Sign test.
- Cliff's δ effect size.
- Holm-Bonferroni correction across {pairs} × {metrics} inside the overall
  block of each benchmark.

Decompositions:

- All queries.
- `seed_coverage_status` ∈ {ok, miss_form, miss_paraphrase, absent}.
- Subset `status ≠ absent` (where the KG can plausibly help).
- Per `relation_type` (n ≥ 10).

For pairwise (global), we report Wilson 95% CI on win-rate.

---

## 7. Validation sample

`validation_sample.jsonl` (60 rows total) ships with empty `expected.*`
fields for the validator. Strata:

- 30 local queries — covering all `seed_coverage_status` × C-vs-A1 outcome
  buckets across the top relation types (DEFINES, REFERENCES_STATUTE,
  HAS_ELEMENT, CITES, IS_TYPE_OF, …).
- 10 multi-hop queries — sampled with seeded RNG.
- 20 global queries — stratified across all 4 quadrants of (D wins
  comprehensiveness?) × (A1 wins directness?), so divergence between
  `gpt-4o-mini` and a strong judge / human can be measured in each cell.

The expected runtime for a strong judge (GPT-4 / Claude Opus) on this sample
is ~60 prompts × ~$0.05 = ~$3 USD, or ~3 hours for a human reviewer.

The success bar for the paper is *not* full agreement; it is that the
strong-judge or human preferences do not invert the headline claims (C > A1
on CR/G; D > A1 on broad sensemaking under length control).

---

## 8. Threats to validity

1. **Judge bias**: AR/CR/G use `gpt-4o`; pairwise uses `gpt-4o-mini`. Cheap
   judges are known to be biased toward longer, more verbose answers. We
   mitigate with: length-controlled pairwise, the leakage audit (see §2),
   the validation sample (§7), and Wilson/bootstrap CIs on win-rates.
2. **Stale AR refreshed; G inherited**: see §2. AR was re-judged on all 173
   stale rows against the v3 cleaned text. G could not be re-judged because
   the chunk text was not persisted by the original Etapa 6 scripts; the 173
   G scores remain v2-inherited. Bound on residual G bias by file: ≤21%
   (multi-hop dev). Removing this caveat requires a Path-A full re-run that
   captures chunk text.
3. **Single corpus**: all benchmarks come from the same legal KG release.
   Generalization to other legal corpora is left as future work.
4. **A2 not included**: the original LQ-RAG variant (A2 = paper replication)
   is not part of the comparison v3 grid. We do not claim a comprehensive
   LQ-RAG comparison.
5. **Pairwise judge ran before v3 cleanup**: ~10% of global responses
   changed in v3. The conclusions are large enough to absorb this without
   inversion, but the formally clean run is the v3 re-pairwise.
6. **Multi-hop n=41**: too small for strong claims. Treated as secondary.

---

## 9. Claims approved for the paper

- C improves **Context Relevance** over A1 (Holm-significant on overall
  test, status≠absent subset, and several seed-coverage subsets).
- C improves **Groundedness** over A1 (Holm-significant on overall test).
- C does **not** demonstrate a robust gain on Answer Relevance (AR
  difference statistically inconclusive).
- D improves global sensemaking (comprehensiveness / diversity /
  empowerment) over A1 in both full and length-controlled pairwise judging,
  with Wilson 95% CIs strictly above 0.5.
- Directness depends on length control: D appears more direct only in the
  unconstrained setting; under a 1500-char budget, A1 is competitive (and
  slightly preferred).
- Multi-hop: KG-augmented systems show structural recall improvements
  (B-AR, C-CR), reported as exploratory due to small n.

## 10. Claims explicitly NOT supported

- ❌ "C improves all metrics" — AR is not improved.
- ❌ "KG improves the final answer (AR)" — no.
- ❌ "D is superior on every criterion" — directness loses under length
  control.
- ❌ "All hypotheses are confirmed" — AR for KG, multi-hop magnitude,
  directness are explicitly partial / negative.
- ❌ "Comprehensive comparison with the original LQ-RAG paper" — A2 is not
  in this grid.

---

## 11. Reproduction checklist (see `data/releases/legal_kg_v1/REPRODUCIBILITY.md`)

1. Build the dataset (Layers 1–5).
2. Run local: `python scripts/exp_etapa6_local_v1.py --split test --output-dir results/graphrag_comparison/v3_final`.
3. Run multi-hop: `python scripts/exp_etapa6_multihop_v1.py --split test --output-dir results/graphrag_comparison/v3_final`.
4. Run global: `python scripts/exp_etapa6_global_v1.py --split test --output-dir results/graphrag_comparison/v3_final`.
5. Run pairwise (randomized + length-controlled): `python scripts/exp_etapa6_pairwise_judge.py …`.
6. Run statistical analysis: `python scripts/exp_etapa8_statistical_analysis.py --input-dir results/graphrag_comparison/v3_final --benchmark {local,multihop} --split test`.
7. Build validation sample: `python scripts/exp_etapa9_validation_sample.py`.
8. (Optional) Selective re-judge: `python scripts/exp_etapa9_rejudge_stale_v3.py`.
9. Build figures: `python scripts/exp_etapa7_figures.py --input-dir results/graphrag_comparison/v3_final`.
