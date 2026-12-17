# Experiment Summary v2 — Methodologically-Cleaned Results

Build: 2026-04-28 onwards (in progress).

This document supersedes `archive_v1_dirty/experiment_summary_test.md`. The v1
results contained methodological issues (prompt leakage, no statistical tests,
fixed pairwise order, length bias) documented in
`archive_v1_dirty/METHODOLOGY_AUDIT.md`. v2 corrects each:

| Issue v1 | Mitigation v2 |
|---|---|
| 30-42% of local responses had prompt leakage (`Question:`, `<|end_of_text|>`, `Context:`) | Post-processing via `src/rag/response_cleaner.py` (11 unit tests pass); applied before judge |
| No formal statistical tests (only mean differences) | Wilcoxon signed-rank, paired bootstrap (95% CI), sign test, Cliff's delta, Holm-Bonferroni correction (`scripts/exp_etapa8_statistical_analysis.py`) |
| Pairwise judge always presented A1 as "Answer 1" — order bias | `--randomize-order` flag in pairwise script; per-query random swap; winner mapped back to original label |
| No length-controlled global comparison | `--length-control-chars` flag truncates both answers to min(len_a, len_b, threshold) before judge |
| `dataset_card.md` listed Layers 2-5 as "*coming*" while present | Updated to reflect actual content; release modes clarified |
| Author/citation TBD placeholders | Filled in (`george.queiroz@ufrpe.br`, BibTeX skeleton) |
| No `REPRODUCIBILITY.md` | Created (see sibling document in `data/releases/legal_kg_v1/`) |

## Scope of v2

- **Done**: cleaner + tests + dataset_card + reproducibility doc + statistical analysis script + pairwise randomization scaffolding.
- **Running**: re-running local dev (n=30) with cleaner.
- **To run**: local test (n=170), multi-hop test (n=41), pairwise test with randomization (n=100, 5 reps).
- **Deferred (v3)**: A2 baseline (LQ-RAG with feedback loop), human validation of community reports, additional ablations (BM25-only, vector-only, KG facts without reranker).

## Hypotheses (revised, scientifically calibrated)

We **avoid** language like "esmagadora", "virada de chave", or "confirmada"
without statistical support. Each hypothesis is decomposed into a measurable
claim with explicit threshold and decision rule.

### H1 — KG retrieval channel improves context relevance

| Sub-claim | Metric | Decision rule |
|---|---|---|
| H1a — KG channel improves top-k chunk recall | gold_chunk in top-3 (HR@3) | B/C HR@3 > A1 HR@3, Wilcoxon p < 0.05 |
| H1b — KG channel improves CR (judge) | mean CR | paired diff CI95 excludes 0 |
| H1c — KG channel improves AR | mean AR | paired diff CI95 excludes 0 |

### H2 — Prose facts (Layer 3 descriptions) eliminate the v0 Groundedness drop

| Sub-claim | Metric | Decision rule |
|---|---|---|
| H2 — C ΔG vs A1 is non-negative | mean G | paired diff CI95 lower bound ≥ −0.02 |

(v0 had ΔG ≈ −0.063 with synthetic facts.)

### H3 — Community summaries improve global sensemaking

| Sub-claim | Metric | Decision rule |
|---|---|---|
| H3a — D wins majority on comprehensiveness | pairwise win-rate | binomial 95% CI lower bound > 50% |
| H3b — D wins majority on diversity | pairwise win-rate | idem |
| H3c — D wins majority on empowerment | pairwise win-rate | idem |
| H3-control — Directness behavior | pairwise win-rate | report without strong claim |
| H3-robustness — Result holds with order randomization | pairwise win-rate | difference between fixed and randomized order < 10pp |
| H3-length-controlled — Result holds when answer length is truncated to A1's length | pairwise win-rate | optional ablation |

### H4 — Router for hybrid local/global dispatch

H4 not central. Reported descriptively (calibration accuracy on dev/test
splits) without strong claims about end-to-end E performance.

### H5 — Cost is bounded

Reported descriptively (total OpenAI cost in USD, runtime, per-query cost).

## Reporting Conventions

- All paired comparisons report: n, mean_a, mean_b, paired Δ + CI95 (bootstrap),
  Wilcoxon p (two-tailed, with Holm correction), sign test p, Cliff's δ.
- Pairwise win-rates report: wins_a, wins_b, ties, win-rate + Wilson 95% CI.
- "Significant" reserved for p < 0.05 after Holm-Bonferroni.
- "Substantively different" reserved for |Cliff's δ| ≥ 0.147 (small effect threshold).
- "Numerically different" used when CI95 excludes 0 but effect is small.
- We avoid "outperforms" without statistical support.

## Status (live)

This document will be filled in as v2 experiments complete. Current state:

- ✅ Cleaner integrated, 11/11 unit tests pass
- ✅ Statistical analysis script ready
- ✅ Pairwise judge with `--randomize-order` + `--length-control-chars`
- ✅ Dataset card + REPRODUCIBILITY.md updated
- ⏳ Local dev v2 running
- ⏸ Local test v2 pending
- ⏸ Multi-hop test v2 pending
- ⏸ Global pairwise v2 pending (with order randomization)
- ⏸ Statistical analysis pending (will run on v2 data)
- ⏸ Final figures regenerated from v2

## Threats to Validity (v2)

After v2 corrections, remaining threats to validity:

1. **Single-judge bias**: AR/CR/G + pairwise still use `gpt-4o-mini`. We have
   not yet run a stronger judge (GPT-4) on a calibration sample. **Mitigation**:
   v3 should validate with at least 30 queries judged by GPT-4 + 2 human annotators.

2. **A2 baseline missing**: comparison with full LQ-RAG (with feedback loop)
   not implemented. Our A1 ≡ "RAG + FTM" of paper, not "LQ-RAG full". **Position**:
   we report this honestly; A1 is a single-shot RAG baseline; A2 is future work.

3. **Multi-hop n=41**: small sample for per-pattern decomposition. Aggregate
   results are reported; per-pattern analysis only descriptive.

4. **PDF license audit**: not completed; affects `chunks.jsonl` distribution
   only. KG and benchmarks are not affected.

5. **No human validation in published v2**: framework provided in
   `layer5_benchmarks/human_validation/` but annotations not collected.

These are documented honestly rather than masked.
