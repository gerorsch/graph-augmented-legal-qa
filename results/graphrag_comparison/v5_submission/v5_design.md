# V5 Design & Pre-Registration

**Status**: pre-registered before any v5 test-split runs are executed.
**Date**: 2026-04-30.
**Author**: George Queiroz (george.queiroz@ufrpe.br).

This document specifies, prior to data collection, the architectural change,
the hypotheses to be tested, the falsification criteria, and the analysis
plan. It exists so that v4 → v5 results are not subject to "moving the
goalposts" after the fact.

---

## 1. Motivation

The v4 results showed C (B + standalone prose-fact pseudo-node) improving
**Context Relevance (CR)** and **Groundedness (G)** over A1, but failing to
improve **Answer Relevance (AR)** — and in the `seed_coverage_status =
absent` subset, C *actively hurt* AR by Δ=−0.178 (CI [−0.319, −0.044],
p=0.021). Cross-vendor validation (Claude Sonnet 4.6) showed mixed local
preference (A1=11, C=12, Tie=7), failing to confirm the cheap-judge CR/G
edge in absolute preference terms.

The hypothesis advanced by the author is that **the v4 C variant injects
prose facts as a candidate that competes with primary chunks for top-3
slots after reranking**. When the pseudo-node is selected, a documentary
chunk needed for AR is displaced.

V5 redesigns the prose-fact integration to **enrich, not replace**, primary
chunks: each retrieved chunk receives a short rationale (1-2 KG facts)
appended only when at least one fact's `source_chunks` list cites that
chunk. Prose facts never appear as standalone candidates.

---

## 2. Architecture

System V5 (`V5_chunk_enriched_prose_facts`) is `B (BM25 + vector + KG
channel + RRF + reranker top-3)` followed by
`ProseFactEnrichedChunkRetriever`, which:

1. Calls the base retriever to get the candidate chunks (after RRF and
   before reranking, top_n=20).
2. Detects KG seed entities in the query via `EntitySeedResolver`.
3. Builds prose facts via `ProseFactContext.build(seeds, max_facts=8)`.
4. **Per-chunk attachment (R2)**: for each fact, looks up its
   `source_chunks` list and routes the fact to the bucket of every chunk
   in that list. Caps at `max_facts_per_chunk=2`.
5. **Missing-source-chunk injection (R2-extended)**: if a fact's
   `source_chunks` cites a chunk_id that is NOT in the candidate set,
   adds that chunk to the candidate set with `source="kg_evidence_chunk"`
   and seed score 0.82, capped at 8 added chunks. The reranker then
   decides whether the added chunks survive into top-3.
6. Enriches each surviving candidate by appending:
   `\n\nGraph rationale:\n- {source} --{relation}--> {target} ({edge_id}).
   {fact_text}`
7. Never emits a standalone prose-fact pseudo-node (R1).

V5_lite is the same architecture with `add_missing_source_chunks=False`.
This isolates the contribution of attachment (steps 4 + 6) from KG-based
evidence retrieval (step 5).

---

## 3. Configurations to evaluate

| Config | Description | Fixed in v4? |
|---|---|:---:|
| A1_bm25_vector | BM25 + vector retrieval, no KG. | ✓ |
| B_plus_kg_v1 | A1 + KG entity-to-chunks channel. | ✓ |
| C_plus_kg_prose_facts_v1 | B + standalone prose-fact pseudo-node. | ✓ |
| **V5_lite_chunk_enriched** | B + chunk attachment only (R1+R2+R3). | NEW |
| **V5_chunk_enriched_prose_facts** | V5_lite + missing-source-chunk injection. | NEW |

Splits: dev (n=30 local / n=9 multihop) for sanity, test (n=170 local /
n=41 multihop) for primary results. Global is unchanged from v4 (V5
operates on local retrieval; D global is independent).

---

## 4. Pre-registered hypotheses

All tests are paired (within-query) and use Wilcoxon signed-rank with
percentile bootstrap 95% CI on the paired mean difference. α = 0.05 with
Holm-Bonferroni applied within the v5 hypothesis family (4 primary
hypotheses, plus 4 secondary diagnostic hypotheses).

### Primary

- **H1 (recover AR)**: V5_AR > C_AR.
  Falsification: paired CI95 of (V5 − C) lies entirely below 0, *or*
  Wilcoxon p > 0.10 with point estimate < 0. If H1 fails, the
  displacement hypothesis is wrong, and the v4 AR drop has another cause.

- **H2 (no AR regression vs A1)**: V5_AR ≥ A1_AR − 0.02.
  Equivalence-style: the lower bound of the CI95 of (V5 − A1) must be
  greater than −0.02. Falsification: lower bound below −0.02. If H2 fails,
  V5 still trades AR for CR/G — the redesign did not solve the problem.

- **H3 (preserve CR gain)**: V5_CR ≥ C_CR − 0.02.
  Equivalence: lower bound of CI95 of (V5 − C) must exceed −0.02 on CR.
  Falsification: V5_CR clearly below C_CR.

- **H4 (preserve G gain)**: V5_G ≥ C_G − 0.02.
  Equivalence: lower bound of CI95 of (V5 − C) must exceed −0.02 on G.
  Falsification: V5_G clearly below C_G.

### Secondary (diagnostic, not corrected for FWER)

- **H5 (absent-subset rescue)**: V5_AR_absent ≥ A1_AR_absent − 0.05.
  v4 showed C_AR_absent − A1_AR_absent = −0.178. V5 should at least
  approach parity (Δ ≥ −0.05).

- **H6 (V5 ≥ V5_lite)**: confirms that the missing-source-chunk injection
  helps. If V5 ≈ V5_lite, the simpler V5_lite is preferred for the paper
  (Occam).

- **H7 (cross-vendor preservation)**: Claude Sonnet 4.6 preference among
  V5 vs A1 is at least as favorable to V5 as it was to C in v4
  (preference_C ≈ 12/30 in v4; preference_V5 should be ≥ 12/30).

- **H8 (effect-size practical floor)**: any V5-CR or V5-G gain over A1
  with Cliff's δ < 0.147 (negligible per the paper's own scale) is
  reported as "small but reproducible", not as the headline result.

---

## 5. Acceptance / paper-claim decision rule

After all tests are run, the headline-claim decision tree is:

| H1 | H2 | H3 | H4 | Paper claim |
|:---:|:---:|:---:|:---:|---|
| ✓ | ✓ | ✓ | ✓ | **Strong**: V5 fixes AR regression while preserving CR/G gains. KG metadata as explanation overlay > KG metadata as candidate. |
| ✗ | ✓ | ✓ | ✓ | **Moderate**: V5 reaches A1 parity on AR; preserves CR/G. Frame as "no-trade-off KG augmentation". |
| ✓ | ✗ | ✓ | ✓ | **Mixed**: V5 better than C on AR but still below A1. KG hurts AR even with attachment design. Negative finding for the architectural choice. |
| any | any | ✗ | ✗ | **Negative result**: V5 loses CR/G with no AR gain. Abandon claim "KG helps local RAG". Paper becomes a methodological caveat about pseudo-node displacement. |

Outcomes 3 and 4 are **legitimate negative results** and will be reported
honestly. The pre-registration commits the author to those interpretations.

---

## 6. Analysis plan

### 6.1 Gated execution to control budget

V5_lite (R1+R2+R3 without missing-source-chunk injection) is an ablation
of V5_full. To control compute and API budget, we adopt a **gated
execution rule**:

1. Always: run **V5_full** on local dev (n=30), local test (n=170), and
   multi-hop test (n=41).
2. **Conditional gate**: V5_lite is run only if V5_full passes H1
   (`V5_AR > C_AR` with Wilcoxon p < 0.10 and point estimate > 0). The
   rationale is that if V5_full does not recover AR over C, V5_lite (a
   strictly weaker variant) is overwhelmingly likely to do worse, and the
   ablation provides no additional information for the paper.
3. If the gate is **not** crossed, we report the negative result without
   V5_lite. This is documented as a budget-saving decision, not a
   post-hoc choice — the gating rule is committed here, before any v5
   data is collected.
4. If V5_lite is run, both V5_full and V5_lite are reported in full, with
   H6 (`V5_full ≥ V5_lite`) tested.

### 6.2 Steps (V5_full)

1. Re-run local dev (n=30) for sanity (smoke test, not for stats).
2. Re-run local test (n=170) for primary stats.
3. Re-run multi-hop test (n=41) for secondary results (multi-hop is
   reported as exploratory in the paper, n=41 is acknowledged as small).
4. Run the same `exp_etapa8_statistical_analysis.py` pipeline as v4.
5. Run a fresh strong-judge validation (Claude Sonnet 4.6) on a stratified
   60-item sample — same composition as v4 (30 local + 10 multihop + 20
   global; global responses are inherited from v4 since V5 only changes
   local).
6. Re-run pairwise globally **only if** V5_global is also created (not
   currently planned). For the paper, the global headline is taken from
   v4 unchanged.

### 6.3 Steps (V5_lite, if gate crossed)

1. Re-run local dev + test, multi-hop dev + test with the same
   `--judge-model gpt-4o`, but with `add_missing_source_chunks=False`.
2. Re-run statistical analysis including V5_lite.
3. Skip a second Claude validation (use the V5_full sample as the strong
   judge; V5_lite is reported as an ablation, not a separately validated
   variant, given budget).

### 6.4 Telemetry

Per-row telemetry (`n_chunks_enriched`, `n_kg_added_chunks`,
`graph_enriched`, `graph_fact_edge_ids`, `graph_fact_relations`) is
logged so post-hoc analysis can isolate, for each query, whether
enrichment was active. In particular, `score` per chunk allows comparing
post-rerank scores of enriched vs non-enriched chunks (failure-mode
diagnostic for "reranker degrades enriched chunks", §7).

---

## 7. Failure modes and what to do

| Failure mode | Diagnosis signal | Action |
|---|---|---|
| Reranker degrades enriched chunks | mean post-rerank score of V5 chunks < B chunks | log score deltas; if confirmed, ablate the reranker — try moving rationale to metadata only. |
| Rationale text contains hallucinated relations | manual review of n_chunks_enriched > 0 sample | tighten `prose_fact_context` to only emit facts with `evidence_ids` non-empty. |
| Token budget overflow | `n_chars_cleaned` near LLM context limit | reduce max_facts_per_chunk to 1 or trim fact_text to 200 chars. |
| `add_missing_source_chunks` injects irrelevant chunks | `n_kg_added_chunks > 0` correlates with low CR | reduce `max_added_source_chunks` from 8 to 3, or set `added_chunk_score=0.5`. |

---

## 8. Cost & timeline

Engineering done: ~1 day (`ProseFactEnrichedChunkRetriever` + tests +
script wiring).

Compute:
- Local dev V5_lite + V5: ~30 min × 2 = 1h, ~$2.
- Local test V5_lite + V5: ~2h × 2 = 4h, ~$10.
- Multi-hop dev + test V5_lite + V5: ~1.5h × 2 = 3h, ~$1.50.
- Strong-judge validation V5: ~5min, ~$1.50.
- Stats + figures + summary: 0 marginal cost.

**Total: ~9h compute + ~$15 API.**

---

## 8a. Addendum (2026-05-01) — V5_lite executed despite gate failure

After V5_full results were collected and §5 of this document mapped them
to "Negative result" (H1✗, H2✗, H3✗, H4✗), the author elected to run
V5_lite anyway, breaking the gate rule defined in §6.1.

This is documented honestly here. Implications:

- **The V5_lite analysis is post-hoc, not pre-registered.** Hypothesis
  H6 (V5_full ≥ V5_lite) still applies but was generated BEFORE the
  V5_lite data was collected, so H6 itself remains valid as a
  pre-registered comparison. What is post-hoc is the *decision to run
  V5_lite at all*, given V5_full's negative outcome.
- **Statistical interpretation**: V5_lite results should be reported
  honestly with the post-hoc flag. Any "rescue" claim from V5_lite (e.g.,
  "V5_lite preserves CR/G better than V5_full") is exploratory and
  requires independent replication before headline use.
- **Why run V5_lite anyway**: even with a failed gate, V5_lite isolates
  the contribution of R2-extended (missing-source-chunk injection).
  Knowing whether the AR recovery in V5_full came from chunk attachment
  alone or from KG-injected chunks is informative for future work, even
  if it doesn't rescue the headline of V5_full.

The author commits to reporting V5_lite results in
`experiment_summary_v5_pre_reg_outcomes.md` with this post-hoc context
made explicit, not as a pre-registered finding.

---

## 9. Sign-off

By executing the v5 runs, the author commits to:

1. Reporting *every* hypothesis outcome (H1-H8), including failures.
2. Not adding new hypotheses post-hoc to rescue a failed v5.
3. If H1 and H3/H4 disagree, choosing the interpretation in §5 that
   matches the actual data, not the most favorable one.
4. Including this `v5_design.md` (with git diff showing it was committed
   before the v5 runs) as supplementary material.
