# V6 Design & Pre-Registration — Graph-Guided Orphan Expansion (KG2RAG-style)

**Status**: pre-registered before any V6 data is collected.
**Date**: 2026-05-02.
**Author**: George Queiroz (george.queiroz@ufrpe.br).
**Predecessor pre-reg**: `v5_design.md` (closes the V5 ablation outcome).

This document specifies, prior to data collection, the architectural
change for V6, the hypotheses to be tested, the falsification criteria,
and the analysis plan. Existence of this file in git BEFORE the V6 run
is committed is the audit trail.

---

## 1. Motivation

V5 demonstrated that prose-fact attachment (with chunk-attached rationale
and missing-source-chunk injection) produces a small CR/G gain over A1
in v5_deterministic_rerun, while keeping AR effectively tied. But V5
suffers two structural limitations:

1. **`add_missing_source_chunks` is gated by fact provenance**: V5 only
   rescues a chunk if it appears in some fact's `source_chunks` list.
   Facts whose extraction did not record source chunks (for whatever
   reason in Layer 3) cannot trigger expansion, even when they describe
   relations that would help the query.
2. **Cross-entity reach is zero**: V5 cannot rescue a chunk that
   *mentions a related entity* unless that chunk is already cited by a
   fact connecting the seed entity. Many "absent" subset queries
   (45/170 in local test) hit this — the seed entity itself isn't in
   the KG, but related entities one hop away might be.

V6 addresses both gaps with a **deterministic graph-guided expansion**
inspired by KG2RAG (Wu et al., NAACL 2025), adapted for our legal corpus
with hub-degree penalties.

V6 is intentionally **non-parametric**: it adds no learned component.
This makes it a strong baseline that any future GNN-based variant (V7?)
must beat to justify its complexity. The experimental narrative becomes:
"symbolic expansion is sufficient for X; learning improves Y on top".

---

## 2. Architecture

System V6 (`B_kg_expanded`) is a new retriever wrapper. It operates as
a layer between the base RRF fusion (BM25 + vector + KG channel) and
the bge-reranker-large reranker.

Pipeline:

```
query
  → base retrieval (RRF over BM25 + vector + KG channel)
  → top-k_seed = 10 chunks
  → for each seed chunk: extract entities (Layer 3 chunk_mentions)
  → filter hub entities (degree > P95 in the entity-to-chunks index)
  → for each non-hub entity: collect connected chunks (entity_to_chunks)
  → score candidates by (entity_overlap, hub_penalty)
  → cap at max_expanded = 10 added chunks
  → return seed_chunks + expanded_chunks (≤ 20 total)
  → reranker bge-large picks top-3
  → LLM
```

### Two expansion mechanisms

V6 combines **two complementary mechanisms** to cover both same-entity
co-occurrence and KG-graph proximity. Both contribute to the candidate
score; they are not exclusive.

**Form 1 — Entity overlap (same-entity co-occurrence)**

For a candidate chunk `c` with entity set `E_c` and seed-chunk entity
set `E_seeds`:

```
overlap(c) = | E_c ∩ E_seeds | / max(1, | E_seeds |)       # ∈ [0, 1]
```

This rescues chunks that share entities with the seed retrieval but
were missed by BM25/vector (e.g. they discuss the same entity from a
different angle).

**Form 2 — 1-hop relation neighbors (KG graph traversal)**

This is the multi-hop-aware mechanism. For each non-hub entity `e ∈
E_seeds`, look up its 1-hop neighbors in `loader.edges_enriched`:

```
neighbors(e) = {e' : (e --r--> e') ∈ edges_enriched
                  ∨ (e' --r--> e) ∈ edges_enriched,
                  filtered to non-hub e'}
E_extended = E_seeds ∪ ⋃_{e ∈ E_seeds, ¬hub(e)} neighbors(e)

overlap_extended(c) = | E_c ∩ E_extended | / max(1, | E_extended |)
```

This is the literal mechanism of multi-hop expansion: starting from an
entity that is in the query (and therefore in the seed retrieval),
walk one relation in the KG to reach related entities, and pull the
chunks that mention those entities.

**Combined score**

```
hub_count(c) = |{e ∈ E_c : degree(e) > P95}|
score(c) = α * overlap(c)
         + (1 - α) * overlap_extended(c)
         - β * hub_count(c)
```

Default `α = 0.5` (equal weight to overlap and extended overlap),
`β = 0.1`. Hub-percentile threshold `P95` is the same as in Form 1.

### Why both forms

For local single-hop queries, `overlap(c)` and `overlap_extended(c)`
mostly agree — the answer chunk usually shares entities directly with
the query and seed. Form 1 is sufficient.

For multi-hop queries, the gold chunk for hop 2 may not share entities
directly with the seed. The bridge is exactly the 1-hop neighbor
relation. Form 2 is the mechanism that rescues these cases.

Combining both lets V6 act as one config across both benchmarks, with
the right mechanism dominating where it should:

- Local benchmark: Form 1 ≈ Form 2 (entities are usually shared);
  combined score ≈ overlap.
- Multi-hop benchmark: Form 2 picks up the bridge chunks that Form 1
  misses; combined score weights both.

The hub penalty applies regardless of mechanism — high-degree entities
(`court`, `state`, `act`, `law`, `constitution`) are not used to seed
the 1-hop expansion AND penalize candidate chunks that contain too
many of them.

### Composition with V5 (NOT in this experiment)

V5 acts at the **postprocessor** level (decorates the chunks the LLM
sees). V6 acts at the **retriever** level (changes which chunks make it
to the reranker). They compose in principle:

| Pipeline | Retriever | Postprocessor |
|---|---|---|
| A1 | BM25+vector | none |
| B | A1 + KG channel | none |
| C | B | standalone prose-fact pseudo-node |
| V5 | B + missing-source-chunk injection | chunk-attached rationale |
| V5_lite | B (no injection) | chunk-attached rationale |
| **V6 (this experiment)** | **B + entity-overlap expansion** | **none** |
| (future V6+V5) | B + entity-overlap expansion | chunk-attached rationale |

The composition V6 + V5 is **NOT** part of this experiment. We commit to
running V6 isolated and reporting that single comparison. The
composition is left as future work and is acknowledged in the paper.

---

## 3. Configurations evaluated

The V6 run **adds** to the existing `v5_deterministic_rerun` results;
all other variants are inherited paired by `query_id`:

| Config (already done) | Source |
|---|---|
| A1_bm25_vector | v5_deterministic_rerun |
| B_plus_kg_v1 | v5_deterministic_rerun |
| C_plus_kg_prose_facts_v1 | v5_deterministic_rerun |
| V5_chunk_enriched_prose_facts | v5_deterministic_rerun |
| V5_lite_chunk_enriched | v5_deterministic_rerun |
| **B_kg_expanded** (V6) | **NEW — this experiment** |

Since the rest of the pipeline (greedy decoding, gpt-4o judge, reranker,
prompt) is unchanged, the comparison is paired and clean.

Splits: dev (n=30 local, n=9 multihop) for sanity, test (n=170 local,
n=41 multihop) for primary results.

---

## 4. Pre-registered hypotheses

All tests are paired (within-query) using Wilcoxon signed-rank with
percentile bootstrap 95% CI on the paired mean diff. α = 0.05.
Holm-Bonferroni applied within the V6 hypothesis family (4 primary
hypotheses) — this is **separate** from the all-pairs Holm reported in
the existing stats output.

### Primary

- **H_V6_1 (multi-hop path_recall)**: V6_path_recall > V5_path_recall,
  paired Wilcoxon p < 0.10 with point estimate > 0. This is the
  cleanest, most interpretable claim because `path_recall` is
  chunk-id-based ground truth, not judge-dependent.
  Falsification: paired CI of (V6 − V5) lies entirely below 0, or p > 0.10
  with point estimate ≤ 0.

  **Mechanism note**: H_V6_1 is the headline test for the Form 2
  (1-hop relation traversal) component of V6. If V6 were Form 1 only
  (entity overlap without graph traversal), this hypothesis would
  likely fail because gold hop-2 chunks often do NOT share direct
  entities with hop-1 seed chunks — the relationship is mediated by
  the KG edge. We expect H_V6_1 to pass *because of* the graph-walk
  contribution, not despite it.

- **H_V6_2 (absent-subset rescue, AR)**: V6_AR_absent ≥ A1_AR_absent − 0.02
  (equivalence-style; lower bound of CI95(V6 − A1) > −0.02). Goal: V6
  removes the absent-subset penalty that V5 partially failed to fix
  (v5_design H5 was right at the boundary at Δ = −0.052).
  Falsification: lower bound below −0.02.

- **H_V6_3 (no regression on `ok` subset)**: V6_AR_ok ≥ A1_AR_ok − 0.02.
  V6 should not hurt cases where the seed entity is exact-matched and
  no expansion is needed. Hub penalty + small max_expanded should
  prevent expansion noise from displacing good chunks.
  Falsification: V6 strictly underperforms A1 on `ok` subset.

- **H_V6_4 (CR preserves over V5)**: V6_CR ≥ V5_CR − 0.02 (overall test
  split). V6's expansion changes which chunks are present, but each
  chunk should still be relevant to the query (V5 had CR Δ=+0.038 over
  A1; V6 should not lose this).
  Falsification: V6 strictly degrades CR vs V5.

### Secondary (diagnostic, no FWER correction)

- **H_V6_5 (rescue mechanism actually fires)**: at least 25% of multi-hop
  queries (≥ 11/41) have an expanded chunk surviving into the LLM's
  top-3. If <10%, V6 is essentially a no-op and the comparison is not
  informative.

- **H_V6_6 (cross-vendor preservation)**: Claude Sonnet 4.6 preference
  on a 30-item V6-vs-A1 sample is at least balanced (no >60%
  preference for A1).

- **H_V6_7 (effect size sanity)**: report Cliff's δ. Required for
  paper-side honesty regardless of statistical significance.

- **H_V6_8 (Form 1 vs Form 2 contribution)**: log per query whether the
  rescued top-3 chunks were rescued by Form 1 (direct entity overlap) or
  Form 2 (1-hop neighbor) or both. If Form 2 contribution is < 5% of
  rescues, then the graph-walk is essentially redundant with overlap
  and we should report V6 as a "stronger entity-overlap baseline"
  rather than "graph-guided multi-hop expansion". This is a guardrail
  against accidentally re-discovering Form 1 and over-claiming.

### Diagnostic logging (always-on)

For every query in V6, log:

- `v6_n_seed_chunks`: chunks retrieved by base before expansion (≤ 10)
- `v6_n_seed_entities`: distinct entities extracted from seed chunks
- `v6_n_hub_entities_filtered`: entities removed by hub-percentile
- `v6_n_candidate_chunks`: total chunks reachable by entity overlap
- `v6_n_expanded_chunks`: chunks added to the candidate pool (≤ 10)
- `v6_orphans_in_top_3`: how many top-3 final chunks came ONLY from
  expansion (not in base retrieval) — this is the *rescue counter*
- `v6_orphan_chunk_ids`: which chunk_ids were the rescued ones (for
  qualitative analysis)

Without H_V6_5 firing, the entire V6 claim is meaningless. Telemetry is
non-negotiable.

---

## 5. Acceptance / paper-claim decision rule

| H_V6_1 (path_recall) | H_V6_2 (absent rescue) | H_V6_3 (no `ok` regression) | H_V6_4 (CR preserve) | H_V6_5 (mechanism fires) | Paper claim |
|:---:|:---:|:---:|:---:|:---:|---|
| ✓ | ✓ | ✓ | ✓ | ✓ | **Strong**: V6 graph-guided expansion improves multi-hop retrieval and rescues absent-subset queries without harming on-target queries; it preserves V5's CR gains. |
| ✓ | ✗ | ✓ | ✓ | ✓ | **Moderate**: V6 helps multi-hop but does not rescue absent queries; chunk-id improvements not enough to compensate seed-extraction failures. |
| ✗ | ✓ | ✓ | ✓ | ✓ | **Mixed**: V6 doesn't help multi-hop (path_recall) but does rescue absent queries — a different mechanism than expected. Discuss why. |
| any | any | ✗ | any | any | **Negative on `ok`**: V6 disturbs the on-target chunks. Hub penalty needs tighter tuning. |
| any | any | any | any | ✗ | **No-op**: expansion almost never reaches the top-3. V6 is essentially equivalent to B/V5; abandon the claim. |

The "✗ on H_V6_5" outcome is committed: if V6 doesn't actually fire, we
report the negative result and abandon the contribution. This protects
against false-positive publication driven by tuning.

---

## 6. Analysis plan

### 6.1 Steps (V6)

1. Implement `KG2RAGExpandedRetriever` in
   `src/rag/kg2rag_expanded_retriever.py` (~200 LOC).
2. Add unit tests for the expansion logic (hub filtering, scoring, cap)
   — at least 3 tests covering: no-overlap case, hub-saturation case,
   cap-at-max_expanded case.
3. Wire `B_kg_expanded` into `exp_etapa6_local_v1.py` and
   `exp_etapa6_multihop_v1.py` as a `--variants V6` choice.
4. Compute hub-degree threshold (P95) ONCE from the dataset's entity
   degree distribution; commit to that value before any test-split run.
   (Explicitly NOT tuned on dev split for primary hypotheses.)
5. Smoke test on local dev (n=30) with `--variants V6` to confirm the
   pipeline doesn't crash and that telemetry is populated.
6. Run V6 on local test (n=170) and multi-hop test (n=41) sequentially.
7. Re-run `exp_etapa8_statistical_analysis.py` over the merged JSON;
   the new V6 column appears alongside existing configs.
8. Run a 30-item Claude validation: 30 local queries, V6 vs A1 (no V5
   re-validation needed; uses the same sample stratification as
   `exp_etapa9_validation_sample.py`).

### 6.2 Hyperparameters committed BEFORE any test-split run

Empirical degree distribution of `entity_to_chunks` in `legal_kg_v1`:

```
n_entities = 9,381
P50 = 1   (median entity is mentioned in exactly one chunk)
P75 = 1
P90 = 3
P95 = 4
P99 = 11
max = 254 (Court:court of justice of the european union)
```

The distribution is severely heavy-tailed. A naive P95 threshold would
flag entities of degree 4 as "hubs", which is far too aggressive: most
useful legal entities (specific articles, doctrines, cases) sit at
degree 4-15. The actual hub entities (high-frequency legal terms that
add no specificity to expansion: "Court of Justice", "EC Treaty",
"First/Fourth/Fifth/Fourteenth Amendment", "Supreme Court", "fundamental
rights") have degree ≥ 25.

We therefore commit to:

```
hub_threshold = max(P99, 20)         # = 20 on this corpus
```

This yields ~40 hub entities (top ~0.4% of the entity vocabulary),
matching the qualitative observation that very-high-frequency legal
terms dominate the top of the distribution and become uninformative for
expansion.

Final hyperparameters:

- `max_seeds = 10`                       — base retrieval cap before expansion
- `max_entities_per_seed = 5`            — cap on entities extracted per seed chunk
- `max_neighbors_per_entity = 3`         — cap on 1-hop neighbors for Form 2
- `max_chunks_per_entity = 3`            — cap on chunks pulled per (seed or neighbor) entity
- `max_expanded_total = 10`              — global cap on chunks added by expansion
- `hub_threshold = max(P99, 20) = 20`    — degree threshold for hub classification
- `alpha = 0.5`                          — weight between Form 1 and Form 2 overlap
- `beta = 0.1`                           — hub-overlap penalty coefficient

The 1-hop neighbor traversal (Form 2) uses `loader.edges` (Layer 3
`edges_enriched`) directly. The neighbor lookup is cached (one-time
index built at loader instantiation, stored as
`entity_neighbors[entity_id]`).

These are NOT tuned on dev. They are conservative defaults motivated by
the corpus structure (heavy-tail entity degree, small KG). If they fail
H_V6_5 on dev, the protocol allows **one** retuning iteration with new
values committed BEFORE the test-split run.

---

## 7. Failure modes and what to do

| Failure mode | Diagnosis signal | Action |
|---|---|---|
| Expansion fires but never survives reranker | `v6_orphans_in_top_3` ≈ 0 across queries | report negative, abandon V6 claim |
| Expansion fires but recovers irrelevant chunks | CR drops on V6 vs V5 | hub penalty too weak; tighten with β=0.3 |
| Cap-at-max_expanded never reached | `v6_n_expanded_chunks` always < 5 | reach not the bottleneck; expansion may help marginally |
| Multi-hop path_recall improves but local AR drops | reranker is being confused by added chunks | reduce `max_expanded_total` to 5 |
| Multi-hop has very few queries with seed entities | `v6_n_seed_entities` near zero in multihop | seed extraction is the bottleneck, not expansion |

---

## 8. Cost & timeline

- Engineering: ~2 days (`KG2RAGExpandedRetriever` + tests + script
  wiring + hub-percentile precompute).
- Smoke test: ~$0.50, 30 min.
- Local test V6 (n=170): ~2h, ~$5 (gpt-4o judge).
- Multi-hop test V6 (n=41): ~50 min, ~$1.
- Stats refresh + figures: free (CPU).
- Claude validation V6 vs A1: ~$1, 5 min.

**Total: ~3-4h compute + ~$8 API + 2 days eng**.

This is well below the cost of running an additional 2-3 configs
(C+V5_lite+V6+V5+V6 grid = ~$50). V6 isolated is the experimentally
parsimonious next step.

---

## 9. Sign-off

By executing the V6 runs, the author commits to:

1. Reporting *every* hypothesis outcome (H_V6_1 to H_V6_7), including
   failures.
2. Not adding new hypotheses post-hoc.
3. Reporting the rescue-counter (`v6_orphans_in_top_3`) prominently in
   the paper as a sanity check that the mechanism actually fires.
4. Including this `v6_design.md` (with git diff showing it was
   committed before the V6 runs) as supplementary material.
5. Citing KG2RAG (Wu et al., NAACL 2025) as the inspiration source and
   explaining the legal-domain adaptations (hub penalty, conservative
   caps) in the paper's methods section.
