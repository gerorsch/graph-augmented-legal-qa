# Threats to Validity — v5_submission

This document consolidates limitations, design choices, and known caveats
that could affect the interpretation of v5 results. It exists so reviewers
can verify which issues were anticipated, which were fixed in code, and
which remain open and disclosed.

Items are tagged: ✅ fixed in code | 📝 documented limitation | ⚠️ open
risk that affects claims.

---

## 1. LLM determinism (✅ B1 fix)

The original `LQRAGConfig` used `temperature=0.7, do_sample=True`,
inheriting from the LQ-RAG paper's `app.py`. Under that setting the same
input could produce different outputs, which (a) made paired comparisons
across configs noisy and (b) coupled observed Δ AR/CR/G with within-config
sampling variance.

**Fix**: `LQRAGConfig.llm_do_sample = False` (greedy decoding). Validated
by running the same query twice and checking response hash identity.

**Implication for v3/v4 results**: prior runs were under stochastic
decoding. The v5 re-runs (after B1) are byte-deterministic, so observed
Δ between configs reflects retrieval / postprocessor differences, not
sampling noise.

## 2. Multi-hop double inference (✅ B2 fix)

`evaluate_multi_hop` previously called `qe.query()` twice per query — once
inside `run_query_with_judge` (for AR/CR/G) and once for
`compute_recall_metrics`. Combined with B1's stochastic decoding, the two
calls produced different responses and arguably different chunks (under
sampling); even after B1, it doubled compute cost.

**Fix**: `compute_recall_metrics_from_chunks` accepts the chunks already
captured by `run_query_with_judge`. Recall metrics are computed on
exactly the chunks the judge saw.

## 3. Backbone confound A1_global vs D_global (✅ B3 fix RUN AND COMPLETED)

A1_global ran Llama-3-8B-FT (4-bit) in v4. D_global used gpt-4o-mini for
map-reduce. Pairwise wins for D mixed architecture and backbone effects.

**Fix**: `--llm-model gpt-4o-mini` flag added to
`exp_etapa6_global_v1.py`. When set, A1_global is built with the same
backbone as D, removing the confound.

**Status**: ✅ **EXECUTED**. The backbone-controlled pairwise was run on
2026-05-01 as the `v5_b3_control` experiment, with both A1_global and
D_global using gpt-4o-mini as the answerer LLM and gpt-4o-mini as the
pairwise judge. Results in
`results/graphrag_comparison/v5_b3_control/pairwise_test_v1_randomized*.json`,
copied into `v5_deterministic_rerun/` for self-contained figures.

**Findings**: under backbone control, D's full-answer dominance survives
(100/0 on comprehensiveness/diversity/empowerment, 86/14 directness).
Under length control + same backbone the gap shrinks substantially:
comprehensiveness 63%, diversity 65%, empowerment ≈ tied (51%),
directness flips to 89% A1. The v4 LC1500 numbers (where A1 used Llama)
overstated D's advantage by roughly 30 percentage points; that
overstatement is removed in v5_deterministic_rerun's reporting.

## 4. Holm correction scope (✅ B4 fix)

Original code applied Holm-Bonferroni across all (config × metric)
overall pairs — over-corrects relative to the pre-registered family in
`v5_design.md` (3 metrics × 3 specific configs vs A1).

**Fix**: results now carry two flags:

- `holm_bonferroni_sig_005` — exploratory all-pairs Holm (over-corrects)
- `holm_pre_registered_sig_005` — Holm restricted to the pre-registered
  v5 hypothesis family (C, V5_full, V5_lite vs A1 on AR/CR/G).

Both columns appear in the markdown stats output so reviewers see
explicitly which family was tested under which correction.

## 5. Dead `extract_seed_status` parameter (✅ B5 fix)

Removed from `evaluate_config` signature.

## 6. Sign test docstring vs return values (✅ S3 fix)

Docstring claimed return `(wins, ties_excluded_n, p)` while code returned
`(n_pos, n_neg, p)`. Cleaned up — returns `(n_pos, n_neg, p)` per the
docstring, with explicit "ties are excluded" note.

## 7. V5 telemetry overcounting (✅ S5/M7 fix)

`graph_enriched` was set by the retriever for every chunk whose
`source_chunks` intersected facts, but only chunk[0] ever carries the
rendered graph block (post-postprocessor). The row-level
`n_chunks_enriched` overcounted accordingly.

**Fix**:
- `graph_enriched` is now strict: True only when the rendered text on
  this chunk carries the graph block (i.e. only chunk[0]).
- `graph_facts_associated_at_retriever` is the audit-only flag preserving
  what the retriever knew before postprocessor consolidation.
- Row-level telemetry: `n_chunks_with_visible_graph` (strict) +
  `n_chunks_with_associated_facts` (audit), with `n_chunks_enriched`
  retained as legacy alias of the strict count.
- `v5_text_chunk_ids` is now populated on every V5 node (not only
  chunk[0]) so post-hoc analyses always know the full set of contributing
  chunks per query.

## 8. Multi-hop relation_recall textual proxy (✅ M2 fix)

Previously `r.lower().replace("_", " ") in chunk_text_combined` — fragile
to formatting and prone to false positives ("conflict" matches
"conflicts_with" in any prose).

**Fix**: tokenizes both the relation name and the chunk text, requires
ALL relation-name tokens to appear as separate words in the chunk.
`path_recall` (chunk-id-based, not textual) remains the canonical
ground-truth recall metric; `relation_recall` is reported as a proxy and
should be interpreted with that caveat.

---

## Open / disclosed limitations (cannot be fully fixed in code)

### S1 — Sample sizes

| Benchmark | n | Comment |
|---|---:|---|
| Local test | 170 | OK at the lower bound for paired Wilcoxon + Holm |
| Multi-hop test | 41 | **Insufficient** for primary claims; reported as exploratory |
| Global pairwise | 100 | OK for win-rate with Wilson CI |
| Strong-judge sample | 60 (30 + 10 + 20) | **Insufficient** for cross-vendor validation of subtle effects |

We disclose this in §8 of `experiment_summary_v5_pre_reg_outcomes.md` and
flag any claim where Cliff's δ is below the small-effect threshold of
0.147 as "small but reproducible" rather than headline.

### S2 — Cliff's δ effect sizes are negligible per the project's own scale

Even Holm-significant gains in v4 (C vs A1 — CR Δ=+0.062) had Cliff's
δ=+0.117, classified NEGLIGIBLE by the same script's documented scale
(|δ|<0.147). Statistical significance ≠ practical significance: paper
text must reflect this.

### S4 — A2 (LQ-RAG paper original) absent

We compare A1 (a simplified re-implementation) against B/C/V5/V5_lite,
but the original LQ-RAG paper configuration (A2) has not been
reimplemented or run. Claims of the form "KG-augmented retrieval > the
original LQ-RAG" are NOT supported. Limitation disclosed in summaries.

### S6 — Reranker non-determinism in CUDA fp16

`bge-reranker-large` runs in CUDA fp16. Matmul reductions in fp16 are
not bit-exact across hardware/driver versions. In practice, the top-3
selection rarely changes, but exact rerank scores can. Combined with B1
(now greedy LLM), the residual non-determinism is on the order of the
3rd–4th significant digit of `score`, not enough to flip a top-3 pick
on representative queries.

### S7 — Pre-extraction by gpt-4o-mini, judge by gpt-4o (same family)

Prose facts in C / V5 originate from gpt-4o-mini extraction (Layer 3).
The AR/CR/G judge is gpt-4o. There is potential same-family circularity
(gpt-4o may overweight content paraphrased from its own family's
extractions).

**Mitigation**: cross-vendor validation with Claude Sonnet 4.6 on a
60-item sample, and the pairwise judge on global is gpt-4o-mini (not
gpt-4o), making the global pipeline more independent of the judge model.
Listed as an explicit threat in the paper.

### M1 — Cheap pairwise judge with limited Claude validation

Pairwise (global) uses gpt-4o-mini, validated against Claude on 20
queries. n=20 cannot detect disagreement <40% per criterion — we
disclose this as a known limitation. To strengthen, run Claude on the
full 100 global queries (cost: ~$3, 30min).

### M3 — Prompt template "Limit your response to 3-4 sentences"

This restriction is inherited verbatim from LQ-RAG. It penalizes
comprehensiveness in A1/B/C/V5 vs D, since D's GraphRAG engine is not
constrained by this prompt. We disclose that the global pairwise is
length-controlled to mitigate (LC@1500), but the underlying prompt-level
asymmetry remains.

### M4 — Single-corpus benchmarks (n=200 local, 50 multi-hop)

All benchmarks come from the same legal KG release (12 unique PDFs,
constitutional + EU + contract law). Generalization to other corpora is
left as future work.

### M5 — Bootstrap seeded but LLM was not (now resolved by B1)

Pre-B1: bootstrap CIs were reproducible (`seed=42`) while AR/CR/G
individual scores were not (LLM sampling). Inconsistent reproducibility.
Post-B1: LLM is greedy → both layers reproducible.

### M6 — Cliff's δ uses cross-product, not paired

Standard definition of Cliff's δ is cross-product (independent samples).
For paired data with high within-pair correlation, paired effect size
estimates differ. We use the standard (cross-product) form and disclose
this.

### O1 — `seed_coverage_status="absent"` is 26% of local test (45/170)

By design these queries cannot benefit from KG-augmentation (no relevant
seed in the graph). They contribute baseline-favoring evidence to the
overall comparison. Stratified analysis on `status ≠ absent` is reported
in §2 of every `statistical_analysis_*.md` for transparency.

### O2 — Judge / extractor circularity (see S7).

### O3 — Layer 1 chunks not redistributable

Layer 1 contains source-document text. Public release excludes
`chunks.jsonl`; reproduction requires the original PDFs. Documented in
the dataset card.

### O4 — Metric nomenclature collision: "CR" means different things in different RAG eval traditions

Reviewers comparing this work against other RAG-evaluation papers must
not directly compare our **CR** numbers with theirs. The abbreviation
"CR" is overloaded across two evaluation traditions:

| Tradition | "CR" stands for | What it asks | Requires |
|---|---|---|---|
| **TruLens / LQ-RAG (used here)** | **Context Relevance** | "Is each retrieved chunk relevant to the query?" (per-chunk LLM judge, averaged) | nothing beyond `(query, chunk)` |
| **RAGAS / Document GraphRAG / many recent KG-RAG papers** | **Context Recall** | "Do the retrieved chunks cover everything the ground-truth answer needs?" (claim-level recall) | ground-truth answer |

The two metrics are **not interchangeable** and **not even monotonically
related** — Context Relevance is precision-oriented per chunk; Context
Recall is recall-oriented over the answer's required claims.

**Concrete example**: Document GraphRAG (Niimi et al., manufacturing
domain, 2025) reports both lexical Recall@k/MRR@k (gold-passage based)
AND RAGAS-style **Context Recall** (claim-level, no gold passages
needed). Our project reports TruLens **Context Relevance** as "CR" plus,
for the multi-hop benchmark only, a chunk-id-based `path_recall` that is
operationally analogous to RAGAS Context Recall.

**Mitigation in the paper**:

- Always disambiguate the metric in §Evaluation: write "Context
  Relevance (CR, TruLens)" on first introduction; refer to it as CR
  thereafter.
- When citing related work that uses "CR" in the RAGAS sense (e.g.
  Niimi et al. 2025), add a footnote making the distinction explicit.
- For multi-hop, our `path_recall` is the available analogue of
  RAGAS Context Recall and is reported separately, with an explicit
  note that it requires the gold-path annotation that the local
  benchmark does not have.

**Open follow-up (not run)**: a future v6 could add RAGAS-style
`Context Recall` and `Context Precision` to all three benchmarks for
direct comparability with the broader RAG literature. The required
inputs (ground-truth answers, claim decomposition) exist for local but
not yet for global; multi-hop already has the chunk-id ground truth.
