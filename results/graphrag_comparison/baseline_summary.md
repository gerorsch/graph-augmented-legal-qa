# A1 LQ-RAG Baseline — Etapa 1 Summary

Build: 2026-04-27T17:39:44.315959+00:00

Reproduction of LQ-RAG (Wahidur et al., 2025) on `legal_kg_v1` local benchmark splits.

## Pipeline

| Component | Value |
|---|---|
| Embedding | `wahid028/GIST-Law-Embed` (FT, 1024d) |
| LLM | `wahid028/llama-3-merged-linear` (HFM, 4-bit on RTX 2060 12GB) |
| Reranker | `BAAI/bge-reranker-large`, top-3 |
| Synthesizer | `compact` |
| Prompt | LQ-RAG `custom_prompt` |
| top_k per channel | 15 |
| Channels | BM25 + Vector (no graph) |
| Loop iterativo | **A1 = one-shot** (loop disabled) |
| Judge | TruLens `gpt-4o` (CoT) |

## Aggregate Results

| Split | n | AR | CR | G |
|---|---:|---:|---:|---:|
| **dev**  | 30  | 0.589  | 0.630  | 0.740  |
| **test** | 170 | 0.696 | 0.616 | 0.740 |

stdev:

| Split | σ(AR) | σ(CR) | σ(G) |
|---|---:|---:|---:|
| dev  | 0.417  | 0.366  | 0.274  |
| test | 0.395 | 0.291 | 0.268 |

## Per-Relation Breakdown (test split, n ≥ 5)

| Relation | n | AR | CR | G |
|---|---:|---:|---:|---:|
| `REFERENCES_STATUTE` | 45 | 0.630 | 0.430 | 0.639 |
| `DEFINES` | 40 | 0.683 | 0.683 | 0.798 |
| `CITES` | 40 | 0.733 | 0.697 | 0.712 |
| `HAS_ELEMENT` | 10 | 0.733 | 0.722 | 0.743 |
| `CONTRASTS_WITH` | 7 | 0.762 | 0.524 | 0.711 |
| `IS_TYPE_OF` | 6 | 0.667 | 0.667 | 0.878 |
| `INTERPRETS` | 5 | 0.933 | 0.467 | 0.895 |

## Decomposition by `seed_coverage_status` (test split)

| Status | n | AR | CR | G |
|---|---:|---:|---:|---:|
| `ok` | 63 | 0.735 | 0.637 | 0.760 |
| `absent` | 45 | 0.711 | 0.622 | 0.737 |
| `miss_paraphrase` | 34 | 0.539 | 0.549 | 0.676 |
| `miss_form` | 28 | 0.774 | 0.643 | 0.777 |

## Decisão A2

Análise complementar pela §Etapa 1 do plano. Opções:

- **(a) replicar com CrewAI**: fiel ao paper, exige instalar CrewAI, configurar agentes, +2-3 dias setup.
- **(b) loop manual simplificado**: LLM regen sem agente, condicionado por threshold AR/CR/G < 0.5; ~1 dia.
- **(c) declarar fora de escopo**: registrar como gap em Discussion da tese.

**Recomendação operacional**: opção (c) — A1 já é suficiente para isolar Δ retrieval entre A/B/C/D/E. A2 vira "trabalho futuro" pra comparação direta com paper LQ-RAG, evitando atrasar Etapa 2-7.

## Source

- Subset of `data/processed/trulens_abc_200.json` (200 queries originally evaluated, all OK).
- Splits from `data/releases/legal_kg_v1/layer5_benchmarks/splits/local/{dev,test}_queries.jsonl`.

## Next steps

- Etapa 2: build `src/dataset/legal_kg_loader.py` to consume `legal_kg_v1` read-only.
- Etapa 3: implement seed resolver + prose fact context.
- B and C eval: re-run with quota; resume support recommended.
