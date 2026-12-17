# Etapas 1-5 Summary — Pipeline pronto para experimentos

Build: 2026-04-27

## Status das etapas

| Etapa | Status | Outputs |
|---|---|---|
| 1 | ✅ Done | A1 baseline subset (dev=30 / test=170); A2=out-of-scope |
| 2 | ✅ Done | `src/dataset/legal_kg_loader.py` (9/9 tests) |
| 3a | ✅ Done | `src/rag/entity_seed_resolver.py` — **+20 queries recovered** (status `ok`: 74 → 93) |
| 3b | ✅ Done | `src/rag/prose_fact_context.py` (6/6 tests) |
| 4 | ✅ Done | `src/graphrag/global_engine.py` — smoke OK ($0.003/query) |
| 5 | ✅ Done | `src/rag/query_router.py` — local 96-100%, global 56-61%, multi_hop 0-7% (limitação reconhecida) |
| 6 | ⏸ **Pausado** | Aguardando decisão sobre custo (~$50-65 OpenAI) |
| 7 | Pending | Análise + tabelas + figuras |

## Etapa 1 — A1 Baseline

```
Test split (n=170): AR=0.696  CR=0.616  G=0.740
Dev split (n=30):   AR=0.589  CR=0.630  G=0.740
```

Decomposição por seed_coverage_status (test):

| Status | n | AR | Insight |
|---|---:|---:|---|
| `ok` | 63 | 0.735 | A1 já alta — KG channel pode não ajudar muito |
| `miss_form` | 28 | 0.774 | Surpresa: A1 alta mesmo aqui (BM25/Vector compensa) |
| `absent` | 45 | 0.711 | Floor para B/C (KG não pode responder) |
| `miss_paraphrase` | 34 | **0.539** | **Maior oportunidade pra B/C com seeder novo** |

## Etapa 3a — Seeder Diagnóstico

| Status | v0 | new (Layer 2 aliases + statute norm) | Δ |
|---|---:|---:|---:|
| `ok` | 74 | **93** | **+19** |
| `miss_form` | 31 | 23 | -8 |
| `miss_paraphrase` | 41 | 29 | -12 |
| `absent` | 54 | 55 | +1 (edge case) |

20 queries movidas para `ok` — **upper bound do ganho B/C** antes de rodar matriz.

## Etapa 5 — Router Calibração

| Split | Macro Acc | Local | Multi-hop | Global |
|---|---:|---:|---:|---:|
| Dev (n=64) | 0.688 | **100%** | 0% | 56% |
| Test (n=311) | 0.730 | **96%** | 7% | 61% |

Multi-hop tem accuracy baixa porque queries usam "How does X influence Y" (parece local na superfície). Para v1, multi_hop é tratado como local — aceitável já que B/C cobrem multi-hop.

## Etapa 6 — Custo do Experimento Completo

| Sub-experimento | Custo OpenAI |
|---|---:|
| B local (170 test queries × LLM gen + judge) | ~$5 |
| C local (170 test queries × LLM gen + judge) | ~$5 |
| D global (100 test queries × map-reduce + judge) | ~$15-20 |
| E hybrid (mistura local + global) | ~$5-10 |
| Multi-hop B/C/E (41 test × 3 × judge) | ~$3 |
| Pairwise judge global (3 pares × ~6000 julgamentos) | ~$15-20 |
| Claim extraction + clustering | ~$3 |
| **Total** | **~$50-65** |

Tempo estimado: 6-8h de execução (LLM 8B fine-tuned em RTX 2060).

## Decisões pendentes

1. **Rodar matriz completa A-E?** Custo ~$50-65, tempo ~6-8h.
2. **Subset menor para validar primeiro?** Ex: dev splits (30+9+25 = 64 queries) custaria ~$10-15 e ~1h.
3. **Pular para análise?** Já temos A1 completo + diagnósticos do seeder e router. Pode-se documentar resultados v0 + os melhoramentos esperados.

Recomendação operacional: **opção 2** (rodar dev splits primeiro pra validar, depois decidir test).

## Pendências relacionadas

- **Quota OpenAI**: precisa estar disponível no momento do run (~$60 + buffer).
- **Smoke test do KG retriever** (já feito): produz chunks sensatos para "Article 6 EU", "strict scrutiny", "Brown v. Board".
- **Limitation conhecida**: longest-match prefere `LegalDoctrine:eu legislation` sobre `Statute:art 6 eu` em queries com ambos termos. Documentar como gap em Discussion.
