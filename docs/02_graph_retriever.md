# Graph Retriever simbólico (Fase 1)

> Documenta o retriever baseado em expansão simbólica do knowledge graph
> construído na Fase 1 de extração (ver [01_extraction_pipeline.md](01_extraction_pipeline.md)).
> Este é o **terceiro canal** do pipeline híbrido — a contribuição principal
> do KG-LQ-GNN sobre o baseline LQ-RAG.
>
> **Período**: abril 2026
> **Versão**: v1.0

---

## 1. Motivação

O LQ-RAG baseline usa dois canais de recuperação:
```
BM25 (lexical) + Vector/FAISS (semântico) → Reranker → LLM
```

Ambos operam sobre chunks isolados — não exploram relações estruturais
entre conceitos legais. Duas situações concretas onde isso limita o
retrieval:

1. **Chunks doutrinariamente conectados mas textualmente distantes.**
   Um chunk que define `strict scrutiny` e outro que aplica a doutrina em
   *Grutter v. Bollinger* (sem repetir o termo verbatim) ficam longe no
   espaço vetorial mas próximos no grafo via `ESTABLISHED_BY`, `APPLIED_IN`.

2. **Raciocínio multi-hop.** Perguntas tipo *"qual case decidido pela ECJ
   aplica o princípio de subsidiariedade?"* exigem composição de duas
   restrições estruturais. Retrieval vetorial retorna chunks que *mencionam*
   os termos; retrieval simbólico retorna chunks cujos cases **satisfazem
   ambas as condições**.

A Fase 1 implementa um retriever simbólico em memória que adiciona este
terceiro canal sem tocar nos outros componentes do LQ-RAG.

## 2. Arquitetura

```
┌─────────────────────────────────────────────────────────────────┐
│ GraphStore (in-memory)                                          │
│   chunks.jsonl  ──┐                                             │
│   triples.jsonl ──┴─→ Índices:                                  │
│                         entity_to_chunks    chunk_to_entities   │
│                         entity_outgoing     entity_incoming     │
│                         name_to_keys        sorted_names        │
└───────────────────────────────┬─────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│ GraphRetriever                                                  │
│                                                                 │
│  Query                                                          │
│    ↓                                                            │
│  [1] Seed detection (longest-match lexical)                     │
│    ↓                                                            │
│  [2] Graph expansion (BFS até max_hops=2)                       │
│    ↓                                                            │
│  [3] Scoring (path × distance × relation × cooccurrence)        │
│    ↓                                                            │
│  [4] Per-seed cap (evita hubs dominarem)                        │
│    ↓                                                            │
│  [5] Fact extraction (top-20 triples de alto valor)             │
│                                                                 │
│  GraphRetrievalResult(chunks, facts, seeds)                     │
└─────────────────────────────────────────────────────────────────┘
```

### 2.1 Decisão: in-memory vs Neo4j

Escolhemos **in-memory com JSONL** pela Fase 1. Motivos:

| Aspecto | In-memory | Neo4j |
|---|---|---|
| Setup operacional | Zero (lê arquivo) | Servidor + Cypher |
| Latência por query | ~500ms | ~100-300ms + overhead de conexão |
| Memória | ~100MB pra 17k triples | Baixa (fora do processo) |
| Exploração analítica | Python direto | Cypher/APOC |
| Deployment | Trivial | Infra dedicada |
| Escalabilidade | até ~100k triples | milhões |

Pra 17.166 triples, in-memory é dominante em TCO. Migração pra Neo4j fica
pra escalabilidade futura, não afeta a interface.

## 3. Implementação

### 3.1 GraphStore

[`src/rag/graph_store.py`](../src/rag/graph_store.py)

Carrega dois arquivos JSONL e constrói 5 índices em memória:

| Índice | Tipo | Uso |
|---|---|---|
| `entity_to_chunks` | `{entity_key: set[chunk_id]}` | chunks que mencionam entidade (seed → chunks primários) |
| `chunk_to_entities` | `{chunk_id: set[entity_key]}` | entidades dentro de um chunk |
| `entity_outgoing` | `{entity_key: list[triple]}` | triples onde entidade é subject (forward neighbors) |
| `entity_incoming` | `{entity_key: list[triple]}` | triples onde entidade é object (backward neighbors) |
| `name_to_keys` | `{name_norm: list[entity_key]}` | lookup lexical pra seed detection |

`entity_key = f"{type}:{name}"` canoniza chaves (mesmo nome em tipos
diferentes = entidades distintas).

### 3.2 Filtro de entidades ambíguas

30+ nomes que viraram entidades por erros do LLM ou são estruturalmente
ambíguos são **excluídos do lookup lexical** (permanecem no grafo mas
não aparecem como seed):

- Instituições EU sem defendant próprio: `commission`, `council`, `parliament`
- Pronomes/artigos extraídos por engano: `the`, `it`, `this`, `that`
- Conceitos vagos isolados: `law`, `case`, `rule`, `principle`, `right`

Impacto observado: 244 menções filtradas sobre o dataset.

### 3.3 GraphRetriever

[`src/rag/graph_retriever.py`](../src/rag/graph_retriever.py)

#### Seed detection (passo 1)

Match lexical com **longest-match first** usando regex com word boundaries:

```python
pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
```

Os nomes de entidades são pré-ordenados por comprimento decrescente e
iterados em ordem. Spans ocupados impedem overlap (*"strict scrutiny"*
tem prioridade sobre *"scrutiny"* sozinho).

Cap: `max_seeds=8`.

#### Graph expansion (passo 2)

BFS a partir de cada seed, respeitando `max_hops=2`:

- **distance=0**: chunks que mencionam diretamente o seed
- **distance=1**: chunks que mencionam vizinhos 1-hop (via qualquer triple)
- **distance=2**: chunks via 2-hop

Cada `(chunk_id, path)` é armazenado pra scoring posterior — múltiplos
paths pro mesmo chunk indicam múltiplos caminhos de evidência.

#### Scoring (passo 3)

```
score(chunk) = min(1.0,
    best_path_score                            # melhor caminho no grafo
  + 0.15 × (seeds_matched / total_seeds)       # co-occurrence bonus
  + 0.10 × min(n_paths / 5, 1)                 # múltiplos caminhos de suporte
  + 0.05 × min(n_entities_in_chunk / 10, 1)    # densidade de entidades
)

best_path_score = max_relation_weight × distance_weight
```

**Pesos por relação** (20 tipos, ponderados pela densidade semântica):

```
DEFINES               1.00   ← mais informativo estruturalmente
HAS_ELEMENT           0.95
APPLIES_WHEN          0.90
TRIGGERS_STANDARD     0.90
INTERPRETS            0.90
ESTABLISHED_BY        0.85
ESTABLISHES_STANDARD  0.85
APPLIED_IN            0.80
REFERENCES_STATUTE    0.75
IS_TYPE_OF            0.70
CITES                 0.70
HAS_EXCEPTION         0.65
DECIDED_BY            0.60
MODIFIED_BY           0.60
CONTRASTS_WITH        0.55
CONFLICTS_WITH        0.50
OVERRULED_BY          0.50
DISTINGUISHED_FROM    0.50
ABROGATED_BY          0.50
```

**Pesos por distância**: `{0: 1.0, 1: 0.7, 2: 0.4}`.

#### Per-seed cap (passo 4)

Pra evitar hubs (ex: *Court of Justice of the European Union* com 458
menções) inundarem o resultado: `max_chunks_per_seed=8`. Ordem: primeiro
por score, aplicando cap pelo seed primário (maior hit) do chunk.

Cap global: `max_chunks=30`.

#### Fact extraction (passo 5)

Pra cada seed, coleta triples outgoing e incoming onde a relação tem
peso ≥ 0.7 (alto valor estrutural). Filtra por chunks retidos no top-K
(apenas facts cujo `source_chunk_id` está em `retrieved`). Prioriza:

1. Facts onde ambos endpoints são seeds (conectam conceitos centrais)
2. Facts com maior peso de relação

Cap: 20 facts (evita inundar contexto do LLM downstream).

## 4. Performance

Sobre dataset completo (11.501 chunks, 17.166 triples, 14.267 entidades):

| Operação | Latência |
|---|---|
| GraphStore load + index | 0.3s (one-time) |
| `retrieve(query)` médio | ~500ms |
| Loop de 50 queries no teste | ~0.04s/query (cache quente) |

Memória: ~100MB residente.

## 5. Validação qualitativa

Duas queries de teste sobre o dataset real:

### 5.1 Query constitucional

*"How does strict scrutiny apply to equal protection cases involving race?"*

**Seeds** (5): strict scrutiny, equal protection (×3 tipos), race

**Facts extraídos (8 top)** — todos juridicamente corretos:
```
race            → TRIGGERS_STANDARD → strict scrutiny
strict scrutiny → HAS_ELEMENT       → compelling interest
strict scrutiny → HAS_ELEMENT       → narrowly tailored
fourteenth amendment → DEFINES      → equal protection
equal protection → ESTABLISHED_BY   → fourteenth amendment
sex → TRIGGERS_STANDARD             → equal protection  (bonus: relação análoga)
```

**Top chunks**: 12 retornados de 1.080 candidatos (cap por seed funcionou).
Todos score 1.0 (saturado por co-occurrence 4-de-5 seeds).

### 5.2 Query doutrinária

*"What are the exceptions to the exclusionary rule under the Fourth Amendment?"*

**Seeds** (6): exclusionary rule, fourth amendment (×5 tipos)

**Fact central**: `exclusionary rule → INTERPRETS → fourth amendment` ✓

**Top chunks**: de constitutional_01.pdf, menções diretas ao exclusionary
rule e Fourth Amendment (ex: passagem sobre Weeks v. United States).

Ruídos filtrados: `the` e `exceptions` (filtrados como ambíguos).

## 6. Issues identificadas

### 6.1 Entidade com mesmo nome em múltiplos tipos

*"Fourth Amendment"* aparece como 5 entidades distintas (Statute,
LegalDoctrine, LegalRight, LegalConcept, LegalPrinciple) — reflexo de
classificação inconsistente do LLM durante extração. Impacto:

- Geração de seeds "duplicadas" pra mesmo termo
- Co-occurrence bonus artificialmente inflado

**Mitigação proposta (Fase 2)**: dedup por nome ao contar seeds únicos
no cálculo de co-occurrence. Não muda resultado downstream (chunks), só
normaliza o score.

### 6.2 Scores saturando em 1.0

Queries com muitos seeds fazem top-K chunks atingirem score máximo. Torna
a ordenação insensível a distinções finas nos top resultados.

**Mitigação proposta**: aumentar granularidade do score (ex: somar `0.03`
em vez de `0.15` pra cooc, tornando 1.0 improvável). Ou permitir score
> 1.0 (remover clamp) — pipeline downstream normaliza via RRF.

### 6.3 Chunks órfãos não alcançáveis

6.650 chunks sem triples não são retornáveis pelo graph retriever. Isso
é **esperado e correto**: o graph complementa BM25/vector, não substitui.

## 7. Arquivos da Fase 1

```
src/rag/
├── graph_store.py              GraphStore + indexação
└── graph_retriever.py          Seed detection + expansion + scoring

scripts/
└── demo_graph_retrieval.py     CLI interativa + query única

tests/
└── test_graph_retrieval.py     16 testes (store + retriever + casos-limite)
```

## 8. Uso

### Demo CLI

```bash
# Query única com top-5 e evidências dos facts
python scripts/demo_graph_retrieval.py \
    --query "How does strict scrutiny apply?" \
    --top 5 --verbose

# Modo interativo
python scripts/demo_graph_retrieval.py --interactive

# Tuning de limites
python scripts/demo_graph_retrieval.py \
    --query "..." \
    --max-seeds 6 --max-hops 2 --max-chunks 15
```

### Uso programático

```python
from pathlib import Path
from src.rag.graph_store import GraphStore
from src.rag.graph_retriever import GraphRetriever
import config

store = GraphStore(
    config.TRIPLES_DIR / "chunks.jsonl",
    config.TRIPLES_DIR / "triples.jsonl",
)
retriever = GraphRetriever(store)

result = retriever.retrieve("How does strict scrutiny apply?")
for chunk in result.chunks:
    print(f"{chunk.score:.2f}  {chunk.doc_name}  seeds={chunk.seed_hits}")
for fact in result.facts:
    print(fact.to_text())
```

## 9. Próximos passos (Fase 2)

1. **Gold standard pra eval quantitativo** (HR@k, MRR)
   - Geração de 100-200 queries sintéticas ancoradas em triples
   - Ground-truth = `source_chunk_id` do triple que originou a query
2. **Wrapper LlamaIndex** — retornar `NodeWithScore` compatível com o
   `HybridRetriever` do LQ-RAG
3. **GraphAugmentedRetriever** — fusão RRF de BM25 + Vector + Graph
4. **Ablação A/B/C** via TruLens

---

## Referências

- Hamilton et al., *"Inductive Representation Learning on Large Graphs"*, NeurIPS 2017
- Cormack et al., *"Reciprocal Rank Fusion"*, SIGIR 2009 (para Fase 2)
- Wahidur et al., *"Legal Query RAG"*, IEEE Access 2025 (baseline)
