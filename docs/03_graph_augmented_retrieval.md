# Graph-Augmented Retrieval (Fase 2)

> Documenta a Fase 2 do projeto KG-LQ-GNN — a integração do retriever
> simbólico (Fase 1) como terceiro canal de um pipeline híbrido, em paralelo
> ao BM25 e Vector/FAISS do baseline LQ-RAG, via Reciprocal Rank Fusion (RRF).
>
> **Período**: abril 2026
> **Versão**: v1.0

---

## 1. Objetivo

Demonstrar quantitativamente que o canal graph **agrega valor** sobre o
baseline LQ-RAG (BM25 + Vector). Para isso:

1. Criar benchmark próprio (gold queries ancoradas em triples) — único
   dataset com ground-truth reprodutível pra HR@k e MRR sobre o corpus
   do LQ-RAG.
2. Adaptar o GraphRetriever (Fase 1) pra interface LlamaIndex
   (`BaseRetriever` → `List[NodeWithScore]`).
3. Implementar fusão RRF multi-canal.
4. Ablar 3 configurações (A/B/C) pra isolar a contribuição do grafo.

Protocolo científico conservador: mantemos BM25, embedding model, chunking,
reranker e LLM **idênticos** ao LQ-RAG. A única variável experimental é a
presença/ausência do canal graph.

---

## 2. Gold queries ancoradas em triples (Fase 2.1)

### 2.1 Motivação

HR@k e MRR exigem ground-truth: "pra esta query, qual chunk é o correto?".
O LQ-RAG original usa apenas 15 queries customizadas (Tabela 10), com alta
variância e sem pareamento com chunks específicos. Precisamos de algo mais
robusto.

### 2.2 Método

Pra cada triple `T = (subject, relation, object)` extraído do chunk `C`, o
LLM gera **uma pergunta natural** cuja resposta requer a informação
contida em `T`. **Gold chunk = C** — por construção, o chunk foi a fonte
textual do triple.

Exemplo:
```
Triple: (korematsu, ESTABLISHED_BY, strict scrutiny)
         from chunk_id: 4f82a...
Query:  "Which case established strict scrutiny?"
Gold:   chunk_id 4f82a...
Gold answer entity: korematsu (Case)
```

### 2.3 Implementação

- [`src/evaluation/gold_query_generator.py`](../src/evaluation/gold_query_generator.py)
- **Modelo**: gpt-4o-mini ($0.05 pra 200 queries)
- **Amostragem**: estratificada proporcional à frequência das relações
- **Resume automático**: mesmo padrão do triple_extractor
- **Output**: [`data/processed/gold_queries.jsonl`](../data/processed/gold_queries.jsonl)

### 2.4 Dataset final

200 gold queries distribuídas:

| Relação | N | Relação | N |
|---|---|---|---|
| REFERENCES_STATUTE | 52 | DECIDED_BY | 4 |
| DEFINES | 47 | APPLIES_WHEN | 4 |
| CITES | 47 | TRIGGERS_STANDARD | 2 |
| HAS_ELEMENT | 11 | ESTABLISHED_BY | 2 |
| CONTRASTS_WITH | 8 | HAS_EXCEPTION | 2 |
| IS_TYPE_OF | 7 | SATISFIES_STANDARD | 1 |
| INTERPRETS | 6 | 7 outras raras | 1 cada |

200 query_ids únicos, 198 gold chunks únicos (2 pares compartilham chunks).

### 2.5 Validação preliminar (graph retriever isolado)

Antes de fundir com outros canais, validamos a qualidade standalone sobre
as 200 gold queries ([`scripts/eval_graph_retriever.py`](../scripts/eval_graph_retriever.py)):

| Métrica | Valor |
|---|---|
| Coverage | 90.5% (181/200 retornaram ≥1 chunk) |
| HR@1 | 30.5% |
| HR@5 | **53.5%** |
| HR@10 | 56.5% |
| MRR (sobre queries com hit) | **0.698** |

Sem-surpresa: `REFERENCES_STATUTE` é o ponto fraco (HR@5=10%) — mesmo
statute aparece em dezenas de chunks, o retriever simbólico não discrimina.
É exatamente onde BM25/Vector agregam valor via match lexical/semântico
à especificidade da query.

---

## 3. Wrapper LlamaIndex (Fase 2.2)

### 3.1 Contrato

O `BaseRetriever` do LlamaIndex expõe `_retrieve(QueryBundle) → List[NodeWithScore]`.
O wrapper traduz a saída do GraphRetriever pra esse contrato.

### 3.2 Dois tipos de nó emitidos

**DocChunk nodes** — chunks reais do corpus (iguais aos que o FAISS retorna):
```python
TextNode(
    text=chunk.text,
    id_=chunk.chunk_id,
    metadata={
        "source": "graph",
        "doc_name": ...,
        "seed_hits": [...],     # seeds que geraram este chunk
        "path_distance": ...,   # 0, 1, ou 2 hops
    }
)
```

**Graph-facts pseudo-chunk** (Opção A do plano) — um nó sintético com os
facts da query formatados como texto:
```
Graph facts retrieved from the legal knowledge graph, structurally
related to the query:

  1. [Statute] fourteenth amendment --DEFINES--> [LegalPrinciple] equal protection
  2. [SuspectClassification] race --TRIGGERS_STANDARD--> [LegalRight] equal protection
  3. [StandardOfReview] strict scrutiny --HAS_ELEMENT--> [LegalElement] compelling interest
  ...

These facts represent verified legal relationships extracted from the
source textbooks and may help ground the answer.
```

### 3.3 Decisões de design

- **Score fixo do fact-node**: 0.85 (alto mas sub-1.0, evita dominar
  chunks de alta relevância sem ser descartado na fusão)
- **ID determinístico**: `graph_facts:{md5(query|facts)[:12]}` — permite
  cache/dedup em pipelines downstream
- **Cap de facts no nó**: 12 (evita inundar contexto do LLM)
- **`id_ == chunk_id`** pros DocChunk nodes — **fundamental** pra dedup
  via RRF e interoperabilidade com o FAISS do LQ-RAG

### 3.4 Arquivos

- [`src/rag/graph_llamaindex.py`](../src/rag/graph_llamaindex.py) — classe `GraphLlamaIndexRetriever`
- [`tests/test_graph_llamaindex.py`](../tests/test_graph_llamaindex.py) — **14 testes** (node type,
  metadata, IDs determinísticos, compat com LQ-RAG)

---

## 4. GraphAugmentedRetriever via RRF (Fase 2.3)

### 4.1 Reciprocal Rank Fusion

Cormack et al. (SIGIR 2009). Para um documento `d`:

```
rrf_score(d) = Σ_c  w_c / (k + rank_c(d))
```

Onde:
- `c`: canal (retriever)
- `rank_c(d)`: posição (1-indexed) de `d` no ranking do canal `c`
- `w_c`: peso opcional (default uniforme = 1.0)
- `k`: constante do método (default 60 — suaviza diferenças de rank)

### 4.2 Propriedades desejáveis

1. **Scale-invariant**: não precisa calibrar scores entre BM25 (TF-IDF),
   FAISS (cosine), Graph (score composto). Usa apenas ranks.
2. **Consensus boost**: documento presente em múltiplos canais recebe
   score proporcionalmente maior.
3. **Robust a outliers**: rank só vai até `top_k` de cada canal.
4. **Parametrização mínima**: `k=60` é consagrado; pesos opcionais.

### 4.3 Implementação

[`src/rag/graph_augmented_retriever.py`](../src/rag/graph_augmented_retriever.py):

```python
class GraphAugmentedRetriever(BaseRetriever):
    def __init__(
        self,
        retrievers: Dict[str, BaseRetriever],   # {nome: retriever}
        weights: Optional[Dict[str, float]] = None,
        k: int = 60,
        top_n: int = 20,
    ): ...
```

Graceful degradation: se um canal falhar (exceção), tratado como vazio e
logged — fusão continua com os demais.

Metadata enriquecida: cada nó final ganha `fusion_channels` e
`fusion_ranks` — útil pra análise pós-hoc (quais canais contribuíram).

### 4.4 Testes

[`tests/test_graph_augmented_retriever.py`](../tests/test_graph_augmented_retriever.py) — **15 testes**:

- Matemática do RRF correta
- Weights ajustam ranking como esperado
- Cap `top_n` funciona
- Canal vazio / exceção não quebra
- Metadata preservada

---

## 5. Ablação A/B/C (Fase 2.4)

### 5.1 Configurações

| Config | Canais | O que mede |
|---|---|---|
| **A** (baseline) | BM25 + Vector | LQ-RAG sem modificação |
| **B** | BM25 + Vector + Graph | Contribuição do retrieval estrutural |
| **C** | BM25 + Vector + Graph (+facts) | Contribuição dos facts como pseudo-chunk |

- **Chunks**: 11.503 (mesmos em todos os canais)
- **Embedding**: `all-MiniLM-L6-v2` (local — no LQ-RAG original é
  `GIST-Large-Embedding-v0`; mudar não afeta ablação do grafo)
- **Retriever top_k por canal**: 15
- **Fusion top_n**: 20
- **Gold**: 200 queries
- **Script**: [`scripts/ablation_abc.py`](../scripts/ablation_abc.py)

### 5.2 Resultados principais

**Fase 2 (legal_kg_v1, 200 gold queries — corpus pequeno ~11.5k chunks):**

```
Config                   HR@1    HR@5    HR@10   HR@20    MRR    graph%
A (bm25 + vector)        0.115   0.375   0.520   0.590   0.389    0.0%
B (+ graph)              0.285   0.525   0.615   0.695   0.571   88.5%
C (+ graph with facts)   0.285   0.525   0.615   0.695   0.571   88.5%

Δ sobre baseline A:
  B/C:                   +0.170  +0.150  +0.095  +0.105  +0.182  +88.5pp
```

**Replicação em `legal_kg_v3` (2026-06-13, 220 gold queries balanceadas
12/relação — corpus 53.175 chunks / ~60k triples, gpt-4o-mini batch):**

```
Config                   HR@1    HR@5    HR@10   HR@20    MRR    graph%
A (bm25 + vector)        0.205   0.477   0.618   0.736   0.444    0.0%
B (+ graph)              0.350   0.627   0.741   0.800   0.605   80.9%
C (+ graph with facts)   0.350   0.627   0.741   0.800   0.605   80.9%

Δ sobre baseline A:
  B/C:                   +0.145  +0.150  +0.123  +0.064  +0.160  +80.9pp
```

O ganho do canal grafo **se mantém no corpus maior e refinado**: HR@5 +0.150
(+31% relativo), MRR +0.160 (+36%), HR@1 +71% relativo. `C ≡ B` em retrieval
(ver §5.4). Script/saída: `scripts/ablation_abc.py` →
`data/processed/ablation_abc_v3.json`.

**Por relação (v3, Δ HR@5 de B sobre A):** o grafo ajuda MAIS nas relações
doutrinárias/argumentativas (CONTRASTS_WITH, APPLIED_IN, ABROGATED_BY,
MODIFIED_BY: +0.33; TRIGGERS_STANDARD, APPLIES_WHEN: +0.25) e quase nada nas
de citação (REFERENCES_STATUTE ≈ 0 em ambos). Ou seja: BM25/vetor já resolvem
lookup lexical de citações; o grafo agrega valor nas queries relacionais.

### 5.3 Análise

| Métrica | Δ relativo (B vs A) | Interpretação |
|---|---|---|
| HR@1 | +148% | Graph empurra gold pra posição 1 — hits estruturais "acertam" direto |
| HR@5 | +40% | Ganho substantivo no top-5 — relevante pro LLM (k_rerank=3-5) |
| HR@10 | +18% | Ganho menor em profundidade — baseline já cobre |
| MRR | +47% | Rank médio dos hits muito melhor com grafo |
| graph% | — | Graph contribuiu em **88.5%** das queries (177/200) |

**Achado científico principal:** o canal graph é **não-redundante** com
BM25+Vector. Em 177 de 200 queries, pelo menos um chunk do top-5 veio do
graph — retrieval estrutural acessa chunks que similaridade lexical/vetorial
pura não localiza.

### 5.4 C ≡ B em HR/MRR (esperado)

Métricas de retrieval (HR@k, MRR) não distinguem B de C: o pseudo-chunk de
facts é um nó separado no ranking, não desloca os chunks reais. **O
impacto de C é na resposta do LLM**, não no retrieval — medível via TruLens
(AR/CR/G) quando o pipeline generativo rodar.

Valor do fact-node: provê ao LLM a **estrutura relacional explícita** que o
texto corrido dos chunks não carrega. Hipótese: melhora Groundedness e
reduz hallucination em queries multi-hop.

**Confirmado em v3 (TruLens AR/CR/G, gerador local LQ-RAG + juiz GPT-4o, dev
split = 21 queries):**

```
Config                   AR      CR      G
A_bm25_vector          0.571   0.677   0.706
B_plus_graph           0.762   0.704   0.780
C_plus_graph_facts     0.730   0.688   0.790
```

B e C superam A em AR (+0.19 / +0.16) e G; **C tem a maior Groundedness (0.790)**
— o fact-node de fato diferencia C de B na qualidade da resposta (o que HR/MRR
não capturava), enquanto B lidera em AR. Confirma a hipótese §5.4. Dev split
(21q); run no conjunto completo pendente. Saída: `data/processed/trulens_v3_dev.json`.

### 5.5 Trade-offs

| Aspecto | A | B/C |
|---|---|---|
| Latência/query | 213ms | 718-730ms (+500ms graph) |
| RAM | ~1GB (vector+BM25) | +100MB (GraphStore) |
| Setup | 30s (index) | +1s (graph load) |

Latência adicional aceitável em contexto de research/TCC. Em produção,
paralelizar os 3 canais (I/O-bound) reduz pra max(A, graph) ≈ 500ms.

### 5.6 Limitação metodológica conhecida

As gold queries foram geradas pelo próprio gpt-4o-mini sobre os triples
extraídos. Isso cria **correlação positiva** entre queries e triples — o
graph retriever tem vantagem estrutural por construção. Duas mitigações:

1. **Validação manual amostral** (450 triples + 100 queries overlap, 3
   anotadores) — planejada para a próxima fase
2. **Avaliação em queries "naturais"** — as 15 queries da Tabela 10 do
   paper LQ-RAG, ou queries curadas manualmente por advogados

A ablação atual serve como **upper bound** do ganho; a distribuição pode
ser revisada após validação humana.

---

## 6. Impacto nas hipóteses da dissertação

### H1: "Graph retrieval agrega informação não redundante a BM25+Vector"

**Suportada.** Evidências:
- graph% = 88.5% (chunks do graph aparecem no top-5 da fusão)
- +15pp em HR@5 vs baseline A
- Canais isolados HR@5: BM25+Vec=37.5%, Graph=53.5%, Fused=52.5%
  (próximo do melhor individual, não apenas média)

### H2: "RRF preserva benefícios quando canais têm escalas diferentes"

**Suportada.** Não foi necessário normalizar scores entre BM25/FAISS/Graph.
A fusão acontece em espaço de rank, não de score.

### H3: "Facts estruturais melhoram resposta do LLM"

**Não testada** (requer TruLens/geração). Hipótese pendente pra
Fase 3 (integração com `app.py`).

---

## 7. Arquivos da Fase 2

```
src/
├── evaluation/
│   └── gold_query_generator.py          Geração de gold queries via LLM
├── rag/
│   ├── graph_llamaindex.py              Wrapper BaseRetriever
│   └── graph_augmented_retriever.py     Fusão RRF multi-canal

scripts/
├── demo_graph_retrieval.py              Demo do graph retriever isolado (Fase 1)
├── eval_graph_retriever.py              HR@k/MRR do graph standalone
├── demo_augmented_retrieval.py          Demo do pipeline fundido (trace per canal)
└── ablation_abc.py                      Ablação A/B/C sobre gold queries

tests/
├── test_graph_llamaindex.py             14 testes do wrapper
└── test_graph_augmented_retriever.py    15 testes RRF

data/processed/
├── gold_queries.jsonl                   200 gold queries anchored to triples
└── ablation_abc_results.json            Resultados da ablação
```

Total: **29 testes novos** na Fase 2 + 16 da Fase 1 = 45 testes automatizados
no projeto.

---

## 8. Próximos passos

Duas direções possíveis:

### Direção 1 — Avaliar impacto de C via TruLens (AR/CR/G)

Integrar o `GraphAugmentedRetriever` com o pipeline de geração do
`app.py` do LQ-RAG e rodar TruLens nas mesmas queries do paper original.
Mede se os **facts no contexto** melhoram a resposta (Groundedness
principalmente).

Custo: ~\$2-5 OpenAI (TruLens usa GPT-4 como judge).

### Direção 2 — Validação humana dos triples + queries (para o paper)

Protocolo documentado em [01_extraction_pipeline.md § 10](01_extraction_pipeline.md):
- 450 triples anotados (estratificados)
- 150 sobrepostos entre 3 anotadores
- Fleiss κ ≥ 0.6

Essencial pra defensa metodológica do benchmark publicado.

Recomendo **Direção 1 primeiro** — fecha o ciclo de avaliação quantitativa
antes do ciclo qualitativo/humano.

---

## Referências

- Cormack, G. V., et al. *"Reciprocal rank fusion outperforms Condorcet
  and individual rank learning methods."* SIGIR 2009.
- Wahidur, R. S. M. et al. *"Legal Query RAG."* IEEE Access, 2025.
- Chase, H. *"LlamaIndex Documentation — BaseRetriever API"*.
  https://docs.llamaindex.ai
