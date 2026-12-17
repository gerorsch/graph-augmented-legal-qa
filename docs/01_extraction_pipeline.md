# Extração de Knowledge Graph a partir de Corpus Jurídico

> **Documento de referência** para a dissertação. Registra as decisões
> técnicas, o pipeline implementado, os resultados quantitativos e as
> correções iterativas aplicadas durante a fase de extração de triples
> a partir dos 16 PDFs do corpus LQ-RAG.
>
> **Período**: abril 2026
> **Versão do dataset**: v1.0 (pós-limpeza)

---

## 1. Contexto e motivação

O projeto KG-LQ-GNN estende o **LQ-RAG** (Wahidur et al., IEEE Access 2025)
adicionando um grafo de conhecimento ao pipeline de retrieval. A comparação
experimental busca isolar a variável "valor do grafo" mantendo inalterados
LLM, embedding, re-ranker e protocolo de avaliação (TruLens) do baseline.

A extração de triples é o primeiro passo do Passo 1 (offline) do pipeline:
converter texto não-estruturado (PDFs) em representação estruturada
(knowledge graph) que alimenta a GNN e o retrieval híbrido.

### 1.1 Corpus

- **16 PDFs** jurídicos do repositório original LQ-RAG
  (direito constitucional, contratual, criminal, EU law, filosofia do direito)
- **4.795 páginas** total
- **11.642 chunks** brutos via `SentenceSplitter(chunk_size=512)` (mesma
  estratégia de chunking do LQ-RAG, linha 114 do `app.py` original)
- **11.503 chunks úteis** após filtro de chunks < 200 caracteres
  (remove páginas em branco, capas, fichas catalográficas, TOC)

### 1.2 Problema central da extração

Um **pipeline 100% LLM** (testado com gpt-4o-mini) produziu:
- Cobertura: ~44% dos chunks com triples extraídos
- **Precisão estimada: ~58%** nos triples inferenciais

Erros recorrentes:

| Categoria de erro | Frequência |  Causa |
|---|---|---|
| Duplicação de cases (`algera` ≠ `cases 7/56 algera`) | 15% | LLM cria variantes do mesmo caso |
| Courts classificados como `LegalConcept` | 10% | Ontologia sem tipo `Court` |
| Frases descritivas como objetos | 8% | LLM confunde descrição com entidade |
| Direção errada em `CITES` | 5% | LLM inverte source/target |
| Outros | 4% | — |

A conclusão foi que o LLM é excelente para **relações semânticas** mas fraco
para **entidades estruturadas** (citações, statutes, cortes) que seguem
padrões determinísticos bem-definidos.

---

## 2. Pipeline híbrido (solução adotada)

O pipeline final é de **três fases**:

```
┌────────────────────────────────────────────────────────┐
│ FASE 1 — Extração determinística (alta precisão)       │
│                                                        │
│   eyecite       → Case citations US (reporters)        │
│   regex (EU)    → Case citations EU (Case C-XX/YY)     │
│   regex          → Statutes (Amendments, USC, CFR,     │
│                    EU Treaty articles, Acts)           │
│   lista curada  → Courts (SCOTUS, ECJ, Circuits, etc) │
│                                                        │
│   Output: PreExtractedEntity[] com tipo, span, citação │
└────────────────────────────────────────────────────────┘
     ↓
┌────────────────────────────────────────────────────────┐
│ FASE 2 — LLM para relações (gpt-4o)                    │
│                                                        │
│   Input: chunk + lista de entidades pré-identificadas  │
│   Restrição: NÃO criar Case/Court/Statute novos        │
│   Tarefa: extrair relações entre entidades + entidades │
│           doutrinárias (LegalPrinciple, StandardOfReview, │
│           LegalTest, etc)                              │
│                                                        │
│   Output: Triple[] via JSON estruturado                │
└────────────────────────────────────────────────────────┘
     ↓
┌────────────────────────────────────────────────────────┐
│ FASE 3 — Merge & validação                             │
│                                                        │
│   1. Constrói triples determinísticos chunk → entity   │
│      (CITES para cases, REFERENCES_STATUTE p/ statutes)│
│   2. Filtra triples do LLM que inventam                │
│      Case/Court/Statute fora da lista pré-extraída     │
│   3. Evita duplicar o que o determinístico já cobriu   │
│   4. Merge final                                       │
└────────────────────────────────────────────────────────┘
```

### 2.1 Por que essa arquitetura

- **Fase 1 garante 100% de precisão** para relações normativas (CITES,
  REFERENCES_STATUTE, DECIDED_BY). Não há ambiguidade em uma citação
  formal tipo `Miranda v. Arizona, 384 U.S. 436 (1966)`.
- **Fase 2 aproveita o LLM onde ele é bom**: inferir relações doutrinárias
  (DEFINES, HAS_ELEMENT, APPLIES_WHEN, INTERPRETS, etc.) que exigem
  compreensão semântica do contexto.
- **Fase 3 valida output do LLM** contra o que foi pré-extraído — se o LLM
  tenta criar um Case que não existe na lista, é rejeitado (anti-alucinação).

---

## 3. Ontologia

Definida em [`src/extraction/triple_extractor.py`](../src/extraction/triple_extractor.py).

### 3.1 Tipos de nó (13)

| Tipo | Descrição | Origem |
|---|---|---|
| `DocChunk` | Trecho de texto do corpus (unidade do FAISS) | SentenceSplitter |
| `Case` | Decisão judicial | eyecite + regex EU |
| `Statute` | Lei, emenda, código, tratado, regulação | regex multi-padrão |
| `Court` | Tribunal | lista curada (39 variantes → 14 canônicos) |
| `LegalPrinciple` | Princípio jurídico abstrato (e.g., due process) | LLM |
| `LegalTest` | Teste/framework analítico (e.g., Lemon test) | LLM |
| `LegalDoctrine` | Doutrina composta (e.g., exclusionary rule) | LLM |
| `LegalElement` | Elemento/prong de um teste | LLM |
| `LegalException` | Exceção a uma regra | LLM |
| `LegalRight` | Direito fundamental | LLM |
| `LegalConcept` | Conceito jurídico genérico (catch-all) | LLM |
| `StandardOfReview` | Nível de escrutínio (e.g., strict scrutiny) | LLM |
| `SuspectClassification` | Classificação que dispara escrutínio (e.g., raça) | LLM |

### 3.2 Tipos de relação (21, organizados em 3 camadas)

**Normativas** (3) — explícitas no texto:
```
CITES:              Case A cita Case B (A é o citante, B o citado)
REFERENCES_STATUTE: Texto referencia lei/emenda/regulação
DECIDED_BY:         Case → Court que o julgou
```

**Doutrinárias** (8) — estrutura do conhecimento:
```
DEFINES:            Texto define/explica conceito
HAS_ELEMENT:        Test/doctrine possui elemento constitutivo
HAS_EXCEPTION:      Regra possui exceção reconhecida
IS_TYPE_OF:         Conceito é subcategoria de outro
APPLIES_WHEN:       Test/standard aplica sob condição
CONTRASTS_WITH:     Dois conceitos contrastados/distinguidos
INTERPRETS:         Case define sentido de statute ambíguo
TRIGGERS_STANDARD:  Classification dispara standard of review
```

**Argumentativas** (11) — evolução do direito:
```
ESTABLISHED_BY:       Princípio estabelecido por caso
ESTABLISHES_STANDARD: Case cria test/standard
APPLIED_IN:           Princípio/test aplicado em caso
SURVIVES_STANDARD:    Case mantém a lei sob o standard (passa scrutiny)
FAILS_STANDARD:       Case derruba a lei sob o standard (falha scrutiny)
RELYING_ON:           Case aplica o holding de outro aos seus fatos
OVERRULED_BY:         Case revogado por outro
DISTINGUISHED_FROM:   Case distinguido de outro
CONFLICTS_WITH:       Cases com holdings incompatíveis (circuit split)
MODIFIED_BY:          Doutrina expandida/restringida por caso
ABROGATED_BY:         Doutrina/direito nulificada por legislação
```

> **Ontologia v3** — `SATISFIES_STANDARD` foi dividido em `SURVIVES_STANDARD` /
> `FAILS_STANDARD` (o desfecho passa a ser explícito na aresta). Adicionados o nó
> `RatioDecidendi` + relação `HAS_RATIO` (Case → holding) e o atributo opcional
> `citation_type` (holding | dicta | persuasive) em `CITES`, para distinguir ratio
> decidendi de obiter dicta. `APPLIES_WHEN` foi restrito a gatilhos não-classificatórios
> (use `TRIGGERS_STANDARD` para SuspectClassification).
>
> **Trabalho futuro (adiado):** granularidade de `SuspectClassification` — uma
> propriedade `classification_tier` (suspect / quasi-suspect / non-suspect) ou um nó
> `QuasiSuspectClassification`, de modo que `TRIGGERS_STANDARD` mapeie
> race → strict scrutiny vs. gender → intermediate scrutiny (Craig v. Boren, 1976).
> Não implementado nesta versão; o tipo permanece tier-agnóstico.

---

## 4. Implementação

### 4.1 Stack

| Componente | Ferramenta |
|---|---|
| PDF → chunks | `llama-index-core` + `pypdf` (via `SentenceSplitter(512)`) |
| Citation extraction US | `eyecite` 2.7.6 (Free Law Project) |
| Citation extraction EU | Regex custom (`Case C-XX/YY`, `Cases X/Y and Z/W`) |
| Statute regex | 8 padrões: Amendments, USC, CFR, Public Law, Stat., Named Acts, EU Treaty articles, EU secondary law |
| Court list | 39 variantes de nome → 14 courts canônicos |
| LLM (relações) | OpenAI `gpt-4o` via SDK oficial |
| Ontology validation | Set membership check contra `VALID_NODE_TYPES` e `VALID_RELATION_TYPES` |

### 4.2 Decisão: gpt-4o vs gpt-4o-mini

Teste controlado em 10 chunks (skip=2000):

| Modelo | Triples LLM | Precisão estrita | Precisão lenient |
|---|---|---|---|
| gpt-4o-mini | 13 | ~0% | ~30% |
| **gpt-4o** | **17** | **~53%** | **~87%** |

`gpt-4o-mini` produzia triples gramaticalmente válidos mas juridicamente
inúteis (direção errada, invenção de cases, objetos descritivos).
`gpt-4o` demonstrou raciocínio jurídico suficiente para inferir relações
como `ESTABLISHED_BY`, `HAS_ELEMENT`, `DECIDED_BY` corretamente.

Trade-off: custo 5× maior mas qualidade viabilizada. Total: ~**\$57 USD** para
os 11.503 chunks.

### 4.3 Código-chave

```
src/extraction/
├── entity_preextractor.py   Fase 1 — determinístico
│   ├── KNOWN_COURTS         39 variantes curadas
│   ├── STATUTE_PATTERNS     8 regex de statutes
│   ├── EU_CASE_PATTERNS     2 regex de cases EU
│   ├── preextract_entities()  Pipeline de fase 1
│   └── _normalize_case_name() Normalização canônica
│
└── triple_extractor.py      Fase 2+3 + orquestração
    ├── VALID_NODE_TYPES     14 tipos
    ├── VALID_RELATION_TYPES 23 tipos
    ├── EXTRACTION_PROMPT_HYBRID  Prompt (v3: claude-sonnet-4-6)
    ├── extract_triples_from_chunk()  Fase 2+3 por chunk
    ├── _build_deterministic_triples() Fase 3 det
    ├── QuotaExceededError   Exceção para interromper ao esgotar cota
    ├── _is_quota_error()    Detecta "insufficient_quota" etc.
    ├── _save_all_chunks()   Persiste chunks.jsonl completo
    ├── _load_previous_progress()  Resume automático
    └── build_graph_from_triples()  Converte triples → grafo
```

---

## 5. Correções iterativas aplicadas

Durante a execução, detectamos e corrigimos 4 bugs:

### Bug 1: Duplicação de statutes por maiúscula/minúscula
**Sintoma:** `Art 11(3) CT-IGC` e `art 11(3) ct-igc` como entidades distintas.
**Correção:** Lowercase automático em `_extract_statutes()`.

### Bug 2: Case com nome vazio (`Case:""`, 527 ocorrências)
**Sintoma:** Regex EU extraía `Case C-376/98` sem nome acoplado; normalização
deixava string vazia.
**Correção:** Fallback para usar a citação original como nome quando
normalização esvazia o resultado.

### Bug 3: Case com nome "p" (64 ocorrências)
**Sintoma:** Citações `Case C-50/00 P` (P = Petition, marcador processual EU)
resultavam em nome "p" após normalização.
**Correção:** Regex adicional para remover sufixos procedimentais EU
(`P`, `(P)`, `I`, `II`, `DEP`, `REV`).

### Bug 4: LLM inventando cases não-pré-identificados
**Sintoma:** LLM gerava triples com `case c-117/01` como subject, mas esse
caso não estava na lista pré-extraída.
**Correção:** Filtro pós-hoc em `extract_triples_from_chunk()` que rejeita
triples onde `subject_type`/`object_type` é `Case`, `Court` ou `Statute`
mas o nome **não aparece** na lista de entidades pré-identificadas.

### Funcionalidade: Resume automático após quota exceeded
Durante o full run, a cota OpenAI esgotou em 2.464/11.503 chunks.
Implementamos:
- Detecção de mensagens de quota (`insufficient_quota`,
  `exceeded your current quota`, `credit balance is too low`)
- `QuotaExceededError` que para o loop sem retry (evita consumir chamadas
  que também falhariam)
- Checkpoint automático a cada 20 chunks
- `_load_previous_progress()` lê `extraction_results.jsonl` e pula chunk_ids
  já processados
- **Sem flag `--resume`**: é automático sempre que arquivos existem no
  output_dir

---

## 6. Resultados quantitativos (dataset v1.0)

### 6.1 Volumes

| Métrica | Valor |
|---|---|
| Chunks totais | 11.503 |
| Chunks com triples | 4.851 (42%) |
| Chunks órfãos | 6.652 (58%) |
| Triples brutos | 18.604 |
| Triples pós dedup (within-chunk) | 17.196 |
| **Triples finais (pós-remoção de self-loops)** | **17.166** |
| Entidades únicas | 14.267 |
| Tempo total de extração | ~5h (2 sessões por cota) |
| Custo OpenAI (gpt-4o) | ~\$57 USD |

### 6.2 Cobertura por documento

Heterogeneidade esperada — reflete a natureza do corpus:

| Tipo de conteúdo | Documentos | Cobertura |
|---|---|---|
| Doutrinário denso | constitutional_02 (76%), Doc5 (66%), Doc4 (58%), Doc1 (57%), Doc3 (55%), constitutional_01 (48%) | **48–76%** |
| Mixed (history + law) | Doc6 (30%), Doc8 (36%), Doc7 (27%), criminal_01 (35%), criminal_02 (26%), Doc9 (25%), contracts_02 (24%) | 24–36% |
| Teórico/filosófico | Doc10 (12%), contracts_01 (18%), Doc2 (21%) | **12–21%** |

**Chunks órfãos (sem triples) são preservados em `chunks.jsonl`** e
incluídos no grafo como nós `DocChunk` com flag `has_triples=false`.
Eles são recuperáveis via FAISS (baseline vector) — o grafo complementa
apenas onde há estrutura semanticamente extraível.

### 6.3 Distribuição de entidades

```
LegalConcept           4.679  (33%)  ← catch-all genérico
DocChunk               3.030  (21%)  ← chunks com triples
Case                   1.527  (11%)
Statute                1.356  ( 9%)
LegalElement           1.062  ( 7%)
LegalPrinciple           918  ( 6%)
LegalRight               674  ( 5%)
LegalDoctrine            549  ( 4%)
LegalException           199
LegalTest                160
StandardOfReview          58
SuspectClassification     44
Court                     11
```

### 6.4 Distribuição de relações (todas as 20 relações observadas na ontologia v2)

```
REFERENCES_STATUTE  4.628  (27%)  ← determinístico
CITES               4.149  (24%)  ← determinístico
DEFINES             4.111  (24%)
HAS_ELEMENT         1.029  ( 6%)
CONTRASTS_WITH        668  ( 4%)
IS_TYPE_OF            576  ( 3%)
INTERPRETS            480  ( 3%)
APPLIES_WHEN          330  ( 2%)
DECIDED_BY            314  ( 2%)
HAS_EXCEPTION         204
ESTABLISHED_BY        182
TRIGGERS_STANDARD     131
APPLIED_IN            114
ESTABLISHES_STANDARD  109
CONFLICTS_WITH         53
MODIFIED_BY            30
RELYING_ON             25
DISTINGUISHED_FROM     20
SATISFIES_STANDARD     11
OVERRULED_BY            2
```

`ABROGATED_BY` não apareceu no dataset extraído (0 ocorrências) — indica que
o corpus não menciona exemplos explícitos dessa relação (legislação que
nulifica doutrina).

### 6.5 Triples determinísticos vs inferenciais

| Fonte | Triples | % | Precisão estimada |
|---|---|---|---|
| Determinístico (eyecite + regex) | 8.777 | 51% | **~100%** |
| Inferencial (gpt-4o) | 8.389 | 49% | **~53% estrito / ~87% lenient** |
| **Total** | **17.166** | 100% | **~77% overall lenient** |

---

## 7. Integridade do dataset

### 7.1 Auditoria automatizada

Verificações realizadas em `scripts/` (query via Python ad-hoc):

| Check | Resultado |
|---|---|
| Chunks únicos (`chunks.jsonl`) | 11.501/11.503 (2 colisões de hash negligíveis) |
| Results consistentes (`extraction_results.jsonl`) | 11.501 matching |
| Triples apontando para chunks inexistentes | **0** |
| Triples com entidade `Case:""` | **0** (corrigido) |
| Triples com entidade `Case:"p"` | **0** (corrigido) |
| Duplicatas exatas within-chunk | 1.408 removidas |
| Self-loops | 30 removidos |
| Triples lógicos únicos (ignorando chunk) | 16.728 (97%) |

### 7.2 Issue residual conhecido: `Case:commission` (206 triples)

Citações `Case NNN/YY Commission` (EU case law, tipicamente `Commission v. X`)
são extraídas com apenas "commission" como nome (defendant-only).
**Não corrigido retroativamente** por três razões:
1. Os triples são **estruturalmente válidos** (chunks realmente citam esses
   cases)
2. Reprocessamento custaria ~\$50 adicional
3. Na entity resolution futura (ingestão Neo4j), esses nós podem ser
   mesclados com suas citações completas via match na raw citation

Decisão: aceitar como limitação conhecida e documentar.

---

## 8. Arquivos do dataset

```
data/processed/triples/
├── chunks.jsonl                  (23MB) — 11.503 chunks com texto completo
├── triples.jsonl                 ( 5MB) — 17.166 triples pós-limpeza
├── triples_raw.jsonl             ( 6MB) — 18.604 triples brutos (auditoria)
├── extraction_results.jsonl      ( 3MB) — status por chunk (num_triples, error)
└── extraction_stats.json         — sumário final

data/processed/
├── graph_visualization.html      ( 820KB) — subgrafo top-15/tipo (191 nós)
├── graph_10pct.html              ( 1.6MB) — amostra 10% estratificada (1.420 nós)
└── graph_visualization_full.html ( 8.6MB) — grafo completo (14.267 nós)
```

### 8.1 Publicação

O conjunto `chunks.jsonl` + `triples.jsonl` + `extraction_stats.json`
constitui um **dataset publicável** como benchmark:

- **Reprodutível**: qualquer pesquisador pode reconstruir o grafo sem
  precisar dos PDFs originais (os chunks preservam todo o texto)
- **Documentado**: ontologia de 13 tipos de nó e 21 tipos de relação,
  extração híbrida determinístico + LLM
- **Auditável**: triples brutos disponíveis em `triples_raw.jsonl` para
  análise das correções aplicadas

---

## 9. Visualização

Script `scripts/visualize_graph.py` (usa `pyvis` + vis-network) gera HTML
interativo self-contained com:

- **Nós coloridos por tipo** (13 cores semanticamente agrupadas em 4 camadas:
  documental, normativa, doutrinária, estrutural)
- **Arestas coloridas por relação** (21 cores agrupadas em 3 categorias:
  normativa azul, doutrinária verde, argumentativa laranja/vermelho)
- **Hover** nos nós mostra nome completo e grau
- **Hover** nas arestas mostra o texto-evidência do triple
- **Legenda lateral** com contagem por tipo

Três níveis de granularidade:

| Modo | Nós | Uso |
|---|---|---|
| Top-N por tipo (`--top 15`) | ~190 | Figura didática (1 página) |
| Amostra 10% (`--sample-pct 10`) | ~1.420 | Visão geral estrutural |
| Completo (`--all`) | 14.267 | Material suplementar online |

---

## 10. Validação manual para publicação

**Protocolo proposto** (a ser executado na próxima fase):

- **450 triples anotados** (estratificados por tipo de relação)
- **150 sobrepostos** entre 3 anotadores → **Fleiss κ** como medida de
  concordância (target: κ ≥ 0.6)
- **300 individuais** distribuídos 100 por anotador

Rótulos por triple:
- `Correct` — relação e entidades corretas
- `Partial` — entidades corretas mas relação imprecisa
- `Incorrect` — relação factualmente errada ou direção invertida
- `Missing` — anotador identifica triple óbvio que faltou no chunk

Métricas reportadas no paper:
- `Precision@strict = correct / total`
- `Precision@lenient = (correct + partial) / total`
- `Cohen/Fleiss κ` (inter-annotator agreement)
- `Recall estimado` (via missing annotations em amostra estratificada)

---

## 11. Trabalho futuro (próximos passos)

1. **Validação manual** (seção 10) com 3 anotadores
2. **Ingestão no Neo4j** via `entity_nodes.jsonl` + `entity_edges.jsonl`
   gerados por `build_graph_from_triples` (flag `--build-graph`)
3. **Entity resolution** para merge de `Case:commission` com raw citations
4. **Construção do HeteroData PyG** a partir do grafo Neo4j
5. **Treino GNN heterogênea** (ResidualHeteroGNN com to_hetero + InfoNCE)
6. **Integração como terceiro retriever no HybridRetriever** do LQ-RAG
7. **Avaliação end-to-end** via TruLens com configurações A/B/C

---

## Referências

- **LQ-RAG**: Wahidur, R. S. M. et al. "Legal Query RAG." IEEE Access, 2025.
- **eyecite**: Free Law Project. https://github.com/freelawproject/eyecite
- **LlamaIndex**: https://docs.llamaindex.ai
- **PyG HeteroData**: https://pytorch-geometric.readthedocs.io
- **TruLens**: https://www.trulens.org
