# Legal Corpus Tooling — KG-LQ-GNN

Ferramentas para expandir o corpus do projeto KG-LQ-GNN de forma
**cirúrgica** — baixando exatamente o que o KG atual referencia, em vez
de listas genéricas.

## Filosofia

Após análise da documentação do projeto (eval v0, layers 1-5, ablação
A/B/C/V5), a expansão do corpus precisa atacar **gaps mensuráveis**:

| Sintoma observado | Causa-raiz | Ferramenta para atacar |
|---|---|---|
| `REFERENCES_STATUTE` HR@5=10%, G−30% em C | Estatutos referenciados são nós-stub (sem text-source) | `extract_referenced_entities.py` + EUR-Lex/govinfo no `primary_law_manifest.yaml` |
| Casos como nós-stub (APPLIED_IN, OVERRULED_BY etc) | Mesma causa para casos | `extract_referenced_entities.py` + CAP/HUDOC |
| 27% gold queries com gold entity ausente | Recall baixo da extração + paráfrase escassa | `corpus_manifest.yaml` (mais H2O da mesma jurisdição) |
| Hubs gigantes inundando seeds | Distribuição enviesada do corpus | `corpus_manifest.yaml` (Tier B clássicos balanceia) |

Ou seja: **expandir o que falta**, não "adicionar mais livros".

## Estrutura

```
legal_corpus/
├── extract_referenced_entities.py    # NOVO — extrai stubs do triples.jsonl
├── primary_law_manifest.yaml         # NOVO — fontes oficiais por jurisdição
├── download_corpus.py                # downloader (igual à v1)
├── corpus_manifest.yaml              # treatises e casebooks gerais
├── find_archive_org.py               # helper Internet Archive
└── README.md                         # este arquivo
```

## Workflow recomendado

### Etapa 1 — Diagnóstico do KG atual

```bash
# Inspeção rápida do schema (rode SEMPRE primeiro)
python extract_referenced_entities.py \
    --triples data/processed/triples.jsonl \
    --inspect

# Se o schema bate, extraia de fato
python extract_referenced_entities.py \
    --triples data/processed/triples.jsonl \
    --out-dir data/processed/external_refs
```

Saída em `data/processed/external_refs/`:
- `external_refs_report.md` — relatório legível, top-50 estatutos e casos
- `referenced_statutes.csv` — todos os estatutos, ranqueados por menções
- `referenced_cases.csv` — todos os casos, ranqueados por menções
- `external_refs.json` — mesmo conteúdo em JSON para consumo programático

**Atenção a falsos positivos:** o extrator é inclusivo. Use a coluna
`object_types` para filtrar:
- Para estatutos: aceite só `Statute|Treaty|Constitution|Regulation|Directive|Act`
- Para casos: aceite só `Case|Decision|Judgment` (descarte `Court`, `Doctrine`, etc)
- Use `jurisdiction` para priorizar conforme o foco da tese

**Adaptação de schema:** se o seu `triples.jsonl` tiver formato diferente
do esperado (`{subject: {type, name}, relation, object: {type, name}, source_chunk_id}`),
ajuste a função `parse_triple()` no topo do `extract_referenced_entities.py`.
O modo `--inspect` te mostra os primeiros records crus para você
diagnosticar.

### Etapa 2 — Expansão do `primary_law_manifest.yaml`

Para cada item do top-30 que valer a pena cobrir:

1. Identifique a fonte canônica (a coluna `suggested_source` te dá uma dica)
2. Para EU: busque o CELEX em https://eur-lex.europa.eu/
3. Para US: vá no https://uscode.house.gov/ (Títulos) ou na CAP (casos)
4. Para ECHR: vá no https://hudoc.echr.coe.int/ (casos) ou coe.int (texto da convenção)
5. Para UK: https://www.legislation.gov.uk/ (estatutos) ou https://www.bailii.org/ (casos)
6. Cole no `primary_law_manifest.yaml` e marque `skip: false`

### Etapa 3 — Download

```bash
# Treatises e casebooks (corpus geral)
python download_corpus.py \
    --manifest corpus_manifest.yaml \
    --out data/raw/treatises

# Direito primário (cobre os stubs do KG)
python download_corpus.py \
    --manifest primary_law_manifest.yaml \
    --out data/raw/primary_law
```

Os dois manifestos são independentes — pode rodar separados, com
diretórios de saída diferentes, para manter o tracking limpo no
pipeline downstream.

### Etapa 3.5 — Amostra estratificada antes da extração completa

Antes de gastar uma rodada completa de LLM sobre `all_chunks.jsonl`, gere
uma amostra estratificada do corpus congelado. Isso evita que `--limit N`
pegue apenas os primeiros chunks de um documento grande, como o
`archive_us_constitution_annotated.pdf`.

```bash
python data_v2/select_stratified_extraction_sample.py \
    --sample-size 1000 \
    --max-per-doc 40 \
    --min-per-doc 5 \
    --drop-first-per-doc 2
```

Saídas em `data/corpus_new/sample/`:
- `stratified_1000_chunks.jsonl` — amostra pronta para o extrator
- `stratified_1000_summary.json` — contagens estruturadas
- `stratified_1000_report.md` — relatório de cobertura

Comando recomendado para a validação barata da Layer 3:

```bash
uv run python -m src.extraction.triple_extractor \
    --chunks-file data/corpus_new/sample/stratified_1000_chunks.jsonl \
    --output-dir data/processed/triples_corpus_v2_stratified_1000 \
    --llm-backend openai \
    --llm-model gpt-4o-mini
```

Se a validação estratificada mostrar baixo rendimento dos treatises
históricos, materialize os splits de extração:

```bash
python data_v2/create_extraction_splits.py
```

Saídas em `data/corpus_new/extraction_splits/`:
- `phase1_current_primary_chunks.jsonl` — doutrina moderna + primary law
- `phase2_historical_treatise_chunks.jsonl` — treatises históricos
- `extraction_splits_report.md` — relatório e comandos de extração

Comando recomendado para a extração principal do corpus v2:

```bash
uv run python -m src.extraction.triple_extractor \
    --chunks-file data/corpus_new/extraction_splits/phase1_current_primary_chunks.jsonl \
    --output-dir data/processed/triples_corpus_v2_phase1_current_primary \
    --llm-backend openai \
    --llm-model gpt-4o-mini
```

### Etapa 3.6 — Preparar release para Layer 2

Depois que a extração Phase 1 terminar, materialize a estrutura de
release esperada pelo `scripts/build_layer2.py`:

```bash
uv run python data_v2/prepare_phase1_layer1_release.py
```

Saídas em `data/releases/legal_kg_v2_phase1/`:
- `corpus_manifest.json` — manifesto v2 filtrado para os 40 documentos da Phase 1
- `layer1_raw/chunks.jsonl` — chunks extraídos
- `layer1_raw/chunks_meta.jsonl` — metadados de chunks sem texto completo
- `layer1_raw/raw_triples.jsonl` — triples brutos da extração
- `layer1_raw/layer1_stats.json` — estatísticas da extração e da release

Em seguida rode a Layer 2:

```bash
uv run python scripts/build_layer2.py \
    --release-dir data/releases/legal_kg_v2_phase1 \
    --dataset-version legal_kg_v2_phase1
```

### Etapa 3.7 — Rodar Layer 3

Comece pela projeção do grafo entity-only. Essa etapa não usa LLM:

```bash
uv run python scripts/build_layer3.py \
    --release-dir data/releases/legal_kg_v2_phase1 \
    --dataset-version legal_kg_v2_phase1 \
    --only graph
```

Depois rode a análise de coverage/orphans. Essa etapa usa LLM apenas para
classificar uma amostra de chunks órfãos:

```bash
uv run python scripts/build_layer3.py \
    --release-dir data/releases/legal_kg_v2_phase1 \
    --dataset-version legal_kg_v2_phase1 \
    --only coverage \
    --coverage-sample 300 \
    --random-seed 42 \
    --model gpt-4o-mini
```

Evite rodar `build_layer3.py` sem `--only` nesta fase: isso também aciona
`desc`, que gera descrições para todos os nós/arestas e pode ficar caro no
corpus v2. A recuperação seletiva de órfãos deve vir depois de inspecionar
`layer3_enriched/coverage_report.md`.

### Etapa 3.8 — Gerar Layer 5 local

A Layer 5 da v2 deve ser gerada a partir dos triples limpos da própria
release, não a partir das queries da v1. Comece com uma amostra pequena para
validação manual:

```bash
uv run python scripts/build_layer5_v2.py \
    --release-dir data/releases/legal_kg_v2_phase1 \
    --dataset-version legal_kg_v2_phase1 \
    --only local \
    --local-target 20 \
    --generation-mode llm \
    --model gpt-4o-mini
```

Inspecione `data/releases/legal_kg_v2_phase1/layer5_benchmarks/local_queries.jsonl`.
Se a qualidade estiver adequada, gere o conjunto local completo:

```bash
uv run python scripts/build_layer5_v2.py \
    --release-dir data/releases/legal_kg_v2_phase1 \
    --dataset-version legal_kg_v2_phase1 \
    --only local \
    --local-target 200 \
    --generation-mode llm \
    --model gpt-4o-mini
```

Depois materialize os splits e o protocolo:

```bash
uv run python scripts/build_layer5_v2.py \
    --release-dir data/releases/legal_kg_v2_phase1 \
    --dataset-version legal_kg_v2_phase1 \
    --skip local multi_hop global
```

`multi_hop` também é suportado pelo script, mas deve passar por validação
manual mais rigorosa antes de ser usado como benchmark publicável. `global`
depende de `layer4_graphrag/community_reports.jsonl`, portanto só deve ser
rodado depois da Layer 4.

### Etapa 4 — Re-extração e re-medição

Depois de adicionar primary law ao corpus, re-rode:

1. Pipeline de extração de triples (Layer 1)
2. Layer 2 (alias table — agora pega "Article 6 ECHR" via texto do tratado)
3. Layer 3 (orphan recovery — esperado: queda de orphans)
4. Layer 4 (community detection — esperado: comunidades melhor formadas)
5. Layer 5 (gold queries — refazer)
6. Ablação A/B/C/V5

**Métrica chave a observar:** `REFERENCES_STATUTE` G em C. Se a hipótese
está certa, deve subir de 0.46 para algo próximo do baseline (~0.66+),
porque agora o nó `Article 6 ECHR` tem text-source e o community summary
do Layer 4 vai trazer prosa real em vez de stub.

## Sobre casos individuais (CAP, HUDOC, BAILII)

Cadastrar centenas de casos individuais no manifesto é insustentável.
Para a próxima iteração, vale considerar:

- **Script `download_cap_cases.py`** que itera sobre `referenced_cases.csv`
  filtrando por `jurisdiction=US AND detected_citation != ""`, baixa via
  API CAP (sem auth), e produz um manifesto auto-gerado
- Análogo para HUDOC e BAILII (sem APIs públicas tão limpas, exigem
  scraping mais cuidadoso)

Posso preparar isso quando você terminar a Etapa 1 — o output do extractor
vai me dizer exatamente quantos casos de cada jurisdição precisam ser
cobertos, e aí dá para dimensionar se script é overkill ou necessário.

## Sobre o que NÃO está aqui (ainda)

Conforme conversado: foco do benchmark de retrieval permanece common-law/EU
para preservar comparabilidade com LQ-RAG. PT-BR fica para Jurisprudentia/MAS
(produção), não para esta tese.

## Sobre Tier C (copyright comercial)

Mantido o mesmo posicionamento da v1 do README: não é automatizado.
Caminhos legítimos para acesso à Tier C:
- HeinOnline / vLex / Westlaw / Lexis via biblioteca do TJPE ou da
  universidade (CAFe / Portal CAPES)
- Internet Archive Controlled Digital Lending (https://archive.org/details/inlibrary)
- Pedido direto a editoras (West, Aspen, Foundation Press) explicando
  uso interno em pesquisa
- ALI para Restatements e Model Penal Code
