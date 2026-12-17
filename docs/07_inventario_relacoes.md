# Inventário de relações do Legal KG

Gerado automaticamente de `data/releases/legal_kg_v3` (`scripts/build_relation_inventory.py`). Dataset: `legal_kg_v3`.

Fontes: `ontology.json` + `layer3_enriched/edges_enriched.jsonl` (grafo entity-only — exclui CITES/REFERENCES_STATUTE com origem DocChunk, que vivem em `chunk_mentions`).

## Resumo

- Tipos de relação declarados na ontologia: **23**.
- Tipos presentes no grafo enriquecido: **20**.
- Total de arestas entity-only: **7,212**.
- Arestas com mais de um chunk de evidência: **578** (8.01%).
- Declaradas mas sem arestas: `CITES`, `ESTABLISHES_STANDARD`, `CONFLICTS_WITH`.

## Distribuição por relação

| Relação | Categoria | Arestas | % do grafo | Chunks/aresta média | Max chunks | Arestas multi-chunk |
|---|---:|---:|---:|---:|---:|---:|
| `HAS_RATIO` | normativa | 3699 | 51.29% | 1.04 | 4 | 150 |
| `DECIDED_BY` | normativa | 1720 | 23.85% | 1.27 | 12 | 371 |
| `REFERENCES_STATUTE` | normativa | 1 | 0.01% | 1.00 | 1 | 0 |
| `HAS_ELEMENT` | doutrinaria | 395 | 5.48% | 1.04 | 3 | 15 |
| `HAS_EXCEPTION` | doutrinaria | 317 | 4.40% | 1.07 | 5 | 15 |
| `APPLIES_WHEN` | doutrinaria | 229 | 3.18% | 1.03 | 5 | 4 |
| `DEFINES` | doutrinaria | 203 | 2.81% | 1.03 | 3 | 5 |
| `IS_TYPE_OF` | doutrinaria | 154 | 2.14% | 1.05 | 3 | 6 |
| `CONTRASTS_WITH` | doutrinaria | 43 | 0.60% | 1.00 | 1 | 0 |
| `INTERPRETS` | doutrinaria | 15 | 0.21% | 1.13 | 3 | 1 |
| `TRIGGERS_STANDARD` | doutrinaria | 4 | 0.06% | 1.00 | 1 | 0 |
| `ESTABLISHED_BY` | argumentativa | 155 | 2.15% | 1.01 | 2 | 2 |
| `APPLIED_IN` | argumentativa | 124 | 1.72% | 1.02 | 2 | 2 |
| `RELYING_ON` | argumentativa | 74 | 1.03% | 1.04 | 2 | 3 |
| `SURVIVES_STANDARD` | argumentativa | 28 | 0.39% | 1.14 | 2 | 4 |
| `OVERRULED_BY` | argumentativa | 27 | 0.37% | 1.00 | 1 | 0 |
| `FAILS_STANDARD` | argumentativa | 12 | 0.17% | 1.00 | 1 | 0 |
| `ABROGATED_BY` | argumentativa | 6 | 0.08% | 1.00 | 1 | 0 |
| `DISTINGUISHED_FROM` | argumentativa | 3 | 0.04% | 1.00 | 1 | 0 |
| `MODIFIED_BY` | argumentativa | 3 | 0.04% | 1.00 | 1 | 0 |

## Catálogo das relações

### Categoria normativa

#### `REFERENCES_STATUTE`

A text passage or case references a statute or constitutional provision.

- Arestas: 1 · domínio ['DocChunk', 'Case'] → range ['Statute']
  - `Case:interstate transit co. v. lindsey` --REFERENCES_STATUTE--> `Statute:interstate transit co. v. lindsey` (chunk `66941b95c677`)

#### `DECIDED_BY`

A case was decided by a particular court.

- Arestas: 1720 · domínio ['Case'] → range ['Court']
  - `Case:obergefell v. . hodges` --DECIDED_BY--> `Court:supreme court of the united states` (chunk `1416e51b66a0`)
  - `Case:2 johnson 383` --DECIDED_BY--> `Court:supreme court of the united states` (chunk `b9047831d1e3`)

#### `HAS_RATIO`

A case has a ratio decidendi (holding) — the rule of law it actually decided. Structural link from the case to its binding holding, distinct from obiter dicta.

- Arestas: 3699 · domínio ['Case'] → range ['RatioDecidendi']
  - `Case:obergefell v. . hodges` --HAS_RATIO--> `RatioDecidendi:same sex couples may exercise the fundamental right to marry` (chunk `1416e51b66a0`)
  - `Case:2 johnson 383` --HAS_RATIO--> `RatioDecidendi:the culmination of a long struggle for parliamentary supremacy` (chunk `b9047831d1e3`)

### Categoria doutrinaria

#### `DEFINES`

A text or authority defines or explains a legal concept.

- Arestas: 203 · domínio ['Statute', 'Case', 'LegalDoctrine', 'DocChunk'] → range ['LegalConcept', 'LegalPrinciple', 'LegalDoctrine', 'LegalRight', 'LegalTest', 'StandardOfReview']
  - `LegalConcept:house judiciary committee` --DEFINES--> `LegalPrinciple:perjury` (chunk `20817c1abaae`)
  - `LegalConcept:house` --DEFINES--> `LegalPrinciple:obstruction of justice` (chunk `20817c1abaae`)

#### `HAS_ELEMENT`

A legal test or doctrine has a specific constituent element or prong.

- Arestas: 395 · domínio ['LegalTest', 'LegalDoctrine'] → range ['LegalElement']
  - `LegalPrinciple:incompatibility clause` --HAS_ELEMENT--> `LegalElement:concurrent officeholding` (chunk `af22dd896eb0`)
  - `LegalPrinciple:ineligibility clause` --HAS_ELEMENT--> `LegalElement:federal office` (chunk `af22dd896eb0`)

#### `HAS_EXCEPTION`

A legal rule, principle, or doctrine has a recognized exception.

- Arestas: 317 · domínio ['LegalDoctrine', 'LegalPrinciple', 'LegalRight'] → range ['LegalException']
  - `LegalPrinciple:incompatibility clause` --HAS_EXCEPTION--> `LegalException:resigning one’s seat in congress` (chunk `af22dd896eb0`)
  - `LegalPrinciple:ineligibility clause` --HAS_EXCEPTION--> `LegalException:willing to resign` (chunk `af22dd896eb0`)

#### `IS_TYPE_OF`

A concept is a subcategory or specialization of another. Used at the INSTANCE level (this named concept is a kind of that named concept), not as a class-level taxonomy declaration. For class-level taxonomy, `owl:subClassOf` is the RDF-native alternative a downstream OWL export should prefer.

- Arestas: 154 · domínio ['LegalConcept', 'LegalDoctrine', 'LegalRight', 'LegalPrinciple'] → range ['LegalConcept', 'LegalDoctrine', 'LegalRight', 'LegalPrinciple']
  - `LegalConcept:amtrak` --IS_TYPE_OF--> `LegalConcept:governmental entity` (chunk `533eeeb14d36`)
  - `LegalConcept:amtrak` --IS_TYPE_OF--> `LegalConcept:private entity` (chunk `533eeeb14d36`)

#### `APPLIES_WHEN`

A legal test applies under a specific NON-classification condition (a legal principle or concept). Classification triggers (race, gender, …) use TRIGGERS_STANDARD instead, which is the canonical classification → standard mechanism.

- Arestas: 229 · domínio ['LegalTest'] → range ['LegalPrinciple', 'LegalConcept']
  - `LegalDoctrine:intergovernmental tax immunity` --APPLIES_WHEN--> `LegalConcept:imparing the sovereignty of the federal government or state governments` (chunk `b4584269e27b`)
  - `LegalConcept:spending clause legislation` --APPLIES_WHEN--> `LegalPrinciple:general welfare requirement` (chunk `446213773f68`)

#### `CONTRASTS_WITH`

Two concepts, doctrines, or principles are explicitly contrasted or distinguished.

- Arestas: 43 · domínio ['LegalConcept', 'LegalPrinciple', 'LegalDoctrine', 'StandardOfReview', 'LegalTest'] → range ['LegalConcept', 'LegalPrinciple', 'LegalDoctrine', 'StandardOfReview', 'LegalTest']
  - `LegalConcept:wisconsin’s wrongful death statute` --CONTRASTS_WITH--> `LegalConcept:full faith and credit` (chunk `40334b969b18`)
  - `LegalConcept:compelled speech` --CONTRASTS_WITH--> `Statute:first amendment` (chunk `356af922a0a6`)

#### `INTERPRETS`

A case or legal authority interprets the meaning of a statute or constitutional provision.

- Arestas: 15 · domínio ['Case', 'Court'] → range ['Statute']
  - `Case:marvel characters, inc. v. simon` --INTERPRETS--> `Statute:17 u.s.c. § 304` (chunk `9690ea062df1`)
  - `Case:cartoon network lp, lllp v. csc holdings, inc.` --INTERPRETS--> `Statute:17 u.s.c. § 512` (chunk `a392ef461c07`)

#### `TRIGGERS_STANDARD`

A classification or right invocation triggers a specific level of scrutiny.

- Arestas: 4 · domínio ['SuspectClassification', 'LegalRight'] → range ['StandardOfReview']
  - `SuspectClassification:sex` --TRIGGERS_STANDARD--> `StandardOfReview:intermediate scrutiny` (chunk `9d01ba1b9963`)
  - `SuspectClassification:mental retardation` --TRIGGERS_STANDARD--> `StandardOfReview:more exacting standard of judicial review` (chunk `9344f4966617`)

### Categoria argumentativa

#### `ESTABLISHED_BY`

A legal principle, doctrine, test, or standard was established by a specific case. Semantic inverse of ESTABLISHES_STANDARD when both endpoints are Case ↔ Test/Standard.

- Arestas: 155 · domínio ['LegalPrinciple', 'LegalDoctrine', 'LegalTest', 'StandardOfReview'] → range ['Case']
  - `Statute:twenty sixth amendment` --ESTABLISHED_BY--> `Statute:twenty fifth amendment` (chunk `5d5591c450ca`)
  - `LegalConcept:amtrak` --ESTABLISHED_BY--> `Statute:rail passenger service act of 1970` (chunk `3c08f3049bcb`)

#### `APPLIED_IN`

A principle, doctrine, or test is applied in a specific case.

- Arestas: 124 · domínio ['LegalPrinciple', 'LegalDoctrine', 'LegalTest'] → range ['Case']
  - `LegalRight:luria` --APPLIED_IN--> `LegalPrinciple:due process` (chunk `073ff937ce54`)
  - `LegalRight:luria` --APPLIED_IN--> `LegalPrinciple:equal protection` (chunk `073ff937ce54`)

#### `SURVIVES_STANDARD`

A case UPHOLDS the challenged law or government action under a specific standard of review — the law passes scrutiny and survives. Mutually exclusive outcome with FAILS_STANDARD (replaces the ambiguous former SATISFIES_STANDARD).

- Arestas: 28 · domínio ['Case'] → range ['StandardOfReview']
  - `Case:sessions v. . morales santana` --SURVIVES_STANDARD--> `StandardOfReview:heightened scrutiny` (chunk `b64282ea4682`)
  - `Case:winter v. wolnitzek` --SURVIVES_STANDARD--> `StandardOfReview:strict scrutiny` (chunk `b0073da778fd`)

#### `FAILS_STANDARD`

A case STRIKES DOWN the challenged law or government action under a specific standard of review — the law fails scrutiny. Mutually exclusive outcome with SURVIVES_STANDARD (replaces the ambiguous former SATISFIES_STANDARD).

- Arestas: 12 · domínio ['Case'] → range ['StandardOfReview']
  - `Case:2 smith 494` --FAILS_STANDARD--> `StandardOfReview:lower level of scrutiny` (chunk `74d4fd850497`)
  - `Case:air reg. grp. v. epa` --FAILS_STANDARD--> `StandardOfReview:chevron` (chunk `128a4a511b3c`)

#### `RELYING_ON`

A case relies on another as precedent for its reasoning. Stronger semantic claim than CITES (which is purely structural).

- Arestas: 74 · domínio ['Case'] → range ['Case']
  - `Case:vernor v. autodesk, inc.` --RELYING_ON--> `Case:triad sys. corp. v. se. express co.` (chunk `2ecdb6ca6531`)
  - `Case:vernor v. autodesk, inc.` --RELYING_ON--> `Case:mai sys. corp. v. peak computer, inc.` (chunk `2ecdb6ca6531`)

#### `OVERRULED_BY`

A case is explicitly overruled by a later case.

- Arestas: 27 · domínio ['Case'] → range ['Case']
  - `Case:west coast hotel co. v. parrish` --OVERRULED_BY--> `Case:adkins v. children ’s hospital of d.c.` (chunk `db2de051d971`)
  - `Case:carey v. saffold` --OVERRULED_BY--> `Case:nara v. frank` (chunk `78f994e2586a`)

#### `DISTINGUISHED_FROM`

A case is distinguished from another (i.e., declared inapplicable as precedent due to differing facts or context).

- Arestas: 3 · domínio ['Case'] → range ['Case']
  - `Case:mayberry v. pennsylvania` --DISTINGUISHED_FROM--> `Case:ungar v. sarafite` (chunk `cb63f7dee028`)
  - `Case:cartoon network lp v. csc holding, inc.` --DISTINGUISHED_FROM--> `Case:mai systems corp. v. peak computer inc.` (chunk `63028f70ca75`)

#### `MODIFIED_BY`

A doctrine, principle, or test is expanded or narrowed by a later case.

- Arestas: 3 · domínio ['LegalDoctrine', 'LegalPrinciple', 'LegalTest', 'StandardOfReview'] → range ['Case']
  - `LegalConcept:separate but equal` --MODIFIED_BY--> `LegalConcept:state law operating a law school open to white students only` (chunk `48eb8c2c46c7`)
  - `Case:yommer v. mckenzie` --MODIFIED_BY--> `LegalDoctrine:restatement (second) of torts` (chunk `c8c7d7a41393`)

#### `ABROGATED_BY`

A doctrine, principle, common-law right, or rule is nullified by subsequent legislation. Stronger than OVERRULED_BY (which is jurisprudential, not legislative).

- Arestas: 6 · domínio ['LegalDoctrine', 'LegalPrinciple', 'LegalRight'] → range ['Statute']
  - `Statute:pub. l. no. 824` --ABROGATED_BY--> `Statute:pub. l. no. 85` (chunk `4dddfa90eb54`)
  - `Statute:south african democratic transition support act of 1993` --ABROGATED_BY--> `Statute:pub. l. no. 103 149` (chunk `88ee27fa7a14`)
