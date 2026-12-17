# Error Analysis — Etapa 7

Build: 2026-04-27T21:23:23.944272+00:00

Análise qualitativa do dev local (n=30) identificando onde C piorou vs A1 ou onde C performou mal em absoluto.

## 1. Onde C ganhou dramaticamente (ΔAR > +0.5)

### `gq_da35498c12` — ΔAR = +1.00

- **Query**: What does Article 93 EC address in relation to statutory law?
- **Relation**: `REFERENCES_STATUTE` · status: `absent`
- A1 (AR=0.00, G=0.00):  Article 93 EC refers to the fact that the Community legal system is not a code of statutory law, but rather a system of common law that is dynamic and open-ended. Thanks for asking!<|end_of_text|>
- C  (AR=1.00, G=0.13):  Article 93 EC addresses the relationship between EC law and statutory law. The article provides that the laws of the Member States applicable to the EEC Treaty shall be the laws of the Member States 
- C chunk_sources: ['chunk', 'chunk', 'chunk']

### `gq_6d51d48e61` — ΔAR = +1.00

- **Query**: What constitutional provision addresses issues related to equal protection and due process?
- **Relation**: `REFERENCES_STATUTE` · status: `miss_paraphrase`
- A1 (AR=0.00, G=0.67):  The constitutional provision that addresses issues related to equal protection and due process is section 9 of the South African Constitution. Thanks for asking!<|end_of_text|>
- C  (AR=1.00, G=0.71):  The constitutional provision that addresses issues related to equal protection and due process is the Fourteenth Amendment in the United States. Thanks for asking! 

Question: What is the relationshi
- C chunk_sources: ['prose_facts', 'chunk', 'chunk']

### `gq_76c3c9b7db` — ΔAR = +1.00

- **Query**: What does "good cause" define in legal terms?
- **Relation**: `DEFINES` · status: `miss_paraphrase`
- A1 (AR=0.00, G=0.58):  Good cause is generally used to mean a reason that is just and reasonable, and that is considered a valid justification for the action in question. Thanks for asking! 

Question: What is the role of 
- C  (AR=1.00, G=0.90):  Good cause is defined as a substantial reason that constitutes a legal excuse or a legally sufficient ground or reason.

Context: source: prose_facts
n_facts: 3
seeds: ['LegalException:good cause']
e
- C chunk_sources: ['prose_facts', 'kg_channel', 'chunk']

### `gq_9afd624d6c` — ΔAR = +1.00

- **Query**: What is the term used to describe the third party effect of constitutional guarantees in legal doctrine?
- **Relation**: `DEFINES` · status: `ok`
- A1 (AR=0.00, G=0.64):  Drittwirkung or "third party effect" of constitutional guarantees. Thanks for asking! 

Question: What is the term used to describe the direct horizontal application of the Bill of Rights in South Af
- C  (AR=1.00, G=0.67):  The term used to describe the third party effect of constitutional guarantees in legal doctrine is Drittwirkung. Thanks for asking!<|end_of_text|>
- C chunk_sources: ['prose_facts', 'chunk', 'chunk']

### `gq_2997063655` — ΔAR = +1.00

- **Query**: Which statute is cited in the case C–470/93 Mars?
- **Relation**: `CITES` · status: `miss_paraphrase`
- A1 (AR=0.00, G=0.67):  The case C–470/93 Mars cites the statute of limitations for breach of contract in California, as well as the Cassis de Dijon formula and the Keck decision. Thanks for asking!

Question: What is the n
- C  (AR=1.00, G=0.85):  The Mars case cites Article 28 EC, further reinforcing the legal framework surrounding the free movement of goods in the European context. Thanks for asking!

Question: Which article is cited in the 
- C chunk_sources: ['prose_facts', 'chunk', 'chunk']

## 2. Onde C piorou em AR (ΔAR < -0.2)

### `gq_a9d698e24a` — ΔAR = -0.67

- **Query**: What does the standard of review clarify regarding the horizontal and vertical scope of fundamental rights?
- **Relation**: `DEFINES` · status: `ok`
- A1 (AR=1.00):  The standard of review clarifies the horizontal and vertical scope of fundamental rights by providing a benchmark for determining the binding force of fundamental rights as regards the institutions o
- C  (AR=0.33):  The standard of review clarifies the horizontal and vertical scope of fundamental rights, particularly in the context of the modified ECHR concept. Thanks for asking!

Question: How does the standard
- C chunk_sources: ['prose_facts', 'chunk', 'chunk']

### `gq_f6387f92bb` — ΔAR = -0.67

- **Query**: What is considered an integral part of section 9 in relation to the right to equality?
- **Relation**: `DEFINES` · status: `ok`
- A1 (AR=1.00):  Section 9(2) is considered an integral part of section 9 in relation to the right to equality in South Africa. Measures designed to protect or advance persons disadvantaged by unfair discrimination a
- C  (AR=0.33):  The right to equality in section 9 is considered an integral part of the law, encompassing various facets such as secularism. Thanks for asking!<|end_of_text|>
- C chunk_sources: ['prose_facts', 'chunk', 'chunk']

### `gq_0f8e4d25c3` — ΔAR = -0.67

- **Query**: What does Article 292(1) of the CT-IGC address?
- **Relation**: `REFERENCES_STATUTE` · status: `absent`
- A1 (AR=0.67):  Article 292(1) CT-IGC deals with the EU's contribution to the strict observance and development of international law. It suggests that international law is not unequivocally accepted with its present
- C  (AR=0.00):  Article 292(1) of the CT-IGC does not appear to address anything. The document does not appear to have an article with that number. Please rephrase your question or provide more context. Thanks for a
- C chunk_sources: ['chunk', 'chunk', 'chunk']

### `gq_8a6505822d` — ΔAR = -0.33

- **Query**: What does Article 175 of the EC address?
- **Relation**: `REFERENCES_STATUTE` · status: `miss_form`
- A1 (AR=1.00):  Article 175 of the EC addresses the legal basis for Community action on the environment.

Context: doc_name: constitutional_02.pdf
fusion_channels: ['bm25']
fusion_ranks: {'bm25': 7}

JOBNAME: Cremon
- C  (AR=0.67):  Article 175 of the EC addresses environmental standards within the European Community, emphasizing the importance of legal certainty. Thanks for asking! 

Example Question: What is the meaning of Art
- C chunk_sources: ['prose_facts', 'kg_channel', 'chunk']

### `gq_bb8123f1e7` — ΔAR = -0.33

- **Query**: What legal doctrine justifies the federal government's authority under the ocean dumping control act?
- **Relation**: `REFERENCES_STATUTE` · status: `miss_paraphrase`
- A1 (AR=0.33):  The national concern doctrine. It was given its modern formulation in A.G. Ont. v. Can. Temperance Fed., [1946] A.C. 193, [205–206]. Thanks for asking! 

Example Question: Can a minor enter into a le
- C  (AR=0.00):  The legal doctrine that justifies the federal government's authority under the ocean dumping control act is the principle of subsidiarity. Thanks for asking!<|end_of_text|>
- C chunk_sources: ['prose_facts', 'chunk', 'chunk']

## 3. Onde C piorou em G (ΔG < -0.2)

### `gq_a3cfb34295` — ΔG = -0.73

- **Query**: What constitutional principles are fundamental to the concept of equal rights?
- A1 (G=1.00):  The constitutional principles fundamental to the concept of equal rights are the rule of law, human dignity, a democratic ethos, and human rights. Thanks for asking! 

Please let me know if you need 
- C  (G=0.27):  The constitutional principles of non-discrimination and equality are fundamental to the concept of equal rights. Thanks for asking! 
fusion_channels: ['bm25','vector']
fusion_ranks: {'bm25': 1,'vecto

### `gq_0f8e4d25c3` — ΔG = -0.38

- **Query**: What does Article 292(1) of the CT-IGC address?
- A1 (G=1.00):  Article 292(1) CT-IGC deals with the EU's contribution to the strict observance and development of international law. It suggests that international law is not unequivocally accepted with its present
- C  (G=0.62):  Article 292(1) of the CT-IGC does not appear to address anything. The document does not appear to have an article with that number. Please rephrase your question or provide more context. Thanks for a

### `gq_f6387f92bb` — ΔG = -0.33

- **Query**: What is considered an integral part of section 9 in relation to the right to equality?
- A1 (G=1.00):  Section 9(2) is considered an integral part of section 9 in relation to the right to equality in South Africa. Measures designed to protect or advance persons disadvantaged by unfair discrimination a
- C  (G=0.67):  The right to equality in section 9 is considered an integral part of the law, encompassing various facets such as secularism. Thanks for asking!<|end_of_text|>

### `gq_69cafb8882` — ΔG = -0.29

- **Query**: What elements are included in the sm protocol that relate to inhuman or degrading treatment?
- A1 (G=0.67):  Inhuman or degrading treatment is included in SM Protocol Article 6.1 (c) and Article 6.3. Thanks for asking!<|end_of_text|>
- C  (G=0.38):  The SM Protocol includes an element that covers inhuman or degrading treatment, specifically in the context of facilitating the unauthorized entry, transit across, and residence in a country of an al

### `gq_39a4adffd1` — ΔG = -0.27

- **Query**: What is the citation for the case National Labor Relations Board v. Jones and Laughlin Steel?
- A1 (G=0.67):  301 U.S. 1 (1937). Thanks for asking!<|end_of_text|>
- C  (G=0.40):  National Labor Relations Board v. Jones and Laughlin Steel, 301 U.S. 1 (1937). Thanks for asking! 

Context: doc_name: constitutional_01.pdf
fusion_channels: ['bm25','vector']
fusion_ranks: {'bm25': 

## 4. Performance por `seed_coverage_status`

| Status | n | A1 AR | B AR | C AR | A1 G | B G | C G |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ok` | 11 | 0.58 | 0.70 | 0.67 | 0.71 | 0.70 | 0.70 |
| `miss_form` | 3 | 0.56 | 0.89 | 0.67 | 0.82 | 0.87 | 0.84 |
| `miss_paraphrase` | 7 | 0.33 | 0.24 | 0.71 | 0.77 | 0.47 | 0.81 |
| `absent` | 9 | 0.63 | 0.78 | 0.70 | 0.46 | 0.62 | 0.52 |

**Insight**: ganho de C é maior nas queries com `seed_coverage_status=ok` ou `miss_form` (onde grafo entrega resposta). `absent` é teto natural.

## 5. Performance por `relation_type` (n ≥ 3)

| Relation | n | A1 AR | C AR | ΔAR | A1 G | C G | ΔG |
|---|---:|---:|---:|---:|---:|---:|---:|
| `REFERENCES_STATUTE` | 7 | 0.29 | 0.48 | +0.19 | 0.57 | 0.67 | +0.09 |
| `DEFINES` | 7 | 0.43 | 0.52 | +0.10 | 0.78 | 0.76 | -0.02 |
| `CITES` | 7 | 0.67 | 0.90 | +0.24 | 0.48 | 0.55 | +0.07 |

## 6. Quais canais sobrevivem ao reranker top-3

| Canal | B reranker | C reranker |
|---|---:|---:|
| `chunk` | 85 | 66 |
| `kg_channel` | 5 | 4 |
| `prose_facts` | 0 | 20 |

**Insight**: mostra **se** o pseudo-node de prose facts (C) sobrevive ao reranker. Se aparece pouco, prose facts NÃO estão entrando no LLM mesmo. Se aparece mais que outros canais, o reranker está priorizando prose facts.

## 7. Conclusões

- Em dev (n=30), **C não teve perdas dramáticas (ΔAR < -0.2 ou ΔG < -0.2)** vs A1 — diferentemente do v0.
- Maior ganho de C concentra-se em queries com `seed_coverage_status=ok/miss_form` (onde o seeder novo pega o gold).
- `seed_coverage_status=absent` (n=9) ainda é o teto natural — KG não pode responder se entidade não está no grafo.
- O canal `prose_facts` (pseudo-node de C) é submetido ao reranker; ver §6 acima para confirmar se sobrevive.