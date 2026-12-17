# Corpus Selection Methodology for Dataset v2

Date: 2026-05-04

## 1. Methodological Position

The Corpus v2 source set was selected through purposive sampling, not random
sampling. The goal is not to represent the full universe of legal materials or
to claim comprehensive coverage of United States, European, or common-law
doctrine. The goal is to build an open, reproducible, and doctrinally diverse
benchmark corpus for legal knowledge graph construction and graph-augmented
retrieval.

The corpus should therefore be described as:

> a reproducible legal GraphRAG benchmark corpus built from open doctrinal and
> primary-law sources.

It should not be described as:

> a representative corpus of the legal domain.

This distinction matters because the experiments evaluate retrieval and graph
construction behavior under controlled corpus conditions. They do not estimate
the distribution of legal doctrine in the legal system as a whole.

## 2. Selection Criteria

Sources were selected according to six criteria.

### 2.1 Legal Availability and Reproducibility

The corpus prioritizes sources that are openly available, Creative Commons
licensed, public domain, or official government/institutional materials. This
supports:

- reproducible corpus construction;
- transparent license audit;
- publication of metadata, triples, graph structure, and short evidence spans;
- independent regeneration by future researchers.

Commercial copyrighted treatises are deliberately excluded from the publishable
dataset, even when they would improve doctrinal quality, because they would make
redistribution and auditability substantially harder.

### 2.2 Doctrinal Coverage

The original corpus was heavily concentrated in constitutional, EU, and
comparative public law. Corpus v2 expands coverage toward core legal education
and legal reasoning areas:

- contracts;
- torts;
- constitutional law and constitutional rights;
- criminal law and criminal procedure;
- civil procedure;
- evidence;
- corporations and business law;
- statutory interpretation;
- intellectual property;
- remedies and postconviction remedies;
- legal writing, argumentation, and judicial ethics.

This is intended to reduce topical imbalance and make the benchmark more
appropriate for testing local, multi-hop, and global legal retrieval.

### 2.3 Structural Richness for Knowledge Graph Extraction

Legal casebooks, treatises, and primary-law materials were preferred because
they frequently expose graph-relevant structures:

- legal concepts and doctrines;
- tests, standards, elements, and exceptions;
- citations to cases and statutes;
- doctrinal contrasts and modifications;
- explanatory passages that connect facts, rules, and authorities.

These source types are especially suitable for typed KG extraction because they
contain both expository legal prose and explicit legal references.

### 2.4 Multi-hop Retrieval Potential

The corpus was selected to support retrieval paths that require more than direct
semantic similarity. Examples include:

- chunk -> case -> doctrine -> legal test;
- chunk -> statute -> interpreted doctrine -> case;
- chunk -> right -> standard of review -> exception;
- chunk -> legal element -> broader test -> applied case;
- chunk -> citation -> neighboring doctrinal discussion.

This matters because the downstream research question is not only whether a
retriever finds semantically similar text, but whether graph structure improves
auditable retrieval and explanation in legal reasoning tasks.

### 2.5 Modern and Historical Balance

The corpus deliberately combines modern open legal teaching materials with
public-domain historical treatises.

Modern open sources such as CALI eLangdell, H2O/Open Casebook, Open Textbook
Library, Saylor, and Open SUNY provide contemporary doctrinal framing and
classroom-style legal explanations.

Historical public-domain sources such as Story, Kent, Cooley, Holmes,
Greenleaf, Bishop, Cardozo, Pomeroy, and Thayer provide foundational common-law
and constitutional vocabulary and tend to increase graph density.

Historical sources must be labeled as historical legal materials. They are not
treated as authoritative statements of current law.

### 2.6 Primary-law Anchoring

Primary-law materials were included to anchor doctrinal discussion in
authoritative legal texts, including:

- the United States Constitution;
- Constitution Annotated;
- the European Convention on Human Rights;
- TEU, TFEU, EU Charter, protocols, annexes, declarations, and tables;
- the UK Human Rights Act 1998.

These sources help generate and validate entities such as `Statute`,
`LegalRight`, and `Court`, and relations such as `REFERENCES_STATUTE`,
`INTERPRETS`, and `APPLIED_IN`.

## 3. Source Families

Corpus v2 uses four broad source families.

| Family | Role in corpus | Examples |
|---|---|---|
| Modern open casebooks and textbooks | Contemporary doctrinal explanation and case-based legal reasoning | CALI eLangdell, H2O/Open Casebook |
| Broad open legal textbooks | Introductory coverage and definitional breadth | Open Textbook Library, Saylor, Open SUNY |
| Historical public-domain treatises | Foundational common-law and constitutional concepts; graph density | Story, Kent, Cooley, Holmes, Greenleaf, Bishop, Cardozo |
| Primary law | Normative anchors and authoritative legal text | Constitution, CONAN, ECHR, EU treaties, Human Rights Act |

## 4. Inclusion and Exclusion Rules

### Included

- openly available legal textbooks and casebooks with permissive or
  research-compatible licenses;
- public-domain treatises and historical legal works;
- official primary-law sources;
- sources with enough doctrinal or citation density to support KG extraction;
- sources covering underrepresented legal areas from the original corpus.

### Excluded From the Publishable Dataset

- modern commercial treatises without redistribution permission;
- sources whose license status is unclear;
- duplicate files or combined packages that would create repeated chunks;
- materials that are primarily bibliographic, administrative, or non-doctrinal;
- documents that cannot be parsed with acceptable quality after conversion.

## 5. Known Limitations

The corpus has several intentional and unavoidable limitations:

- it is not statistically representative of all legal materials;
- it is biased toward open-access and public-domain sources;
- it is English-language and common-law-heavy;
- modern commercial doctrinal sources are underrepresented;
- historical materials may contain obsolete doctrine;
- OCR and PDF conversion quality vary across older sources;
- teaching materials may simplify, reorganize, or selectively excerpt doctrine;
- EU, UK, and US materials coexist, so jurisdiction must be tracked in metadata
  and analysis.

These limitations should be reported as threats to validity, not hidden. They
are acceptable because the dataset is designed for reproducible GraphRAG and KG
method evaluation rather than as a comprehensive legal corpus.

## 6. Methodological Claim for Paper or Dissertation

Suggested wording:

> The corpus was constructed through purposive sampling rather than random
> sampling. The objective was not to represent the full universe of legal
> materials, but to create an open, reproducible, and doctrinally diverse corpus
> suitable for evaluating legal knowledge graph construction and
> graph-augmented retrieval. Sources were selected according to legal
> availability, doctrinal coverage, structural richness, citation density, and
> relevance to multi-hop legal reasoning.
>
> The corpus prioritizes Creative Commons legal casebooks, public-domain
> treatises, and official primary-law sources. This choice supports
> reproducibility, auditability, and future dataset publication. Modern open
> textbooks provide contemporary doctrinal framing, while historical
> public-domain treatises capture foundational common-law concepts and increase
> graph density. Historical materials are explicitly labeled as such and are not
> treated as statements of current law. Primary-law materials anchor doctrinal
> discussion in statutes, constitutional provisions, treaties, and rights
> instruments, enabling retrieval tasks that require moving between doctrinal
> explanation and authoritative legal text.

## 7. Corpus v2 Freeze Status

Corpus v2 has been frozen into reproducible manifest and chunk artifacts.

Generated artifacts:

- `data/corpus_new/corpus_manifest_v2.json`;
- `data/corpus_new/all_chunks.jsonl`;
- `data/corpus_new/chunking_report_v2.json`;
- `data/corpus_new/chunking_report_v2.md`.
- `data/corpus_new/ocr_quality_audit_v2.json`;
- `data/corpus_new/ocr_quality_audit_v2.md`;
- `data/corpus_new/ocr_quality_spotcheck_v2.jsonl`.

Freeze summary:

- 53 included documents;
- 53 parsed documents;
- 0 parse failures;
- 0 empty-text documents;
- 76,514 useful chunks;
- 76,840 raw chunks;
- 326 short chunks filtered;
- 0 final duplicated `chunk_id`s.

Several Archive.org PDF scans are retained for provenance but excluded from the
frozen input because OCR/plain-text Archive.org versions with the same stems are
available and parseable. This avoids PDF-extraction artifacts such as older
scans with words concatenated without spaces.

OCR audit summary:

- 5 Archive.org OCR text replacements audited;
- 14,663 historical OCR chunks checked;
- 113 chunks flagged by conservative heuristics as suspicious (0.77%);
- 100 spot-check samples written for human review.

## 8. Next Step to Create the Dataset

The next step is a stratified validation extraction before the full LLM run.

Recommended immediate sequence:

1. Draw a 500-1,000 chunk validation sample from `all_chunks.jsonl`, stratified
   by source family, corpus role, jurisdiction, and historical/modern status.
2. Run the current ontology and extraction prompt on this sample.
3. Audit extraction quality by source family, especially historical OCR,
   primary-law PDFs, H2O DOCX files, and Saylor reconstructed text.
4. Record missing entity/relation types only if they recur across multiple
   source families or materially affect retrieval.
5. After ontology review, run full extraction in shards.

The practical gate before full extraction is now:

> Corpus v2 is frozen, all documents parse, all chunks are regenerated, and a
> stratified extraction sample shows that the current ontology remains adequate.
