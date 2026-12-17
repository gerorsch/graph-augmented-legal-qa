# Graph-Augmented Retrieval for Legal Question Answering

Code and evaluation artifacts for the JURIX 2026 paper:

> **Graph-Augmented Retrieval for Legal Question Answering: Decisive at Retrieval, Bounded by the Generator.**
> G. J. Queiroz, A. C. A. Nascimento, P. B. C. Miranda.
> *Legal Knowledge and Information Systems — JURIX 2026*, Frontiers in Artificial Intelligence and Applications, vol. 436, pp. 157–168. IOS Press.
> [doi:10.3233/FAIA261386](https://doi.org/10.3233/FAIA261386)

The project asks a simple question: **does adding a legal knowledge graph to a RAG pipeline actually help legal question answering, and where?** It builds an LLM-extracted knowledge graph over a U.S. legal corpus, plugs it into a strong BM25 + dense retrieval baseline, and evaluates the variants with paired statistics. In short, the graph channel measurably improves retrieval (context relevance and groundedness), while answer relevance stays bounded by the generator.

## Pipeline

```
corpus (case law, statutes, public-domain treatises)
   │
   ├─ Layer 1  chunking + LLM triple extraction (gpt-4o-mini, OpenAI Batch API)
   ├─ Layer 2  canonicalization: dedup, alias table, closed-vocabulary validation
   ├─ Layer 3  enriched entity graph + chunk mentions + provenance (Neo4j)
   ├─ Layer 4  GraphRAG: Leiden communities + LLM community summaries
   └─ Layer 5  benchmarks: local, multi-hop, global and de-lexicalized "hard" queries
   │
   └─ Retrieval variants evaluated against the baseline
        A1  BM25 + vector retrieval with RRF fusion (LQ-RAG re-implementation)
        B   A1 + knowledge-graph entity → chunk channel
        C   B + prose "fact" nodes built from graph triples
        V5/V6  chunk-enriched rationales, KG2RAG-style 1-hop expansion with hub penalty
        D   GraphRAG global search over community summaries
```

The ontology has 14 node types and 23 relations (Case, Statute, LegalDoctrine, StandardOfReview, RatioDecidendi, …), with a precision filter that rejects mis-typed extractions.

## Key results (local test set, n = 170, paired against A1)

| Variant | Metric | Δ vs A1 | 95% bootstrap CI | Holm-corrected |
|---|---|---:|---|:---:|
| C (KG + prose facts) | Context relevance | **+0.072** | [+0.046, +0.101] | ✓ |
| C (KG + prose facts) | Groundedness | **+0.086** | [+0.041, +0.133] | ✓ |
| C (KG + prose facts) | Answer relevance | ±0.000 | [−0.053, +0.053] | — |

Evaluation uses greedy decoding for reproducibility, TruLens-style LLM judges (gpt-4o), paired bootstrap confidence intervals, Wilcoxon tests, Cliff's δ and Holm correction. Full reports, threats to validity and judge-validation studies are in [`results/graphrag_comparison/`](results/graphrag_comparison/), with the canonical run in `v5_deterministic_rerun/`.

## Repository layout

```
src/
  extraction/   LLM triple extraction (sync + Batch API), entity pre-extraction
  rag/          retrievers (graph, graph-augmented, KG2RAG-style), LQ-RAG pipeline, query router
  graphrag/     global search over community summaries
  evaluation/   gold-query generation, LLM judge
  dataset/      loader for the released knowledge graph
scripts/        layer builders (build_layer1..5), experiments (exp_*), statistics and figures
data_v2/        corpus manifests and corpus-acquisition scripts
docs/           extraction, retrieval and benchmark design notes
results/        evaluation outputs, statistical analyses and figures
tests/          unit tests
```

## Data

The knowledge graph and benchmarks are released as **Legal-KG-Bench** on Zenodo: [doi:10.5281/zenodo.21270504](https://doi.org/10.5281/zenodo.21270504). The construction and packaging code lives in [gerorsch/legal-kg-bench](https://github.com/gerorsch/legal-kg-bench). Raw corpora and intermediate layers are not stored in this repository.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=...            # extraction, generation and judging
export NEO4J_PASSWORD=...            # local graph store
docker compose up -d                 # Neo4j 5 (Bolt on localhost:7689)
pytest -q
```

## Citation

```bibtex
@inproceedings{queiroz2026graphaugmented,
  title     = {Graph-Augmented Retrieval for Legal Question Answering: Decisive at Retrieval, Bounded by the Generator},
  author    = {Queiroz, George Justino de and Nascimento, Andr{\'e} C{\^a}mara Alves do and Miranda, P{\'e}ricles Barbosa Cunha de},
  booktitle = {Legal Knowledge and Information Systems -- JURIX 2026},
  series    = {Frontiers in Artificial Intelligence and Applications},
  volume    = {436},
  pages     = {157--168},
  publisher = {IOS Press},
  year      = {2026},
  doi       = {10.3233/FAIA261386}
}
```

## License

Code released under the MIT License. Check the license of each upstream corpus before redistributing derived data.
