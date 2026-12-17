"""
Etapa 6 v1: roda configs A1, B, C e V5 nas dev/test splits do Layer 5 local benchmark.

v1 substitui o GraphRetriever do v0 por:
- B: KGEntityToChunksRetriever (entity_to_chunks via Layer 3 + new EntitySeedResolver)
- C: B + ProseFactContext anexado como pseudo-node (texto em prosa, não sintético)
- V5: B + chunks completos enriquecidos com prose facts rastreados por source_chunks

Pipeline: BM25 + Vector + (KG channel) → RRF top-20 → bge-reranker top-3 → LLM HFM → judge

Uso:
    # Dev split smoke (30 queries × 3 configs ≈ 30min, ~$5):
    python scripts/exp_etapa6_local_v1.py --split dev

    # Test split (170 queries × 3 ≈ 3h, ~$15):
    python scripts/exp_etapa6_local_v1.py --split test
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

import config
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from src.dataset import LegalKGLoader
from src.evaluation.lqrag_judge import LQRAGJudge
from src.rag.entity_seed_resolver import EntitySeedResolver
from src.rag.graph_augmented_retriever import GraphAugmentedRetriever
from src.rag.local_engines import KGEntityToChunksRetriever
from src.rag.prose_fact_context import ProseFactContext
from src.rag.prose_fact_enriched_retriever import (
    ProseFactEnrichedChunkRetriever,
    TwoSectionGraphContextPostprocessor,
)
from src.rag.kg2rag_expanded_retriever import KG2RAGExpandedRetriever
from src.rag.lqrag_pipeline import (
    LQRAGConfig,
    build_query_engine,
    build_shared_components,
)
from src.rag.response_cleaner import clean_response

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# C variant: B + prose facts pseudo-node (replaces synthetic v0 facts)
# ─────────────────────────────────────────────────────────────────────

class ProseFactsRetriever(BaseRetriever):
    """Retriever que envolve outro e adiciona pseudo-node com prose facts.

    Design: chama o retriever base (BM25/Vector/KG), depois adiciona um node extra
    cujo texto é o ProseFactContext.build() para os seeds detectados na query.
    O reranker depois decide se o pseudo-node sobrevive ao top-3.
    """
    def __init__(self, base_retriever, loader, resolver, prose_builder,
                 max_facts: int = 8, fact_node_score: float = 0.85):
        super().__init__()
        self.base = base_retriever
        self.loader = loader
        self.resolver = resolver
        self.prose_builder = prose_builder
        self.max_facts = max_facts
        self.fact_node_score = fact_node_score

    def _retrieve(self, query_bundle: QueryBundle):
        nodes = list(self.base.retrieve(query_bundle))
        seeds, _ = self.resolver.find_seeds(query_bundle.query_str)
        if not seeds:
            return nodes
        text, records = self.prose_builder.build(seeds, max_facts=self.max_facts)
        if not text or not text.strip():
            return nodes
        # Stable id — hash of query so cache works
        nid = f"prose_facts_{hash(query_bundle.query_str) & 0xFFFFFFFF:08x}"
        fact_node = TextNode(
            text=text,
            id_=nid,
            metadata={
                "source": "prose_facts",
                "n_facts": len(records),
                "seeds": seeds[:5],
                "edge_ids": [r["edge_id"] for r in records],
            },
        )
        nodes.append(NodeWithScore(node=fact_node, score=self.fact_node_score))
        return nodes


# ─────────────────────────────────────────────────────────────────────
# Pipeline setup (reusa do eval_trulens_abc.py)
# ─────────────────────────────────────────────────────────────────────

def build_local_channels(layer1_chunks_path: Path, top_k: int,
                          vector_cache_dir: Path):
    """BM25 + Vector compartilhados pelas 3 configs."""
    print(f"[setup] Loading {layer1_chunks_path}", flush=True)
    chunks = [json.loads(l) for l in layer1_chunks_path.read_text().strip().split("\n") if l]
    nodes = [
        TextNode(text=c["text"], id_=c["chunk_id"],
                 metadata={"doc_name": c["doc_name"]})
        for c in chunks
    ]
    print(f"[setup]   {len(nodes)} chunks", flush=True)

    print(f"[setup] BM25…", flush=True)
    t0 = time.time()
    bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=top_k)
    print(f"[setup]   BM25: {time.time()-t0:.1f}s", flush=True)

    print(f"[setup] Vector (FT GIST-Law-Embed)…", flush=True)
    t0 = time.time()
    if vector_cache_dir.exists():
        print(f"[setup]   carregando cache: {vector_cache_dir}", flush=True)
        storage_ctx = StorageContext.from_defaults(persist_dir=str(vector_cache_dir))
        vector_index = load_index_from_storage(storage_ctx)
    else:
        vector_index = VectorStoreIndex(nodes=nodes, show_progress=True)
        vector_cache_dir.mkdir(parents=True, exist_ok=True)
        vector_index.storage_context.persist(persist_dir=str(vector_cache_dir))
    vector = vector_index.as_retriever(similarity_top_k=top_k)
    print(f"[setup]   Vector: {time.time()-t0:.1f}s", flush=True)

    return bm25, vector


# ─────────────────────────────────────────────────────────────────────
# Per-query
# ─────────────────────────────────────────────────────────────────────

CLEANER_VERSION = "v4"


def run_query_with_judge(qe, query: str, judge: LQRAGJudge,
                         capture_chunks_max: int = 3,
                         generator_model: str = "unknown",
                         measure_stages: bool = False) -> dict:
    # `qe.query()` is the full pipeline: retrieve → rerank → LLM synthesis.
    # Default mode times the whole pipeline as `gen_time_s` only, since
    # adding a separate retrieval+rerank timing pass would double the
    # retriever+postprocessor work (the same bug B2 fixed in multi-hop).
    # When `measure_stages=True`, an opt-in pre-pass runs retriever and
    # postprocessor once just to record `retrieval_time_s` and
    # `rerank_time_s`. This is intended for ablation/cost reporting on
    # NEW runs; v5_deterministic_rerun was captured with measure_stages=
    # False, so those fields are None on its rows.
    retrieval_time_s = None
    rerank_time_s = None
    if measure_stages:
        try:
            t_retr = time.time()
            retr_nodes = qe.retriever.retrieve(query)
            retrieval_time_s = time.time() - t_retr

            t_rerank = time.time()
            from llama_index.core.schema import QueryBundle as _QB
            bundle = _QB(query_str=query)
            post_nodes = retr_nodes
            for pp in qe._node_postprocessors:
                post_nodes = pp.postprocess_nodes(post_nodes, query_bundle=bundle)
            rerank_time_s = time.time() - t_rerank
        except Exception:
            pass

    t0 = time.time()
    response = qe.query(query)
    raw_response = str(response)
    gen_time = time.time() - t0

    # v4: pós-processamento para remover prompt leakage antes do judge
    cleaned_response, was_cleaned = clean_response(raw_response)

    chunks_text: list[str] = []
    context_chunks: list[dict] = []
    for rank, n in enumerate(response.source_nodes[:capture_chunks_max], start=1):
        text = n.node.text
        chunks_text.append(text)
        score = getattr(n, "score", None)
        meta = n.node.metadata or {}
        context_chunks.append({
            "chunk_id": meta.get("chunk_id")
                        or meta.get("doc_id")
                        or getattr(n.node, "node_id", None),
            "text": text,
            "source": meta.get("source", "chunk"),
            "doc_name": meta.get("doc_name"),
            "rank": rank,
            "score": float(score) if score is not None else None,
            # V5 telemetry (S5/M7 semantics):
            #   graph_enriched               — this chunk's rendered text
            #                                   actually carries the graph
            #                                   block (set by post-
            #                                   processor; only chunk[0]).
            #   graph_facts_associated_at_retriever — audit-only flag set
            #                                   by retriever when this
            #                                   chunk had any fact in its
            #                                   source_chunks list, regardless
            #                                   of whether the postprocessor
            #                                   surfaced it in chunk[0]'s
            #                                   rendered block.
            "graph_enriched": bool(meta.get("graph_enriched", False)),
            "graph_facts_associated_at_retriever": bool(
                meta.get("graph_facts_associated_at_retriever", False)
            ),
            "graph_fact_count": int(meta.get("graph_fact_count", 0)),
            "graph_fact_edge_ids": list(meta.get("graph_fact_edge_ids", []) or []),
            "graph_fact_relations": list(meta.get("graph_fact_relations", []) or []),
            "v5_text_chunk_ids": list(meta.get("v5_text_chunk_ids", []) or []),
            "v5_text_chunk_sources": list(meta.get("v5_text_chunk_sources", []) or []),
        })

    # Strict telemetry: chunks where the LLM actually saw a graph block.
    n_chunks_with_visible_graph = sum(1 for c in context_chunks if c["graph_enriched"])
    # Audit telemetry: chunks the retriever associated facts to (>= the
    # visible count, since the postprocessor consolidates into chunk[0]).
    n_chunks_with_associated_facts = sum(
        1 for c in context_chunks if c["graph_facts_associated_at_retriever"]
    )
    n_kg_added_chunks = sum(
        1
        for c in context_chunks
        if c["source"] == "kg_evidence_chunk"
        or "kg_evidence_chunk" in c.get("v5_text_chunk_sources", [])
    )

    t1 = time.time()
    ar, _ = judge.answer_relevance(query, cleaned_response)
    cr, _ = judge.context_relevance_chunks(query, chunks_text)
    g, _ = judge.groundedness(cleaned_response, chunks_text)
    judge_time = time.time() - t1

    return {
        "query": query,
        "response": cleaned_response,
        "response_cleaned": cleaned_response,   # alias (v4 schema)
        "response_raw": raw_response,           # alias (v4 schema)
        "raw_response": raw_response,           # legacy alias
        "was_cleaned": was_cleaned,
        "cleaner_version": CLEANER_VERSION,
        "generator_model": generator_model,
        "judge_model": judge.model,
        "n_chars_raw": len(raw_response),
        "n_chars_cleaned": len(cleaned_response),
        "n_chunks": len(context_chunks),
        "chunk_sources": [c["source"] for c in context_chunks],
        "context_chunks": context_chunks,       # v4: text + metadata persisted
        # V5 telemetry — strict ("rendered graph block visible") + audit
        # ("retriever associated facts to chunk"). See S5/M7.
        "n_chunks_with_visible_graph": n_chunks_with_visible_graph,
        "n_chunks_with_associated_facts": n_chunks_with_associated_facts,
        "n_chunks_enriched": n_chunks_with_visible_graph,  # legacy alias
        "n_kg_added_chunks": n_kg_added_chunks,
        "AR": ar,
        "CR": cr,
        "G": g,
        "gen_time_s": gen_time,                  # full pipeline (retrieve+rerank+LLM)
        "judge_time_s": judge_time,
        "retrieval_time_s": retrieval_time_s,    # None unless measure_stages=True
        "rerank_time_s": rerank_time_s,          # None unless measure_stages=True
    }


def _clear_cuda_cache():
    """Reduce GPU memory fragmentation between queries.

    Empirical mitigation for the recurring `cudaErrorLaunchFailure` we saw
    on RTX 2060 12GB during long evaluation loops (Llama-3-8B 4-bit +
    bge-reranker-large + GIST-Law-Embed all on one device). The crash
    correlates with cumulative GPU memory fragmentation; a periodic
    `empty_cache` + `synchronize` keeps the allocator pool tight.
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def evaluate_config(qe, judge, gold: list, name: str,
                     generator_model: str = "unknown",
                     cuda_cache_clear_every: int = 10,
                     measure_stages: bool = False) -> dict:
    print(f"\n[{name}] {len(gold)} queries…", flush=True)
    rows = []
    failures = []
    t0 = time.time()
    for i, gq in enumerate(gold, 1):
        try:
            row = run_query_with_judge(qe, gq["query"], judge,
                                        generator_model=generator_model,
                                        measure_stages=measure_stages)
            row["query_id"] = gq["query_id"]
            row["relation_type"] = gq.get("relation_type", "?")
            row["seed_coverage_status"] = gq.get("seed_coverage_status", "?")
            rows.append(row)
            if cuda_cache_clear_every > 0 and i % cuda_cache_clear_every == 0:
                _clear_cuda_cache()
            if i == 1:
                print(f"[{name}]   q1 OK  AR={row['AR']:.2f} CR={row['CR']:.2f} G={row['G']:.2f} "
                      f"gen={row['gen_time_s']:.0f}s judge={row['judge_time_s']:.0f}s",
                      flush=True)
            elif i % 5 == 0 or i == len(gold):
                avg_ar = sum(r["AR"] for r in rows) / len(rows)
                avg_cr = sum(r["CR"] for r in rows) / len(rows)
                avg_g = sum(r["G"] for r in rows) / len(rows)
                print(f"[{name}]   {i}/{len(gold)} ({time.time()-t0:.0f}s) "
                      f"AR={avg_ar:.2f} CR={avg_cr:.2f} G={avg_g:.2f}", flush=True)
        except Exception as e:
            import traceback
            failures.append({
                "query_id": gq["query_id"],
                "error": str(e)[:200],
                "tb": traceback.format_exc()[:1000],
            })
            if len(failures) <= 2:
                print(f"[{name}]   q{i} FAIL: {type(e).__name__}: {str(e)[:200]}", flush=True)

    elapsed = time.time() - t0
    n_ok = len(rows)
    avg = {
        "AR": sum(r["AR"] for r in rows) / n_ok if n_ok else float("nan"),
        "CR": sum(r["CR"] for r in rows) / n_ok if n_ok else float("nan"),
        "G": sum(r["G"] for r in rows) / n_ok if n_ok else float("nan"),
    }

    # Per relation_type and per seed_coverage_status
    per_rel = defaultdict(lambda: {"n": 0, "AR": [], "CR": [], "G": []})
    per_seed = defaultdict(lambda: {"n": 0, "AR": [], "CR": [], "G": []})
    for r in rows:
        rel = r["relation_type"]
        per_rel[rel]["n"] += 1
        per_rel[rel]["AR"].append(r["AR"])
        per_rel[rel]["CR"].append(r["CR"])
        per_rel[rel]["G"].append(r["G"])
        sc = r["seed_coverage_status"]
        per_seed[sc]["n"] += 1
        per_seed[sc]["AR"].append(r["AR"])
        per_seed[sc]["CR"].append(r["CR"])
        per_seed[sc]["G"].append(r["G"])

    def _agg(d):
        return {
            k: {
                "n": v["n"],
                "AR": sum(v["AR"]) / len(v["AR"]) if v["AR"] else None,
                "CR": sum(v["CR"]) / len(v["CR"]) if v["CR"] else None,
                "G": sum(v["G"]) / len(v["G"]) if v["G"] else None,
            }
            for k, v in d.items()
        }

    print(f"[{name}] done {elapsed:.0f}s — AR={avg['AR']:.3f} "
          f"CR={avg['CR']:.3f} G={avg['G']:.3f} "
          f"({n_ok}/{len(gold)} ok)", flush=True)

    return {
        "name": name,
        "n": len(gold),
        "n_ok": n_ok,
        "n_failures": len(failures),
        "elapsed_s": elapsed,
        "avg": avg,
        "per_relation": _agg(per_rel),
        "per_seed_coverage_status": _agg(per_seed),
        "rows": rows,
        "failures": failures,
    }


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retriever-top-k", type=int, default=15)
    parser.add_argument("--fusion-top-n", type=int, default=20)
    parser.add_argument("--judge-model", default="gpt-4o",
                        help="OpenAI model for AR/CR/G (TruLens). Default gpt-4o.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--vector-cache",
                        default=str(config.PROCESSED_DIR / "vector_index_ft_ft"))
    parser.add_argument("--output-dir",
                        default=str(config.PROJECT_ROOT / "results" / "graphrag_comparison"))
    parser.add_argument("--variants", nargs="+", default=["A1", "B", "C"],
                        choices=["A1", "B", "C", "V5", "V5_lite", "V6"])
    parser.add_argument("--measure-stages", action="store_true",
                        help="Opt-in: run an extra retriever+rerank pass per "
                             "query to record retrieval_time_s and "
                             "rerank_time_s separately from gen_time_s. "
                             "Roughly doubles non-LLM time per query. NOT "
                             "used by v5_deterministic_rerun.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Carrega gold split
    release = config.PROJECT_ROOT / "data" / "releases" / "legal_kg_v1"
    gold_path = release / "layer5_benchmarks" / "splits" / "local" / f"{args.split}_queries.jsonl"
    gold = [json.loads(l) for l in gold_path.read_text().strip().split("\n") if l]
    if args.limit:
        gold = gold[:args.limit]
    print(f"Gold {args.split}: {len(gold)} queries", flush=True)

    # 2. LegalKGLoader (B/C)
    print(f"\n[setup] LegalKGLoader…", flush=True)
    loader = LegalKGLoader()
    resolver = EntitySeedResolver(loader)
    prose_builder = ProseFactContext(loader)

    # 3. LQ-RAG components (LLM + embed + reranker)
    cfg = LQRAGConfig(
        retriever_top_k=args.retriever_top_k,
        fusion_top_n=args.fusion_top_n,
        llm_max_new_tokens=args.max_new_tokens,
    )
    components = build_shared_components(cfg)

    # 4. Local channels (BM25 + Vector)
    layer1_chunks = release / "layer1_raw" / "chunks.jsonl"
    bm25, vector = build_local_channels(
        layer1_chunks,
        top_k=args.retriever_top_k,
        vector_cache_dir=Path(args.vector_cache),
    )

    # 5. KG channel (B/C)
    kg_channel = KGEntityToChunksRetriever(loader, resolver, similarity_top_k=args.retriever_top_k)

    # 6. Judge
    judge = LQRAGJudge(model=args.judge_model)
    print(f"[setup] Judge: {args.judge_model}", flush=True)

    # 7. Configs
    config_specs: dict = {}
    if "A1" in args.variants:
        config_specs["A1_bm25_vector"] = {
            "retriever": GraphAugmentedRetriever(
                {"bm25": bm25, "vector": vector}, top_n=args.fusion_top_n,
            ),
            "postprocessors": [],
        }
    if "B" in args.variants:
        config_specs["B_plus_kg_v1"] = {
            "retriever": GraphAugmentedRetriever(
                {"bm25": bm25, "vector": vector, "kg": kg_channel},
                top_n=args.fusion_top_n,
            ),
            "postprocessors": [],
        }
    if "C" in args.variants:
        b_v1_retriever = GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "kg": kg_channel},
            top_n=args.fusion_top_n,
        )
        config_specs["C_plus_kg_prose_facts_v1"] = {
            "retriever": ProseFactsRetriever(
                base_retriever=b_v1_retriever,
                loader=loader,
                resolver=resolver,
                prose_builder=prose_builder,
            ),
            "postprocessors": [],
        }
    if "V5" in args.variants:
        b_v1_retriever = GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "kg": kg_channel},
            top_n=args.fusion_top_n,
        )
        config_specs["V5_chunk_enriched_prose_facts"] = {
            "retriever": ProseFactEnrichedChunkRetriever(
                base_retriever=b_v1_retriever,
                loader=loader,
                resolver=resolver,
                prose_builder=prose_builder,
            ),
            "postprocessors": [TwoSectionGraphContextPostprocessor()],
        }
    if "V5_lite" in args.variants:
        # V5_lite: chunk attachment only (R1+R2+R3); NO missing-source-chunk
        # injection (R2-extended). Isolates the contribution of attachment
        # vs evidence retrieval.
        b_v1_retriever_lite = GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "kg": kg_channel},
            top_n=args.fusion_top_n,
        )
        config_specs["V5_lite_chunk_enriched"] = {
            "retriever": ProseFactEnrichedChunkRetriever(
                base_retriever=b_v1_retriever_lite,
                loader=loader,
                resolver=resolver,
                prose_builder=prose_builder,
                add_missing_source_chunks=False,
            ),
            "postprocessors": [TwoSectionGraphContextPostprocessor()],
        }
    if "V6" in args.variants:
        # V6: KG2RAG-style graph-guided expansion (Form 1 + Form 2 + hub
        # penalty). Pre-registered in v6_design.md. Hyperparameters frozen
        # before any test-split run; degree distribution check yielded
        # hub_threshold = max(P99=11, 20) = 20 (~41 hub entities).
        b_v1_for_v6 = GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "kg": kg_channel},
            top_n=args.fusion_top_n,
        )
        config_specs["B_kg_expanded"] = {
            "retriever": KG2RAGExpandedRetriever(
                base_retriever=b_v1_for_v6,
                loader=loader,
                max_seeds=10,
                max_entities_per_seed=5,
                max_neighbors_per_entity=3,
                max_chunks_per_entity=3,
                max_expanded_total=10,
                hub_threshold=20,
                alpha=0.5,
                beta=0.1,
            ),
            "postprocessors": [],
        }

    # 8. Avalia
    results: dict = {}
    for name, spec in config_specs.items():
        print(f"\n{'='*60}\n  CONFIG {name}\n{'='*60}", flush=True)
        qe = build_query_engine(
            spec["retriever"],
            components.llm,
            components.reranker,
            extra_node_postprocessors=spec["postprocessors"],
        )
        results[name] = evaluate_config(qe, judge, gold, name,
                                          generator_model=cfg.llm_model,
                                          measure_stages=args.measure_stages)

    # 9. Tabela comparativa + Δ vs A1
    print(f"\n{'='*72}")
    print(f"ETAPA 6 v1 — local {args.split} — {len(gold)} queries")
    print(f"{'='*72}")
    print(f"{'Config':<28} {'AR':>7} {'CR':>7} {'G':>7} {'n_ok':>6} {'time(s)':>8}")
    print("-" * 72)
    for name, r in results.items():
        a = r["avg"]
        print(f"{name:<28} {a['AR']:>7.3f} {a['CR']:>7.3f} {a['G']:>7.3f} "
              f"{r['n_ok']:>6} {r['elapsed_s']:>8.0f}")
    print("-" * 72)

    if "A1_bm25_vector" in results:
        print(f"\nΔ sobre A1:")
        a1_avg = results["A1_bm25_vector"]["avg"]
        for name, r in results.items():
            if name == "A1_bm25_vector":
                continue
            r_avg = r["avg"]
            deltas = [f"{k}:{r_avg[k]-a1_avg[k]:+.3f}" for k in ("AR", "CR", "G")]
            print(f"  {name:<28}: {' '.join(deltas)}")

    # 10. Salva (merge com existente se houver, para suportar --variants
    #            split em múltiplas execuções sem perder configs já gravadas)
    out_path = out_dir / f"local_{args.split}_v1.json"
    merged: dict = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
            if isinstance(existing, dict):
                merged.update(existing)
        except Exception:
            pass
    merged.update(results)  # new run takes precedence for the same keys
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
    n_variants = sum(1 for v in merged.values() if isinstance(v, dict) and "rows" in v)
    print(f"\nResultados: {out_path} (variants in file: {n_variants})")


if __name__ == "__main__":
    main()
