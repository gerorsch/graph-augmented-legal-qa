"""
Etapa 6: avalia D (GraphRAG global engine) e A1-global nas global queries.

A1-global: usa pipeline LQ-RAG (BM25 + Vector → reranker top-3 → LLM) sobre
            chunks tradicionais. Para queries de sensemaking, isso é o
            comparativo natural — equivalente ao "vector RAG" do paper §4.1.2.

D: usa GraphRAGGlobalEngine (map-reduce sobre community_reports do Layer 4).

Não usa AR/CR/G como métrica principal — em vez disso registra:
- saída final
- partial answers + helpfulness scores (auditável)
- tokens consumidos
- referências preservadas

Para julgamento pairwise A1 vs D vs E, ver scripts/exp_etapa6_pairwise_judge.py.

Uso:
    python scripts/exp_etapa6_global_v1.py --split dev
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

import config
from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from src.dataset import LegalKGLoader
from src.graphrag import GraphRAGGlobalEngine
from src.rag.graph_augmented_retriever import GraphAugmentedRetriever
from src.rag.lqrag_pipeline import (
    LQRAGConfig, build_query_engine, build_shared_components,
)
from scripts.exp_etapa6_local_v1 import build_local_channels

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


CLEANER_VERSION = "v4"


def run_a1_global(qe, gold: list, max_new_tokens: int = 512,
                   generator_model: str = "unknown",
                   capture_chunks_max: int = 5) -> list:
    """A1-global: same LQ-RAG pipeline as local, but with global-style queries."""
    from src.rag.response_cleaner import clean_response
    rows = []
    t0 = time.time()
    for i, gq in enumerate(gold, 1):
        try:
            response = qe.query(gq["query"])
            raw = str(response)
            cleaned, was_cleaned = clean_response(raw)

            context_chunks = []
            for rank, n in enumerate(response.source_nodes[:capture_chunks_max], start=1):
                score = getattr(n, "score", None)
                context_chunks.append({
                    "chunk_id": n.node.metadata.get("chunk_id")
                                or getattr(n.node, "node_id", None),
                    "text": n.node.text,
                    "source": n.node.metadata.get("source", "chunk"),
                    "doc_name": n.node.metadata.get("doc_name"),
                    "rank": rank,
                    "score": float(score) if score is not None else None,
                })

            rows.append({
                "query_id": gq["query_id"],
                "query": gq["query"],
                "response": cleaned,
                "response_cleaned": cleaned,
                "response_raw": raw,
                "raw_response": raw,
                "was_cleaned": was_cleaned,
                "cleaner_version": CLEANER_VERSION,
                "generator_model": generator_model,
                "n_chunks": len(response.source_nodes),
                "context_chunks": context_chunks,
                "persona": gq.get("persona", "?"),
                "task": gq.get("task", "?"),
            })
            if i % 5 == 0 or i == len(gold):
                print(f"[A1_global]   {i}/{len(gold)} ({time.time()-t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"[A1_global]   q{i} FAIL: {e}", flush=True)
    return rows


def run_d_global(engine: GraphRAGGlobalEngine, gold: list,
                  max_communities: int = None,
                  generator_model: str = "unknown") -> list:
    """D: GraphRAGGlobalEngine map-reduce."""
    rows = []
    t0 = time.time()
    for i, gq in enumerate(gold, 1):
        try:
            result = engine.query(gq["query"], max_communities=max_communities)
            rows.append({
                "query_id": gq["query_id"],
                "query": gq["query"],
                "response": result.final_answer,
                "cleaner_version": CLEANER_VERSION,
                "generator_model": generator_model,
                "n_communities": result.n_communities_considered,
                "n_batches": result.n_batches,
                "n_partial_answers": len(result.partial_answers),
                "referenced_community_ids": result.referenced_community_ids,
                "tokens_input": result.tokens_total_input,
                "tokens_output": result.tokens_total_output,
                "partial_answers": [
                    {"helpfulness": p.helpfulness,
                     "n_communities": len(p.community_ids),
                     "answer_preview": p.answer_text[:300]}
                    for p in result.partial_answers
                ],
                "persona": gq.get("persona", "?"),
                "task": gq.get("task", "?"),
            })
            if i % 5 == 0 or i == len(gold):
                avg_tok = sum(r["tokens_input"] + r["tokens_output"]
                              for r in rows) / len(rows)
                print(f"[D_global]   {i}/{len(gold)} ({time.time()-t0:.0f}s) "
                      f"avg_tokens/query={avg_tok:.0f}", flush=True)
        except Exception as e:
            import traceback
            print(f"[D_global]   q{i} FAIL: {e}\n{traceback.format_exc()[:500]}",
                  flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--retriever-top-k", type=int, default=15)
    parser.add_argument("--fusion-top-n", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--vector-cache",
                        default=str(config.PROCESSED_DIR / "vector_index_ft_ft"))
    parser.add_argument("--graphrag-level", type=int, default=1,
                        help="Leiden community level for D (paper §5: C1/C2 best)")
    parser.add_argument("--graphrag-max-communities", type=int, default=80,
                        help="Cap on communities considered per query")
    parser.add_argument("--variants", nargs="+", default=["A1", "D"],
                        choices=["A1", "D"])
    parser.add_argument("--graphrag-model", default="gpt-4o-mini",
                        help="LLM used by D's GraphRAG map-reduce engine.")
    parser.add_argument("--llm-model", default=None,
                        help="Override the LQRAGConfig llm_model used by "
                             "A1_global (default: cfg.llm_model = "
                             "wahid028/llama-3-merged-linear). Pass "
                             "'gpt-4o-mini' here to control for the "
                             "backbone confound when comparing A1_global "
                             "with D_global pairwise (B3 fix).")
    parser.add_argument("--output-dir",
                        default=str(config.PROJECT_ROOT / "results" / "graphrag_comparison"))
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    release = config.PROJECT_ROOT / "data" / "releases" / "legal_kg_v1"
    gold_path = (release / "layer5_benchmarks" / "splits" / "global"
                 / f"{args.split}_queries.jsonl")
    gold = [json.loads(l) for l in gold_path.read_text().strip().split("\n") if l]
    if args.limit:
        gold = gold[:args.limit]
    print(f"Global {args.split}: {len(gold)} queries", flush=True)

    print(f"\n[setup] LegalKGLoader…", flush=True)
    loader = LegalKGLoader()

    results: dict = {}

    # A1-global
    if "A1" in args.variants:
        print(f"\n[setup] LQ-RAG components for A1-global…", flush=True)
        cfg_kwargs = {
            "retriever_top_k": args.retriever_top_k,
            "fusion_top_n": args.fusion_top_n,
            "llm_max_new_tokens": args.max_new_tokens,
        }
        if args.llm_model:
            cfg_kwargs["llm_model"] = args.llm_model
        cfg = LQRAGConfig(**cfg_kwargs)
        components = build_shared_components(cfg)
        layer1_chunks = release / "layer1_raw" / "chunks.jsonl"
        bm25, vector = build_local_channels(layer1_chunks, args.retriever_top_k,
                                              Path(args.vector_cache))
        retriever = GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector}, top_n=args.fusion_top_n,
        )
        qe = build_query_engine(retriever, components.llm, components.reranker)
        print(f"\n{'='*60}\n  A1-GLOBAL\n{'='*60}", flush=True)
        results["A1_global"] = {
            "name": "A1_global",
            "n": len(gold),
            "rows": run_a1_global(qe, gold, args.max_new_tokens,
                                    generator_model=cfg.llm_model),
        }

    # D-global
    if "D" in args.variants:
        print(f"\n[setup] GraphRAG global engine (level={args.graphrag_level})…",
              flush=True)
        engine = GraphRAGGlobalEngine(
            loader, level=args.graphrag_level, model=args.graphrag_model,
            map_token_budget=6000, reduce_token_budget=6000,
        )
        print(f"\n{'='*60}\n  D_GLOBAL\n{'='*60}", flush=True)
        results["D_global"] = {
            "name": "D_global",
            "n": len(gold),
            "rows": run_d_global(engine, gold, args.graphrag_max_communities,
                                   generator_model=args.graphrag_model),
        }
        # Stats
        rows = results["D_global"]["rows"]
        if rows:
            total_in = sum(r["tokens_input"] for r in rows)
            total_out = sum(r["tokens_output"] for r in rows)
            avg_in = total_in / len(rows)
            avg_out = total_out / len(rows)
            print(f"\n  D total tokens: in={total_in}, out={total_out}, "
                  f"avg/query={avg_in+avg_out:.0f}", flush=True)
            # gpt-4o-mini pricing: $0.15/M input, $0.60/M output
            cost = total_in * 0.15 / 1_000_000 + total_out * 0.60 / 1_000_000
            print(f"  D cost estimate: ${cost:.3f}", flush=True)

    out_path = out_dir / f"global_{args.split}_v1.json"
    merged: dict = {}
    if out_path.exists():
        try:
            existing = json.loads(out_path.read_text())
            if isinstance(existing, dict):
                merged.update(existing)
        except Exception:
            pass
    merged.update(results)
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False))
    n_variants = sum(1 for v in merged.values() if isinstance(v, dict) and "rows" in v)
    print(f"\nResultados: {out_path} (variants in file: {n_variants})")


if __name__ == "__main__":
    main()
