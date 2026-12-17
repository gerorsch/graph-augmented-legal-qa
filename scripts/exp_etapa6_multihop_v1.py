"""
Etapa 6: avalia A1, B, C e V5 nas multi-hop queries (split dev/test).

Métricas extras (além de AR/CR/G):
- path_recall: fração das duas triples do gold_path tocadas pelo retrieval
- entity_recall: fração das entidades do gold_path mencionadas
- relation_recall: fração das relações cobertas

Reusa a infra do exp_etapa6_local_v1.py.

Uso:
    python scripts/exp_etapa6_multihop_v1.py --split dev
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
from llama_index.core.schema import QueryBundle, TextNode
from llama_index.core.retrievers import BaseRetriever

from src.dataset import LegalKGLoader
from src.evaluation.lqrag_judge import LQRAGJudge
from src.rag.entity_seed_resolver import EntitySeedResolver
from src.rag.graph_augmented_retriever import GraphAugmentedRetriever
from src.rag.local_engines import KGEntityToChunksRetriever
from src.rag.prose_fact_enriched_retriever import (
    ProseFactEnrichedChunkRetriever,
    TwoSectionGraphContextPostprocessor,
)
from src.rag.kg2rag_expanded_retriever import KG2RAGExpandedRetriever
from src.rag.prose_fact_context import ProseFactContext
from src.rag.lqrag_pipeline import (
    LQRAGConfig, build_query_engine, build_shared_components,
)
# Reuse helpers
from scripts.exp_etapa6_local_v1 import (
    build_local_channels,
    run_query_with_judge,
    ProseFactsRetriever,
    _clear_cuda_cache,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


_RELATION_TOKEN_RE = __import__("re").compile(r"\w+")


def compute_recall_metrics_from_chunks(
    chunk_ids: list,
    chunk_texts: list,
    gold_path: list,
) -> dict:
    """Path/entity/relation recall, computed from already-captured chunks.

    Inputs come from the row's `context_chunks` (or equivalent), produced
    once by `run_query_with_judge`. The previous code re-called
    `qe.query()` here, which (a) doubled LLM cost and (b) under
    `do_sample=True` produced inconsistent state with the judged response.
    With B2 + B1 in place, recall is computed from exactly the chunks the
    judge saw.
    """
    # Gold path: list of two triples
    gold_chunk_ids = set()
    gold_entities = set()
    gold_relations = set()
    for t in gold_path:
        for cid in t.get("source_chunk_ids", []):
            gold_chunk_ids.add(cid)
        gold_entities.add(t["subject"].lower())
        gold_entities.add(t["object"].lower())
        gold_relations.add(t["relation"])

    # Path recall: how many gold chunks are in retrieved
    retrieved_chunk_set = set(chunk_ids)
    path_recall = (
        len(retrieved_chunk_set & gold_chunk_ids) / max(len(gold_chunk_ids), 1)
    )

    # Entity recall: lowercase substring match in chunk text
    chunk_text_combined = " ".join(t.lower() for t in chunk_texts)
    entity_recall = sum(1 for e in gold_entities if e in chunk_text_combined) / max(
        len(gold_entities), 1
    )

    # Relation recall (M2 fix): tokenize the relation name (CITES → "cites";
    # REFERENCES_STATUTE → "references", "statute") and require ALL tokens
    # to appear as separate words in the chunk. This avoids false matches
    # from substrings ("conflict" matching "conflicts_with") and false
    # negatives from underscore variants. Still a proxy — path_recall is
    # the chunk-id-based ground truth.
    chunk_words = set(_RELATION_TOKEN_RE.findall(chunk_text_combined))
    matched_relations = 0
    for relation in gold_relations:
        tokens = [t.lower() for t in _RELATION_TOKEN_RE.findall(relation) if t]
        if not tokens:
            continue
        if all(tok in chunk_words for tok in tokens):
            matched_relations += 1
    relation_recall = matched_relations / max(len(gold_relations), 1)

    return {
        "path_recall": path_recall,
        "entity_recall": entity_recall,
        "relation_recall": relation_recall,
    }


def compute_recall_metrics(response, gold_path: list,
                            captured_chunks_max: int = 3) -> dict:
    """Backward-compatible wrapper that extracts chunks from a Response."""
    chunk_ids = []
    chunk_texts = []
    for n in response.source_nodes[:captured_chunks_max]:
        meta = n.node.metadata or {}
        if meta.get("v5_text_chunk_ids"):
            chunk_ids.extend(meta["v5_text_chunk_ids"])
        else:
            chunk_ids.append(n.node.id_)
        chunk_texts.append(n.node.text)
    return compute_recall_metrics_from_chunks(chunk_ids, chunk_texts, gold_path)


def evaluate_multi_hop(qe, judge: LQRAGJudge, gold: list, name: str,
                        generator_model: str = "unknown",
                        cuda_cache_clear_every: int = 10,
                        measure_stages: bool = False) -> dict:
    print(f"\n[{name}] {len(gold)} multi-hop queries…", flush=True)
    rows = []
    failures = []
    t0 = time.time()
    for i, gq in enumerate(gold, 1):
        try:
            row = run_query_with_judge(qe, gq["query"], judge,
                                        generator_model=generator_model,
                                        measure_stages=measure_stages)
            row["query_id"] = gq["query_id"]
            row["path_pattern"] = gq.get("path_pattern", "?")
            if cuda_cache_clear_every > 0 and i % cuda_cache_clear_every == 0:
                _clear_cuda_cache()
            # B2 fix: compute recall metrics from chunks already captured by
            # run_query_with_judge instead of issuing a second qe.query().
            # The new metrics see exactly what the judge saw.
            chunk_ids: list = []
            chunk_texts: list = []
            for c in row.get("context_chunks", []):
                if c.get("v5_text_chunk_ids"):
                    chunk_ids.extend(c["v5_text_chunk_ids"])
                elif c.get("chunk_id"):
                    chunk_ids.append(c["chunk_id"])
                chunk_texts.append(c.get("text", ""))
            recalls = compute_recall_metrics_from_chunks(
                chunk_ids, chunk_texts, gq.get("gold_path", []),
            )
            row.update(recalls)
            rows.append(row)
            if i == 1 or i % 3 == 0 or i == len(gold):
                ar = sum(r["AR"] for r in rows) / len(rows)
                pr = sum(r["path_recall"] for r in rows) / len(rows)
                er = sum(r["entity_recall"] for r in rows) / len(rows)
                print(f"[{name}]   {i}/{len(gold)} ({time.time()-t0:.0f}s) "
                      f"AR={ar:.2f} path_rec={pr:.2f} ent_rec={er:.2f}", flush=True)
        except Exception as e:
            import traceback
            failures.append({"query_id": gq["query_id"], "error": str(e)[:200]})
            print(f"[{name}]   q{i} FAIL: {e}", flush=True)

    elapsed = time.time() - t0
    n_ok = len(rows)
    avg = {
        "AR": sum(r["AR"] for r in rows) / n_ok if n_ok else float("nan"),
        "CR": sum(r["CR"] for r in rows) / n_ok if n_ok else float("nan"),
        "G": sum(r["G"] for r in rows) / n_ok if n_ok else float("nan"),
        "path_recall": sum(r["path_recall"] for r in rows) / n_ok if n_ok else float("nan"),
        "entity_recall": sum(r["entity_recall"] for r in rows) / n_ok if n_ok else float("nan"),
        "relation_recall": sum(r["relation_recall"] for r in rows) / n_ok if n_ok else float("nan"),
    }
    return {
        "name": name,
        "n": len(gold),
        "n_ok": n_ok,
        "n_failures": len(failures),
        "elapsed_s": elapsed,
        "avg": avg,
        "rows": rows,
        "failures": failures,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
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
                        help="Opt-in: record retrieval_time_s and "
                             "rerank_time_s separately. NOT used in "
                             "v5_deterministic_rerun.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    release = config.PROJECT_ROOT / "data" / "releases" / "legal_kg_v1"
    gold_path = (release / "layer5_benchmarks" / "splits" / "multi_hop"
                 / f"{args.split}_queries.jsonl")
    gold = [json.loads(l) for l in gold_path.read_text().strip().split("\n") if l]
    print(f"Multi-hop {args.split}: {len(gold)} queries", flush=True)

    print(f"[setup] LegalKGLoader…", flush=True)
    loader = LegalKGLoader()
    resolver = EntitySeedResolver(loader)
    prose_builder = ProseFactContext(loader)

    cfg = LQRAGConfig(
        retriever_top_k=args.retriever_top_k,
        fusion_top_n=args.fusion_top_n,
        llm_max_new_tokens=args.max_new_tokens,
    )
    components = build_shared_components(cfg)

    layer1_chunks = release / "layer1_raw" / "chunks.jsonl"
    bm25, vector = build_local_channels(layer1_chunks, args.retriever_top_k,
                                          Path(args.vector_cache))

    kg_channel = KGEntityToChunksRetriever(loader, resolver,
                                             similarity_top_k=args.retriever_top_k)

    judge = LQRAGJudge(model=args.judge_model)

    config_specs = {}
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
        b_v1 = GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "kg": kg_channel},
            top_n=args.fusion_top_n,
        )
        config_specs["C_plus_kg_prose_facts_v1"] = {
            "retriever": ProseFactsRetriever(
                base_retriever=b_v1, loader=loader, resolver=resolver,
                prose_builder=prose_builder,
            ),
            "postprocessors": [],
        }
    if "V5" in args.variants:
        b_v1 = GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "kg": kg_channel},
            top_n=args.fusion_top_n,
        )
        config_specs["V5_chunk_enriched_prose_facts"] = {
            "retriever": ProseFactEnrichedChunkRetriever(
                base_retriever=b_v1,
                loader=loader,
                resolver=resolver,
                prose_builder=prose_builder,
            ),
            "postprocessors": [TwoSectionGraphContextPostprocessor()],
        }
    if "V5_lite" in args.variants:
        b_v1_lite = GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "kg": kg_channel},
            top_n=args.fusion_top_n,
        )
        config_specs["V5_lite_chunk_enriched"] = {
            "retriever": ProseFactEnrichedChunkRetriever(
                base_retriever=b_v1_lite,
                loader=loader,
                resolver=resolver,
                prose_builder=prose_builder,
                add_missing_source_chunks=False,
            ),
            "postprocessors": [TwoSectionGraphContextPostprocessor()],
        }
    if "V6" in args.variants:
        # V6: KG2RAG-style graph-guided expansion (pre-registered in
        # v6_design.md). Same hyperparameters as the local script.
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

    results = {}
    for name, spec in config_specs.items():
        print(f"\n{'='*60}\n  CONFIG {name}\n{'='*60}", flush=True)
        qe = build_query_engine(
            spec["retriever"],
            components.llm,
            components.reranker,
            extra_node_postprocessors=spec["postprocessors"],
        )
        results[name] = evaluate_multi_hop(qe, judge, gold, name,
                                             generator_model=cfg.llm_model,
                                             measure_stages=args.measure_stages)

    # Tabela
    print(f"\n{'='*84}")
    print(f"ETAPA 6 v1 — multi-hop {args.split} — {len(gold)} queries")
    print(f"{'='*84}")
    print(f"{'Config':<28} {'AR':>6} {'CR':>6} {'G':>6} "
          f"{'path_rec':>9} {'ent_rec':>9} {'rel_rec':>9}")
    print("-" * 84)
    for name, r in results.items():
        a = r["avg"]
        print(f"{name:<28} {a['AR']:>6.3f} {a['CR']:>6.3f} {a['G']:>6.3f} "
              f"{a['path_recall']:>9.3f} {a['entity_recall']:>9.3f} "
              f"{a['relation_recall']:>9.3f}")
    print("-" * 84)

    if "A1_bm25_vector" in results:
        print(f"\nΔ sobre A1:")
        a1_avg = results["A1_bm25_vector"]["avg"]
        for name, r in results.items():
            if name == "A1_bm25_vector":
                continue
            r_avg = r["avg"]
            deltas = [
                f"{k}:{r_avg[k]-a1_avg[k]:+.3f}"
                for k in ("AR", "CR", "G", "path_recall", "entity_recall")
            ]
            print(f"  {name:<28}: {' '.join(deltas)}")

    out_path = out_dir / f"multihop_{args.split}_v1.json"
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
