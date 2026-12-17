"""Run the v2 local A1/B benchmark.

Variants:
  A1 = BM25 + Vector
  B  = BM25 + Vector + KG entity-to-chunks channel

This script is scoped to the dataset paper benchmark. It intentionally omits
C/V5/V6 so the dataset evaluation remains a clean retrieval baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import QueryBundle, TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from src.dataset import LegalKGLoader
from src.evaluation.lqrag_judge import LQRAGJudge
from src.rag.entity_seed_resolver import EntitySeedResolver
from src.rag.graph_augmented_retriever import GraphAugmentedRetriever
from src.rag.local_engines import KGEntityToChunksRetriever
from src.rag.lqrag_pipeline import LQRAGConfig, build_query_engine, build_shared_components
from src.rag.response_cleaner import clean_response


def resolve_project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else config.PROJECT_ROOT / p


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def configure_huggingface_token() -> None:
    token = (
        os.getenv("HF_TOKEN")
        or os.getenv("HUGGING_FACE_HUB_TOKEN")
        or getattr(config, "HF_TOKEN", "")
        or os.getenv("HUGGING_FACE_API_KEY", "")
    )
    if not token:
        return
    os.environ.setdefault("HF_TOKEN", token)
    os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", token)
    os.environ.setdefault("HUGGINGFACEHUB_API_TOKEN", token)


def model_cache_key(model_name: str) -> str:
    safe = "".join(ch if ch.isalnum() else "_" for ch in model_name.lower()).strip("_")
    digest = hashlib.sha1(model_name.encode("utf-8")).hexdigest()[:8]
    return f"{safe[:48]}_{digest}"


def load_gold_queries(
    release: Path,
    split: str,
    limit: int | None,
    benchmark: str,
) -> list[dict[str, Any]]:
    path = release / "layer5_benchmarks" / "splits" / benchmark / f"{split}_queries.jsonl"
    gold = load_jsonl(path)
    return gold[:limit] if limit else gold


def build_local_channels(chunks_path: Path, top_k: int, vector_cache_dir: Path):
    print(f"[setup] Loading chunks: {chunks_path}", flush=True)
    chunks = load_jsonl(chunks_path)
    nodes = [
        TextNode(
            text=c["text"],
            id_=c["chunk_id"],
            metadata={
                "chunk_id": c["chunk_id"],
                "doc_name": c.get("doc_name", ""),
                "source": "chunk",
            },
        )
        for c in chunks
    ]
    print(f"[setup]   chunks: {len(nodes)}", flush=True)

    print("[setup] BM25...", flush=True)
    t0 = time.time()
    bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=top_k)
    print(f"[setup]   BM25 ready in {time.time() - t0:.1f}s", flush=True)

    print("[setup] Vector...", flush=True)
    t0 = time.time()
    if vector_cache_dir.exists():
        print(f"[setup]   loading vector cache: {vector_cache_dir}", flush=True)
        storage_ctx = StorageContext.from_defaults(persist_dir=str(vector_cache_dir))
        vector_index = load_index_from_storage(storage_ctx)
    else:
        print(f"[setup]   building vector cache: {vector_cache_dir}", flush=True)
        vector_index = VectorStoreIndex(nodes=nodes, show_progress=True)
        vector_cache_dir.mkdir(parents=True, exist_ok=True)
        vector_index.storage_context.persist(persist_dir=str(vector_cache_dir))
    vector = vector_index.as_retriever(similarity_top_k=top_k)
    print(f"[setup]   Vector ready in {time.time() - t0:.1f}s", flush=True)
    return bm25, vector


def extract_context_chunks(response, max_chunks: int) -> list[dict[str, Any]]:
    context = []
    for rank, node_score in enumerate(response.source_nodes[:max_chunks], start=1):
        node = node_score.node
        meta = node.metadata or {}
        score = node_score.score
        context.append({
            "rank": rank,
            "chunk_id": meta.get("chunk_id") or getattr(node, "node_id", None),
            "doc_name": meta.get("doc_name"),
            "source": meta.get("source", "chunk"),
            "score": float(score) if score is not None else None,
            "fusion_channels": meta.get("fusion_channels", []),
            "fusion_ranks": meta.get("fusion_ranks", {}),
            "text": node.text,
        })
    return context


def gold_metrics(context_chunks: list[dict[str, Any]], gold_chunk_id: str) -> dict[str, Any]:
    for c in context_chunks:
        if c["chunk_id"] == gold_chunk_id:
            rank = c["rank"]
            return {
                "hit_gold_top3": True,
                "gold_rank_top3": rank,
                "mrr_top3": 1.0 / rank,
            }
    return {"hit_gold_top3": False, "gold_rank_top3": None, "mrr_top3": 0.0}


def measure_retrieval_stages(qe, query: str) -> dict[str, Any]:
    try:
        t0 = time.time()
        retr_nodes = qe.retriever.retrieve(query)
        retrieval_time = time.time() - t0

        t1 = time.time()
        bundle = QueryBundle(query_str=query)
        post_nodes = retr_nodes
        for pp in qe._node_postprocessors:
            post_nodes = pp.postprocess_nodes(post_nodes, query_bundle=bundle)
        rerank_time = time.time() - t1
        return {
            "retrieval_time_s": retrieval_time,
            "rerank_time_s": rerank_time,
            "pre_rerank_n": len(retr_nodes),
            "post_rerank_n": len(post_nodes),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "retrieval_time_s": None,
            "rerank_time_s": None,
            "pre_rerank_n": None,
            "post_rerank_n": None,
            "stage_timing_error": f"{type(exc).__name__}: {exc}",
        }


def run_query(qe, gq: dict[str, Any], judge: LQRAGJudge, generator_model: str,
              capture_chunks_max: int, measure_stages: bool) -> dict[str, Any]:
    stage_metrics = measure_retrieval_stages(qe, gq["query"]) if measure_stages else {}

    t0 = time.time()
    response = qe.query(gq["query"])
    gen_time = time.time() - t0
    raw_response = str(response)
    cleaned_response, was_cleaned = clean_response(raw_response)

    context_chunks = extract_context_chunks(response, max_chunks=capture_chunks_max)
    chunks_text = [c["text"] for c in context_chunks]

    t1 = time.time()
    ar, _ = judge.answer_relevance(gq["query"], cleaned_response)
    cr, _ = judge.context_relevance_chunks(gq["query"], chunks_text)
    grounded, _ = judge.groundedness(cleaned_response, chunks_text)
    judge_time = time.time() - t1

    row = {
        "query_id": gq["query_id"],
        "query": gq["query"],
        "query_type": gq.get("query_type", "local"),
        "relation_type": gq.get("relation_type"),
        "gold_chunk_id": gq.get("gold_chunk_id"),
        "gold_answer_entity": gq.get("gold_answer_entity"),
        "gold_answer_type": gq.get("gold_answer_type"),
        "source_doc": gq.get("source_doc"),
        "source_corpus_role": gq.get("source_corpus_role"),
        "source_jurisdiction": gq.get("source_jurisdiction"),
        "response": cleaned_response,
        "raw_response": raw_response,
        "was_cleaned": was_cleaned,
        "generator_model": generator_model,
        "judge_model": judge.model,
        "context_chunks": context_chunks,
        "n_chunks": len(context_chunks),
        "AR": ar,
        "CR": cr,
        "G": grounded,
        "gen_time_s": gen_time,
        "judge_time_s": judge_time,
    }
    row.update(gold_metrics(context_chunks, gq["gold_chunk_id"]))
    row.update(stage_metrics)
    return row


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "AR": None, "CR": None, "G": None,
            "HR@3": None, "MRR@3": None,
            "gen_time_s": None, "judge_time_s": None,
            "retrieval_time_s": None, "rerank_time_s": None,
        }

    def mean(key: str) -> float | None:
        vals = [r[key] for r in rows if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else None

    return {
        "AR": mean("AR"),
        "CR": mean("CR"),
        "G": mean("G"),
        "HR@3": sum(1 for r in rows if r.get("hit_gold_top3")) / len(rows),
        "MRR@3": mean("mrr_top3"),
        "gen_time_s": mean("gen_time_s"),
        "judge_time_s": mean("judge_time_s"),
        "retrieval_time_s": mean("retrieval_time_s"),
        "rerank_time_s": mean("rerank_time_s"),
    }


def aggregate_by(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key, ""))].append(row)
    return {
        group_key: {"n": len(group_rows), **aggregate(group_rows)}
        for group_key, group_rows in sorted(groups.items())
    }


def evaluate_variant(
    name: str,
    qe,
    gold: list[dict[str, Any]],
    judge: LQRAGJudge,
    generator_model: str,
    capture_chunks_max: int,
    measure_stages: bool,
    checkpoint_path: Path,
) -> dict[str, Any]:
    print(f"\n[{name}] {len(gold)} queries", flush=True)
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    existing: dict[str, Any] = {}
    if checkpoint_path.exists():
        existing = json.loads(checkpoint_path.read_text())
        variant = existing.get("variants", {}).get(name, {})
        rows = list(variant.get("rows", []))
        failures = list(variant.get("failures", []))

    done_ids = {r["query_id"] for r in rows}
    t0 = time.time()
    for i, gq in enumerate(gold, 1):
        if gq["query_id"] in done_ids:
            continue
        try:
            row = run_query(
                qe=qe,
                gq=gq,
                judge=judge,
                generator_model=generator_model,
                capture_chunks_max=capture_chunks_max,
                measure_stages=measure_stages,
            )
            rows.append(row)
            avg = aggregate(rows)
            print(
                f"[{name}] {i}/{len(gold)} "
                f"AR={avg['AR']:.3f} CR={avg['CR']:.3f} G={avg['G']:.3f} "
                f"HR@3={avg['HR@3']:.3f} MRR@3={avg['MRR@3']:.3f}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            failures.append({"query_id": gq["query_id"], "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{name}] {i}/{len(gold)} FAIL {type(exc).__name__}: {exc}", flush=True)

        partial = {
            "name": name,
            "n": len(gold),
            "n_ok": len(rows),
            "n_failures": len(failures),
            "elapsed_s": time.time() - t0,
            "avg": aggregate(rows),
            "per_relation": aggregate_by(rows, "relation_type"),
            "per_source_doc": aggregate_by(rows, "source_doc"),
            "rows": rows,
            "failures": failures,
        }
        save_variant_checkpoint(checkpoint_path, name, partial)

    result = {
        "name": name,
        "n": len(gold),
        "n_ok": len(rows),
        "n_failures": len(failures),
        "elapsed_s": time.time() - t0,
        "avg": aggregate(rows),
        "per_relation": aggregate_by(rows, "relation_type"),
        "per_source_doc": aggregate_by(rows, "source_doc"),
        "rows": rows,
        "failures": failures,
    }
    save_variant_checkpoint(checkpoint_path, name, result)
    return result


def save_variant_checkpoint(path: Path, name: str, result: dict[str, Any]) -> None:
    data: dict[str, Any] = {}
    if path.exists():
        data = json.loads(path.read_text())
    data.setdefault("variants", {})
    data["variants"][name] = result
    write_json(path, data)


def print_summary(results: dict[str, dict[str, Any]]) -> None:
    print("\n" + "=" * 86)
    print("Dataset v2 local A1/B")
    print("=" * 86)
    print(f"{'Variant':<18} {'n_ok':>5} {'AR':>7} {'CR':>7} {'G':>7} {'HR@3':>7} {'MRR@3':>7}")
    print("-" * 86)
    for name, result in results.items():
        avg = result["avg"]
        print(
            f"{name:<18} {result['n_ok']:>5} "
            f"{avg['AR']:>7.3f} {avg['CR']:>7.3f} {avg['G']:>7.3f} "
            f"{avg['HR@3']:>7.3f} {avg['MRR@3']:>7.3f}"
        )
    if "A1_bm25_vector" in results and "B_plus_kg" in results:
        a1 = results["A1_bm25_vector"]["avg"]
        b = results["B_plus_kg"]["avg"]
        print("-" * 86)
        print(
            "Delta B-A1: "
            + " ".join(
                f"{k}:{b[k] - a1[k]:+.3f}"
                for k in ("AR", "CR", "G", "HR@3", "MRR@3")
            )
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", default="data/releases/legal_kg_v2_phase1")
    parser.add_argument("--benchmark", default="local")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--variants", nargs="+", default=["A1", "B"], choices=["A1", "B"])
    parser.add_argument("--retriever-top-k", type=int, default=15)
    parser.add_argument("--fusion-top-n", type=int, default=20)
    parser.add_argument("--reranker-top-n", type=int, default=3)
    parser.add_argument("--capture-chunks-max", type=int, default=3)
    parser.add_argument("--embed-model", default="wahid028/GIST-Law-Embed")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-large")
    parser.add_argument("--generator-model", default="gpt-4o-mini")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--measure-stages", action="store_true")
    parser.add_argument("--vector-cache", default=None)
    parser.add_argument(
        "--output-dir",
        default="results/graphrag_comparison/dataset_v2_phase1",
    )
    return parser.parse_args()


def main() -> int:
    configure_huggingface_token()
    args = parse_args()
    release = resolve_project_path(args.release_dir)
    out_dir = resolve_project_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gold = load_gold_queries(
        release,
        split=args.split,
        limit=args.limit,
        benchmark=args.benchmark,
    )
    output_path = out_dir / f"{args.benchmark}_{args.split}_a1_b.json"

    vector_cache = (
        resolve_project_path(args.vector_cache)
        if args.vector_cache
        else config.PROCESSED_DIR / (
            f"vector_index_{release.name}_"
            f"{model_cache_key(args.embed_model)}"
        )
    )

    print(f"[setup] release: {release}", flush=True)
    print(f"[setup] benchmark: {args.benchmark}", flush=True)
    print(f"[setup] split: {args.split} ({len(gold)} queries)", flush=True)
    print(f"[setup] output: {output_path}", flush=True)

    loader = LegalKGLoader(release_dir=release)
    resolver = EntitySeedResolver(loader)

    cfg = LQRAGConfig(
        embed_model=args.embed_model,
        llm_model=args.generator_model,
        reranker_model=args.reranker_model,
        reranker_top_n=args.reranker_top_n,
        retriever_top_k=args.retriever_top_k,
        fusion_top_n=args.fusion_top_n,
        llm_max_new_tokens=args.max_new_tokens,
    )
    components = build_shared_components(cfg)

    bm25, vector = build_local_channels(
        release / "layer1_raw" / "chunks.jsonl",
        top_k=args.retriever_top_k,
        vector_cache_dir=vector_cache,
    )
    kg = KGEntityToChunksRetriever(loader, resolver, similarity_top_k=args.retriever_top_k)
    judge = LQRAGJudge(model=args.judge_model)

    run_config = {
        "release_dir": str(release),
        "benchmark": args.benchmark,
        "split": args.split,
        "n_queries": len(gold),
        "variants_requested": args.variants,
        "embed_model": args.embed_model,
        "reranker_model": args.reranker_model,
        "generator_model": args.generator_model,
        "judge_model": args.judge_model,
        "retriever_top_k": args.retriever_top_k,
        "fusion_top_n": args.fusion_top_n,
        "reranker_top_n": args.reranker_top_n,
        "capture_chunks_max": args.capture_chunks_max,
        "max_new_tokens": args.max_new_tokens,
        "measure_stages": args.measure_stages,
        "vector_cache": str(vector_cache),
    }
    if output_path.exists():
        data = json.loads(output_path.read_text())
    else:
        data = {}
    data["config"] = run_config
    data.setdefault("queries", gold)
    data.setdefault("variants", {})
    write_json(output_path, data)

    specs = {}
    if "A1" in args.variants:
        specs["A1_bm25_vector"] = GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector},
            top_n=args.fusion_top_n,
        )
    if "B" in args.variants:
        specs["B_plus_kg"] = GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "kg": kg},
            top_n=args.fusion_top_n,
        )

    results = {}
    for name, retriever in specs.items():
        qe = build_query_engine(retriever, components.llm, components.reranker)
        results[name] = evaluate_variant(
            name=name,
            qe=qe,
            gold=gold,
            judge=judge,
            generator_model=args.generator_model,
            capture_chunks_max=args.capture_chunks_max,
            measure_stages=args.measure_stages,
            checkpoint_path=output_path,
        )

    final = json.loads(output_path.read_text())
    final["config"] = run_config
    final["queries"] = gold
    final["variants"].update(results)
    write_json(output_path, final)
    print_summary(final["variants"])
    print(f"\n[done] {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
