"""Smoke test A1/B for a dataset release.

This is intentionally small and cheap. It builds a deterministic local query
sample from Layer 2 triples, runs:

  A1 = BM25 + Vector
  B  = BM25 + Vector + KG entity-to-chunks channel

and judges AR/CR/G with a configurable OpenAI judge model.

The smoke index uses a bounded chunk pool containing the gold chunks, KG-linked
chunks for the sampled entities, and deterministic filler chunks. It validates
the pipeline without paying the full cost of indexing/evaluating the release.
Do not report smoke metrics as final benchmark results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from src.dataset import LegalKGLoader
from src.evaluation.lqrag_judge import LQRAGJudge
from src.rag.entity_seed_resolver import EntitySeedResolver
from src.rag.graph_augmented_retriever import GraphAugmentedRetriever
from src.rag.local_engines import KGEntityToChunksRetriever
from src.rag.lqrag_pipeline import LQRAGConfig, build_query_engine, build_shared_components
from src.rag.response_cleaner import clean_response


RELATION_PRIORITY = [
    "REFERENCES_STATUTE",
    "CITES",
    "HAS_ELEMENT",
    "ESTABLISHED_BY",
    "APPLIES_WHEN",
    "INTERPRETS",
    "DEFINES",
]


def resolve_project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else config.PROJECT_ROOT / p


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().strip().split("\n") if l]


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def configure_huggingface_token() -> None:
    """Expose the .env HF token using the names expected by HF libraries."""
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


def stable_key(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def strip_chunk_prefix(value: str) -> str:
    return value[len("chunk:"):] if value.startswith("chunk:") else value


def model_cache_key(model_name: str) -> str:
    safe = "".join(ch if ch.isalnum() else "_" for ch in model_name.lower()).strip("_")
    digest = hashlib.sha1(model_name.encode("utf-8")).hexdigest()[:8]
    return f"{safe[:48]}_{digest}"


def query_for_triple(triple: dict) -> str:
    relation = triple["relation"]
    obj = triple["object"]
    subj = triple["subject"]
    if relation == "REFERENCES_STATUTE":
        return f"What does the source material say about {obj}?"
    if relation == "CITES":
        return f"What does the source material say about {obj}?"
    if relation == "HAS_ELEMENT":
        return f"What element is associated with {subj}?"
    if relation == "ESTABLISHED_BY":
        return f"What legal principle or doctrine is associated with {obj}?"
    if relation == "APPLIES_WHEN":
        return f"When does {subj} apply?"
    if relation == "INTERPRETS":
        return f"What does {subj} interpret?"
    return f"What does the source material say about {obj}?"


def build_smoke_queries(release_dir: Path, limit: int, seed: int) -> list[dict]:
    triples = load_jsonl(release_dir / "layer2_clean" / "clean_triples.jsonl")
    chunks_by_id = {
        c["chunk_id"]: c
        for c in load_jsonl(release_dir / "layer1_raw" / "chunks.jsonl")
    }

    selected: list[dict] = []
    seen_chunks: set[str] = set()
    for relation in RELATION_PRIORITY:
        candidates = [
            t for t in triples
            if t.get("relation") == relation
            and t.get("object_type") != "DocChunk"
            and t.get("source_chunk_ids")
        ]
        candidates.sort(
            key=lambda t: stable_key(
                f"{t['subject_canonical']}|{t['relation']}|{t['object_canonical']}",
                seed,
            )
        )
        for t in candidates:
            gold_chunk_id = strip_chunk_prefix(t["source_chunk_ids"][0])
            if gold_chunk_id not in chunks_by_id or gold_chunk_id in seen_chunks:
                continue
            seen_chunks.add(gold_chunk_id)
            selected.append({
                "query_id": f"v2_smoke_{len(selected)+1:03d}",
                "query": query_for_triple(t),
                "gold_chunk_id": gold_chunk_id,
                "gold_answer_entity": t["object"],
                "gold_answer_type": t["object_type"],
                "relation_type": t["relation"],
                "source_triple": {
                    "subject": t["subject"],
                    "subject_type": t["subject_type"],
                    "relation": t["relation"],
                    "object": t["object"],
                    "object_type": t["object_type"],
                    "source_chunk_ids": t["source_chunk_ids"][:5],
                },
                "query_type": "local_smoke",
                "kg_version": release_dir.name,
            })
            if len(selected) >= limit:
                return selected
    return selected


def build_smoke_nodes(
    loader: LegalKGLoader,
    queries: list[dict],
    candidate_chunks: int,
    seed: int,
) -> list[TextNode]:
    chunk_ids: set[str] = {q["gold_chunk_id"] for q in queries}
    for q in queries:
        entity_id = f"{q['gold_answer_type']}:{q['gold_answer_entity']}"
        chunk_ids.update(loader.entity_to_chunks.get(entity_id, [])[:200])

    all_chunk_ids = list(loader.chunks_by_id)
    all_chunk_ids.sort(key=lambda cid: stable_key(cid, seed))
    for cid in all_chunk_ids:
        chunk_ids.add(cid)
        if len(chunk_ids) >= candidate_chunks:
            break

    nodes = []
    for cid in sorted(chunk_ids):
        chunk = loader.chunks_by_id.get(cid)
        if not chunk:
            continue
        nodes.append(TextNode(
            text=chunk["text"],
            id_=cid,
            metadata={
                "chunk_id": cid,
                "doc_name": chunk.get("doc_name", ""),
                "source": "chunk",
            },
        ))
    return nodes


def build_local_channels(nodes: list[TextNode], top_k: int, vector_cache_dir: Path):
    print(f"[setup] smoke nodes: {len(nodes)}", flush=True)
    print("[setup] BM25...", flush=True)
    bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=top_k)

    print("[setup] Vector...", flush=True)
    if vector_cache_dir.exists():
        storage_ctx = StorageContext.from_defaults(persist_dir=str(vector_cache_dir))
        vector_index = load_index_from_storage(storage_ctx)
    else:
        vector_index = VectorStoreIndex(nodes=nodes, show_progress=True)
        vector_cache_dir.mkdir(parents=True, exist_ok=True)
        vector_index.storage_context.persist(persist_dir=str(vector_cache_dir))
    vector = vector_index.as_retriever(similarity_top_k=top_k)
    return bm25, vector


def run_query(qe, query: str, judge: LQRAGJudge, generator_model: str) -> dict:
    t0 = time.time()
    response = qe.query(query)
    raw_response = str(response)
    gen_time = time.time() - t0
    cleaned_response, was_cleaned = clean_response(raw_response)

    chunks_text = []
    context_chunks = []
    for rank, node_score in enumerate(response.source_nodes[:3], start=1):
        text = node_score.node.text
        meta = node_score.node.metadata or {}
        chunks_text.append(text)
        context_chunks.append({
            "rank": rank,
            "chunk_id": meta.get("chunk_id") or getattr(node_score.node, "node_id", None),
            "doc_name": meta.get("doc_name"),
            "source": meta.get("source", "chunk"),
            "score": float(node_score.score) if node_score.score is not None else None,
            "text": text,
        })

    t1 = time.time()
    ar, _ = judge.answer_relevance(query, cleaned_response)
    cr, _ = judge.context_relevance_chunks(query, chunks_text)
    grounded, _ = judge.groundedness(cleaned_response, chunks_text)
    judge_time = time.time() - t1

    return {
        "query": query,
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


def evaluate_config(name: str, qe, queries: list[dict], judge: LQRAGJudge,
                    generator_model: str) -> dict:
    print(f"\n[{name}] {len(queries)} queries", flush=True)
    rows = []
    failures = []
    t0 = time.time()
    for i, q in enumerate(queries, 1):
        try:
            row = run_query(qe, q["query"], judge, generator_model)
            row.update({
                "query_id": q["query_id"],
                "relation_type": q["relation_type"],
                "gold_chunk_id": q["gold_chunk_id"],
                "hit_gold_top3": any(
                    c["chunk_id"] == q["gold_chunk_id"]
                    for c in row["context_chunks"]
                ),
            })
            rows.append(row)
            print(
                f"[{name}] {i}/{len(queries)} "
                f"AR={row['AR']:.2f} CR={row['CR']:.2f} G={row['G']:.2f} "
                f"hit@3={row['hit_gold_top3']} "
                f"gen={row['gen_time_s']:.1f}s judge={row['judge_time_s']:.1f}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            failures.append({"query_id": q["query_id"], "error": str(exc)})
            print(f"[{name}] {i}/{len(queries)} FAIL: {type(exc).__name__}: {exc}", flush=True)

    n_ok = len(rows)
    avg = {
        metric: sum(r[metric] for r in rows) / n_ok if n_ok else None
        for metric in ("AR", "CR", "G")
    }
    return {
        "name": name,
        "n": len(queries),
        "n_ok": n_ok,
        "n_failures": len(failures),
        "elapsed_s": time.time() - t0,
        "avg": avg,
        "hit_gold_top3": sum(1 for r in rows if r["hit_gold_top3"]) / n_ok if n_ok else None,
        "rows": rows,
        "failures": failures,
    }


def main() -> int:
    configure_huggingface_token()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", default="data/releases/legal_kg_v2_phase1")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--candidate-chunks", type=int, default=3000)
    parser.add_argument("--retriever-top-k", type=int, default=15)
    parser.add_argument("--fusion-top-n", type=int, default=20)
    parser.add_argument("--embed-model", default="wahid028/GIST-Law-Embed")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-large")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--generator-model", default="wahid028/llama-3-merged-linear")
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vector-cache", default=None)
    parser.add_argument(
        "--output",
        default="results/graphrag_comparison/dataset_v2_phase1/a1_b_smoke.json",
    )
    args = parser.parse_args()

    release_dir = resolve_project_path(args.release_dir)
    output = resolve_project_path(args.output)
    vector_cache = (
        resolve_project_path(args.vector_cache)
        if args.vector_cache
        else config.PROCESSED_DIR / (
            f"vector_index_{release_dir.name}_smoke_"
            f"{model_cache_key(args.embed_model)}_"
            f"{args.candidate_chunks}_{args.limit}_{args.seed}"
        )
    )

    queries = build_smoke_queries(release_dir, limit=args.limit, seed=args.seed)
    if not queries:
        raise RuntimeError("No smoke queries could be built from Layer 2 triples.")
    print(f"[setup] release: {release_dir}", flush=True)
    print(f"[setup] smoke queries: {len(queries)}", flush=True)

    loader = LegalKGLoader(release_dir=release_dir)
    resolver = EntitySeedResolver(loader)
    nodes = build_smoke_nodes(loader, queries, args.candidate_chunks, args.seed)

    cfg = LQRAGConfig(
        embed_model=args.embed_model,
        llm_model=args.generator_model,
        reranker_model=args.reranker_model,
        llm_max_new_tokens=args.max_new_tokens,
        retriever_top_k=args.retriever_top_k,
        fusion_top_n=args.fusion_top_n,
    )
    components = build_shared_components(cfg)
    bm25, vector = build_local_channels(nodes, args.retriever_top_k, vector_cache)
    kg = KGEntityToChunksRetriever(loader, resolver, similarity_top_k=args.retriever_top_k)
    judge = LQRAGJudge(model=args.judge_model)

    configs = {
        "A1_bm25_vector": GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector},
            top_n=args.fusion_top_n,
        ),
        "B_plus_kg": GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "kg": kg},
            top_n=args.fusion_top_n,
        ),
    }

    results = {
        "release_dir": str(release_dir),
        "smoke_only": True,
        "queries": queries,
        "config": {
            "candidate_chunks": args.candidate_chunks,
            "embed_model": args.embed_model,
            "reranker_model": args.reranker_model,
            "judge_model": args.judge_model,
            "generator_model": args.generator_model,
            "max_new_tokens": args.max_new_tokens,
            "retriever_top_k": args.retriever_top_k,
            "fusion_top_n": args.fusion_top_n,
            "seed": args.seed,
            "vector_cache": str(vector_cache),
        },
        "variants": {},
    }

    for name, retriever in configs.items():
        qe = build_query_engine(retriever, components.llm, components.reranker)
        results["variants"][name] = evaluate_config(
            name,
            qe,
            queries,
            judge,
            generator_model=args.generator_model,
        )

    write_json(output, results)
    print(f"\n[done] results: {output}", flush=True)
    for name, res in results["variants"].items():
        avg = res["avg"]
        print(
            f"{name}: n_ok={res['n_ok']} "
            f"AR={avg['AR']:.3f} CR={avg['CR']:.3f} G={avg['G']:.3f} "
            f"hit@3={res['hit_gold_top3']:.3f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
