"""
Ablação A/B/C — compara 3 configurações de retrieval sobre as gold queries.

Configurações:
    A — Baseline LQ-RAG:      BM25 + Vector
    B — + Graph (só chunks):  BM25 + Vector + Graph
    C — + Graph (com facts):  BM25 + Vector + Graph(+pseudo-chunk de facts)

Cada config é avaliada nas 200 gold queries sintéticas. Métricas:
    HR@k  — fração de queries onde gold_chunk está em top-k
    MRR   — 1 / rank do gold_chunk
    Graph-contrib — fração de top-K com chunk vindo do canal graph (B,C)

Uso:
    python scripts/ablation_abc.py
    python scripts/ablation_abc.py --top-k 1 5 10 20
    python scripts/ablation_abc.py --limit 50   # smoke test rápido
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import QueryBundle, TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever

from src.rag.graph_augmented_retriever import GraphAugmentedRetriever
from src.rag.graph_llamaindex import GraphLlamaIndexRetriever
from src.rag.graph_retriever import GraphRetriever
from src.rag.graph_store import GraphStore


class GraphNoFactsRetriever(BaseRetriever):
    """Filtra out o pseudo-chunk de facts (pra config B)."""

    def __init__(self, inner: GraphLlamaIndexRetriever):
        super().__init__()
        self._inner = inner

    def _retrieve(self, query_bundle):
        return [
            n for n in self._inner.retrieve(query_bundle)
            if n.node.metadata.get("source") != "graph_facts"
        ]


def build_channels(chunks_file: Path, triples_file: Path,
                   top_k: int, embed_model_name: str):
    print("[setup] Carregando chunks...")
    chunks = [json.loads(l) for l in chunks_file.read_text().strip().split("\n") if l]
    nodes = [
        TextNode(text=c["text"], id_=c["chunk_id"],
                 metadata={"doc_name": c["doc_name"]})
        for c in chunks
    ]

    print("[setup] Construindo BM25...")
    t0 = time.time()
    bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=top_k)
    print(f"  BM25: {time.time()-t0:.1f}s")

    print(f"[setup] Carregando embedding model ({embed_model_name})...")
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=f"sentence-transformers/{embed_model_name}"
    )
    print(f"[setup] Construindo vector index ({len(nodes)} chunks)...")
    t0 = time.time()
    vector_index = VectorStoreIndex(nodes=nodes, show_progress=False)
    print(f"  Vector index: {time.time()-t0:.1f}s")
    vector = vector_index.as_retriever(similarity_top_k=top_k)

    print("[setup] Construindo graph...")
    store = GraphStore(chunks_file, triples_file)
    graph_core = GraphRetriever(store, max_chunks=top_k * 2)
    graph_full = GraphLlamaIndexRetriever(graph_core, include_facts=True)
    graph_no_facts = GraphNoFactsRetriever(graph_full)
    return bm25, vector, graph_full, graph_no_facts


def evaluate(fusor, gold: list, k_values):
    hit_at = {k: 0 for k in k_values}
    mrr_sum = 0.0
    mrr_hits = 0
    empty = 0
    graph_contrib = 0
    per_relation = defaultdict(lambda: {"n": 0, **{f"hr@{k}": 0 for k in k_values}})

    for gq in gold:
        query_bundle = QueryBundle(query_str=gq["query"])
        result = fusor._retrieve(query_bundle)

        rel = gq["relation_type"]
        per_relation[rel]["n"] += 1

        if not result:
            empty += 1
            continue

        # Exclui graph_facts node do ranking HR (é pseudo-chunk, não um chunk real)
        real = [n for n in result
                if n.node.metadata.get("source") != "graph_facts"]

        ids = [n.node.id_ for n in real]
        if gq["gold_chunk_id"] in ids:
            rank = ids.index(gq["gold_chunk_id"]) + 1
            mrr_sum += 1.0 / rank
            mrr_hits += 1
            for k in k_values:
                if rank <= k:
                    hit_at[k] += 1
                    per_relation[rel][f"hr@{k}"] += 1

        # Graph-contrib: algum chunk (top-5) veio de canal graph?
        for n in real[:5]:
            channels = n.node.metadata.get("fusion_channels", [])
            if "graph" in channels:
                graph_contrib += 1
                break

    n = len(gold)
    return {
        "n": n,
        "empty": empty,
        **{f"hr@{k}": hit_at[k] / n for k in k_values},
        "mrr": mrr_sum / mrr_hits if mrr_hits else 0.0,
        "mrr_hits": mrr_hits,
        "graph_contrib_pct": graph_contrib / n,
        "per_relation": dict(per_relation),
    }


def main():
    parser = argparse.ArgumentParser()
    _V3 = config.PROJECT_ROOT / "data" / "releases" / "legal_kg_v3"
    parser.add_argument("--gold", default=str(_V3 / "layer5_benchmarks" / "gold_queries.jsonl"))
    parser.add_argument("--chunks-file", default=str(_V3 / "layer1_raw" / "chunks.jsonl"))
    parser.add_argument("--triples-file", default=str(_V3 / "layer1_raw" / "raw_triples.jsonl"))
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 5, 10, 20])
    parser.add_argument("--retriever-top-k", type=int, default=15,
                        help="top-K de cada canal antes da fusão")
    parser.add_argument("--fusion-top-n", type=int, default=20,
                        help="top-N final após RRF (deve ≥ max dos top-K testados)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limitar Nº de gold queries (pra smoke test)")
    parser.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--output",
                        default=str(config.PROCESSED_DIR / "ablation_abc_results.json"))
    args = parser.parse_args()

    gold = [json.loads(l) for l in Path(args.gold).read_text().strip().split("\n") if l]
    if args.limit:
        gold = gold[:args.limit]
    print(f"Gold queries: {len(gold)}")

    bm25, vector, graph_full, graph_nofacts = build_channels(
        Path(args.chunks_file), Path(args.triples_file),
        top_k=args.retriever_top_k, embed_model_name=args.embed_model,
    )

    configs = {
        "A (bm25 + vector)": GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector}, top_n=args.fusion_top_n,
        ),
        "B (+ graph)": GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "graph": graph_nofacts},
            top_n=args.fusion_top_n,
        ),
        "C (+ graph with facts)": GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "graph": graph_full},
            top_n=args.fusion_top_n,
        ),
    }

    results = {}
    for name, fusor in configs.items():
        print(f"\nAvaliando: {name}")
        t0 = time.time()
        res = evaluate(fusor, gold, k_values=tuple(args.top_k))
        res["latency_total_s"] = time.time() - t0
        res["latency_per_query_ms"] = 1000 * res["latency_total_s"] / len(gold)
        results[name] = res
        print(f"  concluído em {res['latency_total_s']:.1f}s")

    # Tabela comparativa
    print(f"\n{'='*80}")
    print(f"ABLAÇÃO A/B/C — {len(gold)} gold queries")
    print(f"{'='*80}")
    print(f"{'Config':<28} " + " ".join(f"HR@{k:<3}" for k in args.top_k)
          + f" {'MRR':>6}  {'graph%':>7}  {'ms/q':>6}")
    print("-" * 80)
    for name, r in results.items():
        row = f"{name:<28} " + " ".join(
            f"{r[f'hr@{k}']:>5.3f} " for k in args.top_k
        )
        row += f" {r['mrr']:>5.3f}  {r['graph_contrib_pct']:>6.1%}  "
        row += f"{r['latency_per_query_ms']:>6.0f}"
        print(row)
    print("-" * 80)

    # Deltas (B vs A, C vs A)
    print(f"\nΔ sobre baseline (A):")
    a = results["A (bm25 + vector)"]
    for name in ("B (+ graph)", "C (+ graph with facts)"):
        r = results[name]
        deltas = [(f"HR@{k}", r[f"hr@{k}"] - a[f"hr@{k}"]) for k in args.top_k]
        deltas.append(("MRR", r["mrr"] - a["mrr"]))
        s = " ".join(f"{lab}:{d:+.3f}" for lab, d in deltas)
        print(f"  {name:<28}: {s}")

    # Salvar JSON
    Path(args.output).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nResultados salvos: {args.output}")


if __name__ == "__main__":
    main()
