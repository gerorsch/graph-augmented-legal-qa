"""
Avalia o GraphRetriever sobre as gold queries.

Métricas:
  HR@k (Hit Rate): o gold_chunk_id está entre os top-K retrieved?
  MRR:             1/rank do gold chunk, média sobre queries com hit
  Coverage:        fração de queries onde retriever retornou ≥1 chunk

Uso:
    python scripts/eval_graph_retriever.py
    python scripts/eval_graph_retriever.py --top-k 5 10 20
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.rag.graph_retriever import GraphRetriever
from src.rag.graph_store import GraphStore


def eval_queries(retriever, gold_queries, k_values=(1, 5, 10, 30)):
    hit_at = {k: 0 for k in k_values}
    mrr_sum = 0.0
    mrr_n = 0  # só queries com pelo menos 1 chunk retrieved
    empty_retrievals = 0
    zero_seeds = 0
    per_relation_hits = defaultdict(lambda: {"total": 0, **{f"hr@{k}": 0 for k in k_values}})

    for gq in gold_queries:
        result = retriever.retrieve(gq["query"])
        relation = gq["relation_type"]
        per_relation_hits[relation]["total"] += 1

        if not result.seeds:
            zero_seeds += 1
        if not result.chunks:
            empty_retrievals += 1
            continue

        chunk_ids = [c.chunk_id for c in result.chunks]
        gold = gq["gold_chunk_id"]

        if gold in chunk_ids:
            rank = chunk_ids.index(gold) + 1
            mrr_sum += 1.0 / rank
            mrr_n += 1
            for k in k_values:
                if rank <= k:
                    hit_at[k] += 1
                    per_relation_hits[relation][f"hr@{k}"] += 1

    n = len(gold_queries)
    return {
        "n": n,
        "zero_seeds": zero_seeds,
        "empty_retrievals": empty_retrievals,
        "coverage": (n - empty_retrievals) / n,
        **{f"hr@{k}": hit_at[k] / n for k in k_values},
        "mrr": mrr_sum / mrr_n if mrr_n else 0.0,
        "mrr_denom": mrr_n,  # só queries com algum retrieval
        "per_relation": dict(per_relation_hits),
    }


def main():
    parser = argparse.ArgumentParser()
    _V3 = config.PROJECT_ROOT / "data" / "releases" / "legal_kg_v3"
    parser.add_argument("--gold-queries",
                        default=str(_V3 / "layer5_benchmarks" / "gold_queries.jsonl"))
    parser.add_argument("--chunks-file", default=str(_V3 / "layer1_raw" / "chunks.jsonl"))
    parser.add_argument("--triples-file", default=str(_V3 / "layer1_raw" / "raw_triples.jsonl"))
    parser.add_argument("--top-k", type=int, nargs="+", default=[1, 5, 10, 30])
    parser.add_argument("--max-chunks", type=int, default=30)
    parser.add_argument("--max-seeds", type=int, default=8)
    parser.add_argument("--max-hops", type=int, default=2)
    args = parser.parse_args()

    print(f"Carregando gold queries de {args.gold_queries}...")
    gold = [json.loads(l) for l in Path(args.gold_queries).read_text().strip().split("\n") if l]
    print(f"  {len(gold)} queries")

    print(f"Carregando GraphStore...")
    store = GraphStore(Path(args.chunks_file), Path(args.triples_file))

    retriever = GraphRetriever(
        store,
        max_seeds=args.max_seeds,
        max_hops=args.max_hops,
        max_chunks=args.max_chunks,
    )

    print(f"\nAvaliando sobre {len(gold)} queries...")
    t0 = time.time()
    stats = eval_queries(retriever, gold, k_values=tuple(args.top_k))
    elapsed = time.time() - t0
    print(f"  Concluído em {elapsed:.1f}s ({1000*elapsed/len(gold):.0f}ms/query)")

    print(f"\n{'='*60}")
    print(f"MÉTRICAS GLOBAIS (n={stats['n']})")
    print(f"{'='*60}")
    print(f"Queries sem seeds detectadas:  {stats['zero_seeds']}/{stats['n']}")
    print(f"Queries sem chunks retornados: {stats['empty_retrievals']}/{stats['n']}")
    print(f"Coverage (ctx>0):              {stats['coverage']:.3f}")
    print()
    for k in args.top_k:
        print(f"HR@{k:<3}: {stats[f'hr@{k}']:.3f}")
    print(f"MRR:    {stats['mrr']:.3f}  (sobre {stats['mrr_denom']} queries com hit)")

    print(f"\n{'='*60}")
    print(f"POR RELAÇÃO")
    print(f"{'='*60}")
    print(f"{'Relation':<25} {'n':>4} " + " ".join(f'HR@{k:>2}' for k in args.top_k))
    for rel, data in sorted(stats["per_relation"].items(),
                            key=lambda x: -x[1]["total"]):
        n = data["total"]
        hrs = [data[f"hr@{k}"] / n if n else 0.0 for k in args.top_k]
        print(f"{rel:<25} {n:>4d} " + " ".join(f'{h:>5.2f}' for h in hrs))


if __name__ == "__main__":
    main()
