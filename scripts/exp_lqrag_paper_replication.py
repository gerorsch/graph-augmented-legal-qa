"""
Replicação direta do experimento Table 10/11 do paper LQ-RAG.

Roda A1 (Naive RAG equivalente), B, C nas 15 perguntas do paper sobre
US Constitutional law. Output direto comparável com Table 11 do paper.

CAVEATS DOCUMENTADAS:
- Nosso corpus tem cobertura LIMITADA destes tópicos (25th Amendment: 1 chunk
  vs paper que indexou textbooks específicos de US Constitutional Law).
- Nosso A1 ≈ "RAG + FTM" do paper (mesma pipeline LQ-RAG sem feedback loop),
  NÃO ≈ "Naive RAG" do paper. Paper Naive RAG = vanilla RAG sem fine-tuning.
- Não rodamos LQ-RAG completo (com feedback loop CrewAI) — A2 está fora
  de escopo desta etapa.

Uso:
    python scripts/exp_lqrag_paper_replication.py
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

import config
from llama_index.core import StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from src.dataset import LegalKGLoader
from src.evaluation.lqrag_judge import LQRAGJudge
from src.rag.entity_seed_resolver import EntitySeedResolver
from src.rag.graph_augmented_retriever import GraphAugmentedRetriever
from src.rag.local_engines import KGEntityToChunksRetriever
from src.rag.prose_fact_context import ProseFactContext
from src.rag.lqrag_pipeline import (
    LQRAGConfig, build_query_engine, build_shared_components,
)
from scripts.exp_etapa6_local_v1 import (
    build_local_channels, run_query_with_judge, ProseFactsRetriever,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def main():
    out_dir = config.PROJECT_ROOT / "results" / "graphrag_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    questions = [
        json.loads(l) for l in
        (config.PROCESSED_DIR / "lqrag_paper_table10_questions.jsonl")
        .read_text().strip().split("\n") if l
    ]
    print(f"Loaded {len(questions)} paper Table 10 questions", flush=True)

    print(f"\n[setup] LegalKGLoader…", flush=True)
    loader = LegalKGLoader()
    resolver = EntitySeedResolver(loader)
    prose_builder = ProseFactContext(loader)

    cfg = LQRAGConfig(retriever_top_k=15, fusion_top_n=20, llm_max_new_tokens=512)
    components = build_shared_components(cfg)

    release = config.PROJECT_ROOT / "data" / "releases" / "legal_kg_v1"
    layer1_chunks = release / "layer1_raw" / "chunks.jsonl"
    bm25, vector = build_local_channels(
        layer1_chunks, top_k=15,
        vector_cache_dir=config.PROCESSED_DIR / "vector_index_ft_ft",
    )

    kg = KGEntityToChunksRetriever(loader, resolver, similarity_top_k=15)
    judge = LQRAGJudge(model="gpt-4o-mini")

    configs = {
        "A1_bm25_vector": GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector}, top_n=20),
        "B_plus_kg_v1": GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "kg": kg}, top_n=20),
        "C_plus_kg_prose_facts_v1": ProseFactsRetriever(
            base_retriever=GraphAugmentedRetriever(
                {"bm25": bm25, "vector": vector, "kg": kg}, top_n=20),
            loader=loader, resolver=resolver, prose_builder=prose_builder,
        ),
    }

    results = {}
    for name, retriever in configs.items():
        print(f"\n{'='*60}\n  {name}\n{'='*60}", flush=True)
        qe = build_query_engine(retriever, components.llm, components.reranker)
        rows = []
        t0 = time.time()
        for i, q in enumerate(questions, 1):
            try:
                row = run_query_with_judge(qe, q["query"], judge)
                row.update({"query_id": q["query_id"], "topic": q["topic"]})
                rows.append(row)
                print(f"[{name}] q{i:>2} ({q['topic']:<22}): "
                      f"AR={row['AR']:.2f} CR={row['CR']:.2f} G={row['G']:.2f} "
                      f"lat={row['gen_time_s']+row['judge_time_s']:.1f}s",
                      flush=True)
            except Exception as e:
                print(f"[{name}] q{i} FAIL: {e}", flush=True)

        elapsed = time.time() - t0
        n_ok = len(rows)
        avg = {
            "AR": sum(r["AR"] for r in rows) / n_ok if n_ok else float("nan"),
            "CR": sum(r["CR"] for r in rows) / n_ok if n_ok else float("nan"),
            "G": sum(r["G"] for r in rows) / n_ok if n_ok else float("nan"),
            "latency_s": sum(r["gen_time_s"] for r in rows) / n_ok if n_ok else float("nan"),
        }
        results[name] = {
            "n": len(questions), "n_ok": n_ok, "elapsed_s": elapsed,
            "avg": avg, "rows": rows,
        }
        print(f"\n[{name}] avg: AR={avg['AR']:.3f} CR={avg['CR']:.3f} "
              f"G={avg['G']:.3f} lat={avg['latency_s']:.1f}s",
              flush=True)

    # Tabela final
    print(f"\n{'='*70}")
    print(f"REPLICAÇÃO Table 11 LQ-RAG paper — n={len(questions)} questões")
    print(f"{'='*70}")
    print(f"{'Config':<28} {'AR':>6} {'CR':>6} {'G':>6} {'latency(s)':>11}")
    print("-" * 70)
    print(f"{'paper Naive RAG':<28} {0.87:>6.2f} {0.38:>6.2f} {0.70:>6.2f} {7.2:>11.1f}")
    print(f"{'paper RAG + FTM':<28} {0.92:>6.2f} {0.42:>6.2f} {0.76:>6.2f} {11.2:>11.1f}")
    print(f"{'paper LQ-RAG':<28} {0.88:>6.2f} {0.70:>6.2f} {0.82:>6.2f} {14.6:>11.1f}")
    print("-" * 70)
    for name, r in results.items():
        a = r["avg"]
        print(f"{'(ours) '+name:<28} {a['AR']:>6.2f} {a['CR']:>6.2f} "
              f"{a['G']:>6.2f} {a['latency_s']:>11.1f}")

    out = out_dir / "lqrag_paper_replication.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
