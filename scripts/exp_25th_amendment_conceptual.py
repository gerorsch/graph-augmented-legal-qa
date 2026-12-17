"""
Verifica se A1/B/C respondem perguntas conceituais sobre o 25th Amendment
quando o conteúdo ESTÁ no corpus (chunk e39834e772af de Doc5.pdf).

Compara com perguntas procedurais (Table 10 paper) onde conteúdo NÃO está.

Output: results/graphrag_comparison/25th_conceptual_test.json
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv
load_dotenv()
import config
from src.dataset import LegalKGLoader
from src.evaluation.lqrag_judge import LQRAGJudge
from src.rag.entity_seed_resolver import EntitySeedResolver
from src.rag.graph_augmented_retriever import GraphAugmentedRetriever
from src.rag.local_engines import KGEntityToChunksRetriever
from src.rag.prose_fact_context import ProseFactContext
from src.rag.lqrag_pipeline import LQRAGConfig, build_query_engine, build_shared_components
from scripts.exp_etapa6_local_v1 import build_local_channels, run_query_with_judge, ProseFactsRetriever


# Conceitual: alinhado com o conteúdo do chunk e39834e772af
CONCEPTUAL_QUESTIONS = [
    {
        "query_id": "concept_q01",
        "query": "What does the 25th Amendment provide for, and when was it ratified?",
        "topic": "25th_conceptual",
        "expected_chunk": "e39834e772af",
        "category": "in_corpus",
    },
    {
        "query_id": "concept_q02",
        "query": "Who must take the initiative under the 25th Amendment to address presidential inability?",
        "topic": "25th_initiative",
        "expected_chunk": "e39834e772af",
        "category": "in_corpus",
    },
    {
        "query_id": "concept_q03",
        "query": "How does the U.S. Constitution protect against executive officers whose conduct is unethical or ineffectual but not criminal?",
        "topic": "25th_protection",
        "expected_chunk": "e39834e772af",
        "category": "in_corpus",
    },
    {
        "query_id": "concept_q04",
        "query": "Compare the U.S. system of presidential removal with the British parliamentary system, in terms of how an Executive can be removed for non-criminal misconduct.",
        "topic": "us_uk_comparison",
        "expected_chunk": "e39834e772af",
        "category": "in_corpus",
    },
    {
        "query_id": "concept_q05",
        "query": "What is meant by an 'entrenched' Executive under the U.S. Constitution, and how does this compare to British arrangements?",
        "topic": "entrenched_executive",
        "expected_chunk": "e39834e772af",
        "category": "in_corpus",
    },
]


def main():
    out_dir = config.PROJECT_ROOT / "results" / "graphrag_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Setup pipeline LQ-RAG…", flush=True)
    loader = LegalKGLoader()
    resolver = EntitySeedResolver(loader)
    prose_builder = ProseFactContext(loader)
    cfg = LQRAGConfig(retriever_top_k=15, fusion_top_n=20, llm_max_new_tokens=512)
    components = build_shared_components(cfg)

    release = config.PROJECT_ROOT / "data" / "releases" / "legal_kg_v1"
    bm25, vector = build_local_channels(
        release / "layer1_raw" / "chunks.jsonl",
        top_k=15,
        vector_cache_dir=config.PROCESSED_DIR / "vector_index_ft_ft",
    )
    kg = KGEntityToChunksRetriever(loader, resolver, similarity_top_k=15)
    judge = LQRAGJudge(model="gpt-4o-mini")

    configs = {
        "A1": GraphAugmentedRetriever({"bm25": bm25, "vector": vector}, top_n=20),
        "B": GraphAugmentedRetriever({"bm25": bm25, "vector": vector, "kg": kg}, top_n=20),
        "C": ProseFactsRetriever(
            base_retriever=GraphAugmentedRetriever(
                {"bm25": bm25, "vector": vector, "kg": kg}, top_n=20),
            loader=loader, resolver=resolver, prose_builder=prose_builder,
        ),
    }

    results = {}
    for name, retriever in configs.items():
        print(f"\n=== {name} ===", flush=True)
        qe = build_query_engine(retriever, components.llm, components.reranker)
        rows = []
        for q in CONCEPTUAL_QUESTIONS:
            row = run_query_with_judge(qe, q["query"], judge)
            row.update({"query_id": q["query_id"], "topic": q["topic"],
                        "expected_chunk": q["expected_chunk"]})
            # Did the expected chunk survive to top-3?
            response = qe.query(q["query"])
            chunk_ids_top3 = [n.node.id_ for n in response.source_nodes[:3]]
            row["expected_chunk_in_top3"] = q["expected_chunk"] in chunk_ids_top3
            row["chunk_ids_top3"] = chunk_ids_top3
            rows.append(row)
            print(f"  {q['query_id']} ({q['topic']:<20}): "
                  f"AR={row['AR']:.2f} CR={row['CR']:.2f} G={row['G']:.2f} "
                  f"gold_in_top3={row['expected_chunk_in_top3']}", flush=True)

        avg_ar = sum(r["AR"] for r in rows) / len(rows)
        avg_cr = sum(r["CR"] for r in rows) / len(rows)
        avg_g = sum(r["G"] for r in rows) / len(rows)
        n_recall = sum(1 for r in rows if r["expected_chunk_in_top3"])
        results[name] = {
            "rows": rows, "avg": {"AR": avg_ar, "CR": avg_cr, "G": avg_g},
            "expected_chunk_recall": n_recall / len(rows),
        }
        print(f"  {name} avg: AR={avg_ar:.3f} CR={avg_cr:.3f} G={avg_g:.3f} "
              f"recall={n_recall}/{len(rows)}", flush=True)

    # Tabela
    print(f"\n{'='*72}")
    print(f"PERGUNTAS CONCEITUAIS sobre 25th Amendment (5 questões)")
    print(f"  alinhadas com chunk e39834e772af de Doc5.pdf")
    print(f"{'='*72}")
    print(f"{'Config':<10} {'AR':>7} {'CR':>7} {'G':>7} {'gold_recall':>13}")
    print("-" * 60)
    for name, r in results.items():
        a = r["avg"]
        print(f"{name:<10} {a['AR']:>7.3f} {a['CR']:>7.3f} {a['G']:>7.3f} "
              f"{r['expected_chunk_recall']*100:>11.0f}%")

    out_path = out_dir / "25th_conceptual_test.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
