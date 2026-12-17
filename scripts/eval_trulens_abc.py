"""
Avaliação end-to-end A/B/C — fiel ao protocolo do paper LQ-RAG (Wahidur 2025).

Configurações comparadas (mesma LLM/embed/reranker/prompt; só muda retriever):
    A — Baseline LQ-RAG:        BM25 + Vector
    B — + Graph (sem facts):    BM25 + Vector + Graph(chunks)
    C — + Graph com facts:      BM25 + Vector + Graph(chunks + pseudo-fact-node)

Métricas (Seção V-C do paper, calculadas pelo `LQRAGJudge` que invoca os
mesmos prompts CoT do TruLens diretamente — bypass do recorder/instrumentação,
que tem incompatibilidade pydantic-recursão com LlamaIndex >0.11):
    - Answer Relevance (AR)   — relevância da resposta vs query
    - Context Relevance (CR)  — média da relevância dos chunks recuperados
    - Groundedness (G)        — resposta apoiada no contexto (anti-alucinação)

Judge: GPT-4o (TruLens default em 2.x). Custo ~$0.005 / query / config (com 3 chunks reranqueados).

Uso:
    python scripts/eval_trulens_abc.py --limit 5     # smoke test
    python scripts/eval_trulens_abc.py --limit 50    # sanity
    python scripts/eval_trulens_abc.py               # full (200 queries)
"""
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
from llama_index.core.schema import QueryBundle, TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from src.evaluation.lqrag_judge import LQRAGJudge
from src.rag.graph_augmented_retriever import GraphAugmentedRetriever
from src.rag.graph_llamaindex import GraphLlamaIndexRetriever
from src.rag.graph_retriever import GraphRetriever
from src.rag.graph_store import GraphStore
from src.rag.lqrag_pipeline import (
    LQRAGConfig,
    build_query_engine,
    build_shared_components,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Wrapper auxiliar — filtra graph_facts (config B vs C)
# ─────────────────────────────────────────────────────────────────────

class GraphNoFactsRetriever(BaseRetriever):
    def __init__(self, inner: GraphLlamaIndexRetriever):
        super().__init__()
        self._inner = inner

    def _retrieve(self, query_bundle):
        return [
            n for n in self._inner.retrieve(query_bundle)
            if n.node.metadata.get("source") != "graph_facts"
        ]


def build_channels(chunks_file: Path, triples_file: Path, top_k: int,
                   vector_cache_dir: Path = None):
    print(f"[setup] {chunks_file}", flush=True)
    chunks = [json.loads(l) for l in chunks_file.read_text().strip().split("\n") if l]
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

    print(f"[setup] VectorStoreIndex (FT GIST-Law-Embed)…", flush=True)
    t0 = time.time()
    if vector_cache_dir and vector_cache_dir.exists():
        print(f"[setup]   carregando do cache: {vector_cache_dir}", flush=True)
        storage_ctx = StorageContext.from_defaults(persist_dir=str(vector_cache_dir))
        vector_index = load_index_from_storage(storage_ctx)
    else:
        vector_index = VectorStoreIndex(nodes=nodes, show_progress=True)
        if vector_cache_dir:
            vector_cache_dir.mkdir(parents=True, exist_ok=True)
            vector_index.storage_context.persist(persist_dir=str(vector_cache_dir))
            print(f"[setup]   index persistido em {vector_cache_dir}", flush=True)
    vector = vector_index.as_retriever(similarity_top_k=top_k)
    print(f"[setup]   Vector: {time.time()-t0:.1f}s", flush=True)

    print(f"[setup] Graph…", flush=True)
    t0 = time.time()
    store = GraphStore(chunks_file, triples_file)
    graph_core = GraphRetriever(store, max_chunks=top_k * 2)
    graph_full = GraphLlamaIndexRetriever(graph_core, include_facts=True)
    graph_no_facts = GraphNoFactsRetriever(graph_full)
    print(f"[setup]   Graph: {time.time()-t0:.1f}s", flush=True)

    return bm25, vector, graph_full, graph_no_facts


# ─────────────────────────────────────────────────────────────────────
# Per-query: gera resposta + julga AR/CR/G
# ─────────────────────────────────────────────────────────────────────

class QuotaExhausted(Exception):
    """Cota do provider do juiz (OpenAI) esgotada — parada RETOMÁVEL: as gerações
    (parte cara, GPU) já estão em cache; basta re-rodar após recarregar créditos
    que ele retoma do cache e re-julga apenas o que falta."""


def _is_quota(e: Exception) -> bool:
    m = str(e).lower()
    return ("insufficient_quota" in m or "exceeded your current quota" in m
            or "quota" in m and "exceeded" in m)


def generate_answer(qe, query: str, capture_chunks_max: int = 3) -> dict:
    """Fase CARA (GPU): gera resposta + captura chunks de contexto. Sem juiz."""
    t0 = time.time()
    response = qe.query(query)
    response_str = str(response)
    chunks = [n.node.text for n in response.source_nodes[:capture_chunks_max]]
    return {
        "query": query,
        "response": response_str,
        "chunks": chunks,
        "n_chunks": len(chunks),
        "gen_time_s": time.time() - t0,
    }


def judge_answer(judge: LQRAGJudge, query: str, response_str: str, chunks: list) -> dict:
    """Fase BARATA (OpenAI GPT-4o), mas limitada por cota: julga AR/CR/G."""
    t1 = time.time()
    ar, _ = judge.answer_relevance(query, response_str)
    cr, _ = judge.context_relevance_chunks(query, chunks)
    g, _ = judge.groundedness(response_str, chunks)
    return {"AR": ar, "CR": cr, "G": g, "judge_time_s": time.time() - t1}


def _load_jsonl(path: Path) -> dict:
    """query_id -> record, from a cache JSONL (último vence). Tolera uma última
    linha truncada (kill no meio de um write) — ignora linhas malformadas."""
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # linha parcial de um kill abrupto — descarta
            if "query_id" in r:
                out[r["query_id"]] = r
    return out


def evaluate_config(qe, judge, gold: list, name: str, cache_dir: Path) -> dict:
    """Avalia um config com CACHE de gerações + persistência incremental + resume.

    - Gerações (GPU, caras) ficam em `{name}.gen.jsonl` — reusadas entre runs.
    - Linhas julgadas ficam em `{name}.rows.jsonl` — pulam queries já julgadas.
    - Erro de cota do juiz → QuotaExhausted (parada retomável; gerações salvas)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    gen_path = cache_dir / f"{name}.gen.jsonl"
    rows_path = cache_dir / f"{name}.rows.jsonl"

    gen_cache = _load_jsonl(gen_path)        # query_id -> {response, chunks, ...}
    done = _load_jsonl(rows_path)            # query_id -> julgada
    rows = list(done.values())
    pending = [gq for gq in gold if gq["query_id"] not in done]
    if done or gen_cache:
        print(f"[{name}] resume: {len(done)} já julgadas, "
              f"{len(gen_cache)} gerações em cache", flush=True)
    print(f"[{name}] avaliando {len(pending)}/{len(gold)} queries…", flush=True)

    failures = []
    quota_stopped = False
    t0 = time.time()
    gen_fh = open(gen_path, "a")
    rows_fh = open(rows_path, "a")
    try:
        for i, gq in enumerate(pending, 1):
            qid = gq["query_id"]
            # Fase 1 (GPU): gera ou reusa do cache
            if qid in gen_cache:
                g = gen_cache[qid]
            else:
                try:
                    g = generate_answer(qe, gq["query"])
                except Exception as e:
                    import traceback
                    failures.append({"query_id": qid, "error": str(e),
                                     "tb": traceback.format_exc()[:1000]})
                    print(f"[{name}]   {qid} GEN FAIL: {type(e).__name__}: {str(e)[:150]}",
                          flush=True)
                    continue
                g["query_id"] = qid
                gen_fh.write(json.dumps(g, ensure_ascii=False) + "\n"); gen_fh.flush()
                gen_cache[qid] = g
            # Fase 2 (OpenAI, limitada por cota): julga
            try:
                j = judge_answer(judge, gq["query"], g["response"], g["chunks"])
            except Exception as e:
                if _is_quota(e):
                    print(f"\n[{name}] 🛑 COTA DO JUIZ ESGOTADA — parando de forma "
                          f"retomável. Gerações salvas em {gen_path.name}; "
                          f"recarregue créditos e re-rode o MESMO comando.", flush=True)
                    quota_stopped = True
                    break
                import traceback
                failures.append({"query_id": qid, "error": str(e),
                                 "tb": traceback.format_exc()[:1000]})
                continue
            row = {**g, **j, "query_id": qid,
                   "relation_type": gq.get("relation_type", "")}
            rows.append(row)
            rows_fh.write(json.dumps(row, ensure_ascii=False) + "\n"); rows_fh.flush()
            if len(rows) % 5 == 0 or i == len(pending):
                aa = sum(r["AR"] for r in rows) / len(rows)
                ac = sum(r["CR"] for r in rows) / len(rows)
                ag = sum(r["G"] for r in rows) / len(rows)
                print(f"[{name}]   {len(rows)}/{len(gold)} judged "
                      f"({time.time()-t0:.0f}s) AR={aa:.2f} CR={ac:.2f} G={ag:.2f}",
                      flush=True)
    finally:
        gen_fh.close(); rows_fh.close()

    elapsed = time.time() - t0
    n_ok = len(rows)
    if n_ok > 0:
        avg = {
            "AR": sum(r["AR"] for r in rows) / n_ok,
            "CR": sum(r["CR"] for r in rows) / n_ok,
            "G": sum(r["G"] for r in rows) / n_ok,
        }
    else:
        avg = {"AR": float("nan"), "CR": float("nan"), "G": float("nan")}

    # Per-relation breakdown
    per_rel = defaultdict(lambda: {"n": 0, "AR": 0.0, "CR": 0.0, "G": 0.0})
    for r in rows:
        rel = r["relation_type"]
        per_rel[rel]["n"] += 1
        per_rel[rel]["AR"] += r["AR"]
        per_rel[rel]["CR"] += r["CR"]
        per_rel[rel]["G"] += r["G"]
    for rel in per_rel:
        n = per_rel[rel]["n"]
        per_rel[rel]["AR"] /= n
        per_rel[rel]["CR"] /= n
        per_rel[rel]["G"] /= n

    print(f"[{name}] concluído em {elapsed:.0f}s   "
          f"AR={avg['AR']:.3f} CR={avg['CR']:.3f} G={avg['G']:.3f} "
          f"({n_ok} ok / {len(failures)} fail)", flush=True)

    return {
        "name": name,
        "n": len(gold),
        "n_ok": n_ok,
        "n_failures": len(failures),
        "elapsed_s": elapsed,
        "avg": avg,
        "per_relation": dict(per_rel),
        "rows": rows,
        "failures": failures,
        "quota_stopped": quota_stopped,
        "complete": n_ok == len(gold),
    }


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    _V3 = config.PROJECT_ROOT / "data" / "releases" / "legal_kg_v3"
    parser.add_argument("--gold", default=str(_V3 / "layer5_benchmarks" / "gold_queries.jsonl"))
    parser.add_argument("--chunks-file", default=str(_V3 / "layer1_raw" / "chunks.jsonl"))
    parser.add_argument("--triples-file", default=str(_V3 / "layer1_raw" / "raw_triples.jsonl"))
    parser.add_argument("--limit", type=int, default=None,
                        help="Limita Nº de gold queries (smoke test)")
    parser.add_argument("--retriever-top-k", type=int, default=15)
    parser.add_argument("--fusion-top-n", type=int, default=20)
    parser.add_argument("--judge-model", default="gpt-4o")
    parser.add_argument("--max-new-tokens", type=int, default=256,
                        help="LLM max_new_tokens (paper recomenda 3-4 sentenças)")
    parser.add_argument("--use-base-llm", action="store_true",
                        help="Llama-3-8B-Instruct base (em vez do FT HFM)")
    parser.add_argument("--use-base-embed", action="store_true",
                        help="GIST-large base (em vez do FT GIST-Law-Embed)")
    parser.add_argument("--vector-cache",
                        default=str(config.PROCESSED_DIR / "vector_index_ft"),
                        help="Diretório de cache do vector index (FAISS+docstore). "
                             "Vazio para desativar cache.")
    parser.add_argument("--output",
                        default=str(config.PROCESSED_DIR / "trulens_abc_results.json"))
    parser.add_argument("--cache-dir",
                        default=str(config.PROCESSED_DIR / "trulens_cache"),
                        help="Cache de gerações (GPU) + linhas julgadas, por config. "
                             "Permite resume após cota do juiz cair. Apague para "
                             "forçar regeneração (ex.: se mudar modelo/retriever).")
    args = parser.parse_args()

    # 1. Gold queries
    gold = [json.loads(l) for l in Path(args.gold).read_text().strip().split("\n") if l]
    if args.limit:
        gold = gold[:args.limit]
    print(f"Gold queries: {len(gold)}", flush=True)

    # 2. Pipeline (LLM + embed + reranker)
    cfg = LQRAGConfig(
        retriever_top_k=args.retriever_top_k,
        fusion_top_n=args.fusion_top_n,
        llm_max_new_tokens=args.max_new_tokens,
    )
    if args.use_base_llm:
        cfg.llm_model = "meta-llama/Meta-Llama-3-8B-Instruct"
        print("[warn] usando Llama-3-8B base (não-FT). Não comparável ao paper.",
              flush=True)
    if args.use_base_embed:
        cfg.embed_model = "avsolatorio/GIST-large-Embedding-v0"
        print("[warn] usando GIST-large base (não-FT). Não comparável ao paper.",
              flush=True)
    components = build_shared_components(cfg)

    # 3. Canais (BM25 + Vector + Graph)
    # Cache key inclui modelo de embedding pra evitar misturar FT/base
    if args.vector_cache:
        embed_tag = "base" if args.use_base_embed else "ft"
        vector_cache = Path(args.vector_cache).with_name(
            Path(args.vector_cache).name + f"_{embed_tag}"
        )
    else:
        vector_cache = None
    bm25, vector, graph_full, graph_no_facts = build_channels(
        Path(args.chunks_file), Path(args.triples_file),
        top_k=args.retriever_top_k,
        vector_cache_dir=vector_cache,
    )

    # 4. Judge
    judge = LQRAGJudge(model=args.judge_model)
    print(f"[setup] Judge: {args.judge_model}", flush=True)

    # 5. Configs A/B/C — só o retriever muda; LLM/embed/reranker compartilhados
    configs = {
        "A_bm25_vector": GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector}, top_n=args.fusion_top_n,
        ),
        "B_plus_graph": GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "graph": graph_no_facts},
            top_n=args.fusion_top_n,
        ),
        "C_plus_graph_facts": GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "graph": graph_full},
            top_n=args.fusion_top_n,
        ),
    }

    # 6. Avalia (com cache de gerações + resume; aborta limpo se a cota do juiz cair)
    cache_dir = Path(args.cache_dir)
    results = {}
    quota_hit = False
    for name, retriever in configs.items():
        print(f"\n{'='*60}\n  CONFIG {name}\n{'='*60}", flush=True)
        qe = build_query_engine(retriever, components.llm, components.reranker)
        results[name] = evaluate_config(qe, judge, gold, name, cache_dir)
        if results[name].get("quota_stopped"):
            quota_hit = True
            print(f"\n⚠ Cota do juiz esgotada durante '{name}'. Parando. "
                  f"Recarregue créditos OpenAI e re-rode o MESMO comando — ele "
                  f"retoma do cache em {cache_dir} (gerações já feitas não re-rodam).",
                  flush=True)
            break

    # 7. Tabela comparativa
    print(f"\n{'='*72}")
    print(f"AVALIAÇÃO LQ-RAG A/B/C — {len(gold)} gold queries")
    print(f"{'='*72}")
    print(f"{'Config':<24} {'AR':>7} {'CR':>7} {'G':>7} {'n_ok':>6} {'fails':>6} {'time(s)':>8} {'done':>6}")
    print("-" * 80)
    for name in ("A_bm25_vector", "B_plus_graph", "C_plus_graph_facts"):
        if name not in results:
            print(f"{name:<24} {'— not run (quota stop) —':>40}")
            continue
        r = results[name]
        a = r["avg"]
        flag = "full" if r.get("complete") else "PARTIAL"
        print(f"{name:<24} {a['AR']:>7.3f} {a['CR']:>7.3f} {a['G']:>7.3f} "
              f"{r['n_ok']:>6} {r['n_failures']:>6} {r['elapsed_s']:>8.0f} {flag:>6}")
    print("-" * 80)

    # Δ vs A (apenas se todos os 3 configs completos — comparação válida)
    all_complete = all(results.get(n, {}).get("complete")
                       for n in ("A_bm25_vector", "B_plus_graph", "C_plus_graph_facts"))
    if all_complete:
        print(f"\nΔ sobre baseline (A):")
        a_avg = results["A_bm25_vector"]["avg"]
        for name in ("B_plus_graph", "C_plus_graph_facts"):
            r_avg = results[name]["avg"]
            deltas = [f"{k}:{r_avg[k]-a_avg[k]:+.3f}" for k in ("AR", "CR", "G")]
            print(f"  {name:<24}: {' '.join(deltas)}")
    else:
        print(f"\n⚠ Comparação A/B/C INCOMPLETA — re-rode o mesmo comando para "
              f"retomar do cache até todos os configs ficarem 'full'.")

    # 8. Salva
    Path(args.output).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nResultados: {args.output}")


if __name__ == "__main__":
    main()
