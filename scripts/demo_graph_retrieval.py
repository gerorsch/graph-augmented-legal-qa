"""
Demo interativo/CLI do GraphRetriever.

Executa uma query sobre o knowledge graph construído a partir de
chunks.jsonl + triples.jsonl e mostra:
  - Seeds detectadas
  - Top graph facts (relações extraídas)
  - Top chunks retornados com score e caminho no grafo

Objetivo: visibilidade imediata da qualidade do retrieval simbólico
ANTES de integrar com LlamaIndex / LQ-RAG.

Uso:
    python scripts/demo_graph_retrieval.py --query "How does strict scrutiny apply?"
    python scripts/demo_graph_retrieval.py --interactive
    python scripts/demo_graph_retrieval.py --query "..." --top 5 --verbose
"""
import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.rag.graph_retriever import GraphRetriever
from src.rag.graph_store import GraphStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# Cores ANSI pra output legível em terminal
class C:
    CYAN = "\033[1;36m"
    YELLOW = "\033[1;33m"
    GREEN = "\033[1;32m"
    BLUE = "\033[1;34m"
    GRAY = "\033[2m"
    BOLD = "\033[1m"
    END = "\033[0m"


def render_query_result(result, top_k: int = 10, verbose: bool = False):
    """Imprime resultado estruturado."""
    print()
    print(f"{C.CYAN}{'═' * 72}{C.END}")
    print(f"{C.CYAN}  Query:{C.END} {C.BOLD}{result.query}{C.END}")
    print(f"{C.CYAN}{'═' * 72}{C.END}")

    # Seeds
    print(f"\n{C.YELLOW}▸ SEEDS detectadas ({len(result.seeds)}){C.END}")
    if not result.seeds:
        print(f"  {C.GRAY}(nenhuma entidade do grafo encontrada na query){C.END}")
    else:
        for seed in result.seeds:
            matched_name = result.seed_matches.get(seed, "")
            typ, _, name = seed.partition(":")
            print(f"  • [{C.BLUE}{typ}{C.END}] {name}"
                  f"{C.GRAY}  (matched: '{matched_name}'){C.END}")

    # Facts
    print(f"\n{C.YELLOW}▸ GRAPH FACTS ({len(result.facts)}){C.END}")
    if not result.facts:
        print(f"  {C.GRAY}(nenhum fato de alta confiança){C.END}")
    else:
        for f in result.facts[:10]:
            arrow = f"[{f.relation}]"
            print(
                f"  • {C.BLUE}{f.subject_type}{C.END}:{f.subject[:35]} "
                f"{C.GREEN}{arrow}{C.END} "
                f"{C.BLUE}{f.object_type}{C.END}:{f.object[:35]}"
            )
            if verbose and f.evidence:
                print(f"    {C.GRAY}evidence: {f.evidence[:100]}{C.END}")
        if len(result.facts) > 10:
            print(f"  {C.GRAY}... e mais {len(result.facts) - 10} facts{C.END}")

    # Chunks
    print(f"\n{C.YELLOW}▸ TOP CHUNKS retornados ({len(result.chunks)}){C.END}")
    if result.num_candidates_before_cap:
        print(f"  {C.GRAY}(de {result.num_candidates_before_cap} candidatos "
              f"após per-seed cap){C.END}")

    for i, c in enumerate(result.chunks[:top_k], 1):
        hit_names = [s.split(":", 1)[1] for s in c.seed_hits[:3]]
        hit_str = ", ".join(hit_names) + (
            f" +{len(c.seed_hits)-3}" if len(c.seed_hits) > 3 else ""
        )
        dist_label = "seed" if c.path_distance == 0 else f"{c.path_distance}-hop"
        print()
        print(
            f"  {C.BOLD}{i}.{C.END} "
            f"{C.GREEN}score={c.score:.3f}{C.END}  "
            f"{C.GRAY}[{dist_label}]{C.END}  "
            f"{C.BLUE}{c.doc_name}{C.END}  "
            f"{C.GRAY}({c.chunk_id}){C.END}"
        )
        print(f"     {C.GRAY}seeds: {hit_str}{C.END}")
        text_preview = c.text.strip().replace("\n", " ")[:220]
        print(f"     {text_preview}{'...' if len(c.text) > 220 else ''}")

    if len(result.chunks) > top_k:
        print(f"\n  {C.GRAY}... e mais {len(result.chunks) - top_k} chunks{C.END}")


def main():
    parser = argparse.ArgumentParser(description="Demo do GraphRetriever")
    parser.add_argument("--query", type=str, default=None,
                        help="Query pra executar (se omitido, modo interativo)")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--top", type=int, default=10, help="Nº de chunks pra exibir")
    parser.add_argument("--verbose", action="store_true", help="Mostra evidências dos facts")
    parser.add_argument("--chunks-file", default=str(config.TRIPLES_DIR / "chunks.jsonl"))
    parser.add_argument("--triples-file", default=str(config.TRIPLES_DIR / "triples.jsonl"))
    # Tuning
    parser.add_argument("--max-seeds", type=int, default=8)
    parser.add_argument("--max-hops", type=int, default=2)
    parser.add_argument("--max-chunks", type=int, default=30)
    parser.add_argument("--max-per-seed", type=int, default=8)
    args = parser.parse_args()

    print(f"{C.CYAN}Carregando GraphStore...{C.END}")
    t0 = time.time()
    store = GraphStore(Path(args.chunks_file), Path(args.triples_file))
    load_time = time.time() - t0
    print(
        f"{C.GRAY}  Loaded em {load_time:.1f}s — "
        f"{len(store.chunks)} chunks, {len(store.triples)} triples, "
        f"{store.num_entities()} entidades{C.END}"
    )

    retriever = GraphRetriever(
        store,
        max_seeds=args.max_seeds,
        max_hops=args.max_hops,
        max_chunks=args.max_chunks,
        max_chunks_per_seed=args.max_per_seed,
    )

    if args.query:
        t0 = time.time()
        result = retriever.retrieve(args.query)
        elapsed = (time.time() - t0) * 1000
        render_query_result(result, top_k=args.top, verbose=args.verbose)
        print(f"\n{C.GRAY}Retrieval: {elapsed:.1f}ms{C.END}")
        return

    # Interactive
    print(f"\n{C.BOLD}Modo interativo{C.END} — digite uma query (ou 'quit'):\n")
    while True:
        try:
            query = input(f"{C.CYAN}query>{C.END} ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            break
        t0 = time.time()
        result = retriever.retrieve(query)
        elapsed = (time.time() - t0) * 1000
        render_query_result(result, top_k=args.top, verbose=args.verbose)
        print(f"\n{C.GRAY}Retrieval: {elapsed:.1f}ms{C.END}\n")


if __name__ == "__main__":
    main()
