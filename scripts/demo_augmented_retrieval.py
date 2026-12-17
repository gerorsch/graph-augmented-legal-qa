"""
Demo end-to-end do GraphAugmentedRetriever.

Monta os 3 canais (BM25 + Vector + Graph) sobre os mesmos chunks do
dataset e mostra trace RRF da query — os nodes recuperados por cada canal
separadamente e o ranking fundido.

NOTA: este é um setup MÍNIMO para demonstração local (MiniLM-L6-v2).
No LQ-RAG original, embed model = GIST-Large-Embedding-v0 (1024d). A
diferença não afeta a lógica de fusão — só a qualidade do canal vector.

Uso:
    python scripts/demo_augmented_retrieval.py --query "How does strict scrutiny apply?"
    python scripts/demo_augmented_retrieval.py --query "..." --config B
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever

from src.rag.graph_augmented_retriever import GraphAugmentedRetriever
from src.rag.graph_llamaindex import GraphLlamaIndexRetriever
from src.rag.graph_retriever import GraphRetriever
from src.rag.graph_store import GraphStore


class C:
    CYAN = "\033[1;36m"; YELLOW = "\033[1;33m"; GREEN = "\033[1;32m"
    BLUE = "\033[1;34m"; MAGENTA = "\033[1;35m"; GRAY = "\033[2m"
    BOLD = "\033[1m"; END = "\033[0m"


def build_channels(chunks_file: Path, triples_file: Path, top_k: int = 10,
                   embed_model_name: str = "all-MiniLM-L6-v2"):
    """Monta os 3 retrievers + retorna o GraphAugmented."""
    # 1. Load chunks
    chunks = [json.loads(l) for l in chunks_file.read_text().strip().split("\n") if l]
    nodes = [
        TextNode(text=c["text"], id_=c["chunk_id"],
                 metadata={"doc_name": c["doc_name"]})
        for c in chunks
    ]

    # 2. BM25
    print(f"{C.GRAY}[setup] Construindo BM25...{C.END}")
    bm25_retriever = BM25Retriever.from_defaults(
        nodes=nodes, similarity_top_k=top_k,
    )

    # 3. Vector (MiniLM + FAISS via LlamaIndex)
    print(f"{C.GRAY}[setup] Carregando embed_model ({embed_model_name})...{C.END}")
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=f"sentence-transformers/{embed_model_name}"
    )
    print(f"{C.GRAY}[setup] Construindo vector index sobre {len(nodes)} chunks...{C.END}")
    t0 = time.time()
    vector_index = VectorStoreIndex(nodes=nodes, show_progress=False)
    print(f"{C.GRAY}[setup]   vector index: {time.time()-t0:.1f}s{C.END}")
    vector_retriever = vector_index.as_retriever(similarity_top_k=top_k)

    # 4. Graph
    print(f"{C.GRAY}[setup] Construindo GraphStore + GraphRetriever...{C.END}")
    store = GraphStore(chunks_file, triples_file)
    graph_retriever_core = GraphRetriever(store, max_chunks=top_k * 2)
    graph_retriever = GraphLlamaIndexRetriever(graph_retriever_core, include_facts=True)

    return bm25_retriever, vector_retriever, graph_retriever


def build_fusor(bm25, vector, graph, config_name: str):
    """A = bm25+vec, B = +graph sem facts, C = +graph com facts."""
    if config_name == "A":
        return GraphAugmentedRetriever({"bm25": bm25, "vector": vector}, top_n=10), ["bm25", "vector"]
    if config_name == "B":
        # Graph retriever sem fact node
        class NoFacts:
            def __init__(self, inner):
                self._inner = inner
            def retrieve(self, q):
                return [n for n in self._inner.retrieve(q)
                        if n.node.metadata.get("source") != "graph_facts"]
            def _retrieve(self, qb):
                return self.retrieve(qb)
        return GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vector, "graph": graph},
            top_n=10,
        ), ["bm25", "vector", "graph"]
    # C — graph + facts (default)
    return GraphAugmentedRetriever(
        {"bm25": bm25, "vector": vector, "graph": graph},
        top_n=10,
    ), ["bm25", "vector", "graph(+facts)"]


def render_trace(trace, query: str, channels_label: list):
    print()
    print(f"{C.CYAN}{'═'*72}{C.END}")
    print(f"{C.CYAN}  Query:{C.END} {C.BOLD}{query}{C.END}")
    print(f"{C.CYAN}  Configuração: canais = {', '.join(channels_label)}{C.END}")
    print(f"{C.CYAN}{'═'*72}{C.END}")

    # Per channel
    print(f"\n{C.YELLOW}▸ POR CANAL (top-5 cada){C.END}")
    for ch, nodes in trace["per_channel"].items():
        print(f"\n  {C.MAGENTA}{ch}{C.END}  ({len(nodes)} retornados)")
        for i, n in enumerate(nodes[:5], 1):
            print(f"    {i}. {C.GRAY}{n['id']:<20}{C.END} score={n['score']:.3f} "
                  f"\"{n['text_preview'].strip()[:80]}\"")

    # Fused
    print(f"\n{C.YELLOW}▸ FUSION RRF (top-{len(trace['fused'])}){C.END}")
    for i, n in enumerate(trace["fused"], 1):
        chans = ", ".join(f"{ch}@{n['ranks'][ch]}" for ch in n["channels"])
        print()
        print(f"  {C.BOLD}{i}.{C.END} "
              f"{C.GREEN}rrf={n['score']:.4f}{C.END}  "
              f"{C.BLUE}{n['id']}{C.END}  "
              f"{C.GRAY}[{chans}]{C.END}")
        print(f"     {n['text_preview'].strip()[:120]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="How does strict scrutiny apply to equal protection cases?")
    parser.add_argument("--config", choices=["A", "B", "C"], default="C",
                        help="A=bm25+vec, B=+graph, C=+graph+facts")
    parser.add_argument("--chunks-file", default=str(config.TRIPLES_DIR / "chunks.jsonl"))
    parser.add_argument("--triples-file", default=str(config.TRIPLES_DIR / "triples.jsonl"))
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    bm25, vector, graph = build_channels(
        Path(args.chunks_file), Path(args.triples_file), top_k=args.top_k,
    )
    fusor, channels_label = build_fusor(bm25, vector, graph, args.config)

    t0 = time.time()
    trace = fusor.retrieve_with_trace(args.query)
    elapsed = time.time() - t0

    render_trace(trace, args.query, channels_label)
    print(f"\n{C.GRAY}Tempo fusão: {elapsed:.2f}s{C.END}")


if __name__ == "__main__":
    main()
