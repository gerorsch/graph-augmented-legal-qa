"""
Diagnóstico mínimo — 1 query, sem TruLens, pra isolar onde está o gargalo.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

import config
from src.rag.graph_augmented_retriever import GraphAugmentedRetriever
from src.rag.graph_llamaindex import GraphLlamaIndexRetriever
from src.rag.graph_retriever import GraphRetriever
from src.rag.graph_store import GraphStore
from src.rag.lqrag_pipeline import LQRAGConfig, build_query_engine, build_shared_components

print("STEP 1: components")
t = time.time()
components = build_shared_components(LQRAGConfig())
print(f"  components: {time.time()-t:.1f}s")

print("STEP 2: load chunks")
t = time.time()
chunks = [
    json.loads(l)
    for l in (config.TRIPLES_DIR / "chunks.jsonl").read_text().strip().split("\n") if l
]
nodes = [
    TextNode(text=c["text"], id_=c["chunk_id"], metadata={"doc_name": c["doc_name"]})
    for c in chunks[:200]   # SAMPLE para diagnóstico rápido
]
print(f"  {len(nodes)} chunks in {time.time()-t:.1f}s")

print("STEP 3: BM25")
t = time.time()
bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=15)
print(f"  BM25: {time.time()-t:.1f}s")

print("STEP 4: VectorStoreIndex (200 chunks; usa GIST-Law-Embed)")
t = time.time()
vidx = VectorStoreIndex(nodes=nodes, show_progress=False)
vector = vidx.as_retriever(similarity_top_k=15)
print(f"  Vector: {time.time()-t:.1f}s")

print("STEP 5: GraphAugmentedRetriever (só BM25+Vector)")
t = time.time()
fusor = GraphAugmentedRetriever({"bm25": bm25, "vector": vector}, top_n=20)
qe = build_query_engine(fusor, components.llm, components.reranker)
print(f"  query_engine: {time.time()-t:.1f}s")

print("STEP 6: 1 query (sem TruLens)")
t = time.time()
resp = qe.query("How does strict scrutiny apply to equal protection cases?")
print(f"  query: {time.time()-t:.1f}s")
print(f"  RESPONSE: {str(resp)[:300]}")
