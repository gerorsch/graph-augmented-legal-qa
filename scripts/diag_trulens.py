"""
Diagnóstico TruLens — 1 query DENTRO do recorder, capturando exceção real.
"""
import os
os.environ.setdefault("TRULENS_OTEL_TRACING", "0")

import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

import config
from src.rag.graph_augmented_retriever import GraphAugmentedRetriever
from src.rag.lqrag_pipeline import LQRAGConfig, build_query_engine, build_shared_components

print("STEP 1: components", flush=True)
t = time.time()
components = build_shared_components(LQRAGConfig())
print(f"  components: {time.time()-t:.1f}s", flush=True)

print("STEP 2: load chunks (sample 200)", flush=True)
t = time.time()
chunks = [
    json.loads(l)
    for l in (config.TRIPLES_DIR / "chunks.jsonl").read_text().strip().split("\n") if l
]
nodes = [
    TextNode(text=c["text"], id_=c["chunk_id"], metadata={"doc_name": c["doc_name"]})
    for c in chunks[:200]
]
print(f"  {len(nodes)} chunks in {time.time()-t:.1f}s", flush=True)

print("STEP 3: BM25 + Vector + fusor + qe", flush=True)
t = time.time()
bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=15)
vidx = VectorStoreIndex(nodes=nodes, show_progress=False)
vector = vidx.as_retriever(similarity_top_k=15)
fusor = GraphAugmentedRetriever({"bm25": bm25, "vector": vector}, top_n=20)
qe = build_query_engine(fusor, components.llm, components.reranker)
print(f"  pipeline: {time.time()-t:.1f}s", flush=True)

print("STEP 4: TruLens setup", flush=True)
t = time.time()
from trulens.core import Feedback, TruSession
from trulens.providers.openai import OpenAI as TruOpenAI
from trulens.apps.llamaindex import TruLlama

session = TruSession()
session.reset_database()
provider = TruOpenAI(model_engine="gpt-4")
context = TruLlama.select_context(qe)

f_groundedness = Feedback(
    provider.groundedness_measure_with_cot_reasons, name="Groundedness",
).on(context.collect()).on_output()
f_answer_relevance = Feedback(
    provider.relevance_with_cot_reasons, name="Answer Relevance",
).on_input_output()
f_context_relevance = Feedback(
    provider.context_relevance_with_cot_reasons, name="Context Relevance",
).on_input().on(context).aggregate(np.mean)

recorder = TruLlama(
    qe,
    app_name="diag",
    app_version="A",
    feedbacks=[f_groundedness, f_answer_relevance, f_context_relevance],
)
print(f"  trulens: {time.time()-t:.1f}s", flush=True)

print("STEP 5: 1 query DENTRO do recorder", flush=True)
t = time.time()
try:
    with recorder as recording:
        resp = qe.query("How does strict scrutiny apply to equal protection cases?")
        print(f"  RESPONSE in recorder: {str(resp)[:200]!r}", flush=True)
    print(f"  query: {time.time()-t:.1f}s, n_records: {len(recording.records)}",
          flush=True)
except Exception as e:
    print(f"  EXCEPTION: {type(e).__name__}: {e}", flush=True)
    traceback.print_exc()

print("\nSTEP 6: leaderboard", flush=True)
df = session.get_leaderboard()
print(df)
