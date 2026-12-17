"""
Local engines for variantes A1, B e C.

A1: BM25 + Vector + Reranker top-3 → LLM (LQ-RAG baseline)
B:  A1 + KG channel (entity_to_chunks via seed resolver) → RRF
C:  B + ProseFactContext anexado ao prompt (em vez de pseudo-chunk sintético)

Reusa scripts/eval_trulens_abc.py infra como base. Esta camada empacota
as variantes em retrievers LlamaIndex compatíveis com TruLens.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)


# ─── B: KG channel as a retriever wrapper ────────────────────────────

class KGEntityToChunksRetriever:
    """Retriever que usa EntitySeedResolver + entity_to_chunks pra trazer chunks.

    Compatível com BaseRetriever do LlamaIndex (interface duck-typed).
    """

    def __init__(self, loader, resolver, similarity_top_k: int = 15):
        self.loader = loader
        self.resolver = resolver
        self.top_k = similarity_top_k

    def retrieve(self, query):
        """Returns list[NodeWithScore] como LlamaIndex BaseRetriever."""
        from llama_index.core.schema import NodeWithScore, TextNode
        from llama_index.core.schema import QueryBundle

        if isinstance(query, QueryBundle):
            query_str = query.query_str
        else:
            query_str = str(query)

        seeds, _ = self.resolver.find_seeds(query_str)
        if not seeds:
            return []

        # Aggregate chunks from each seed; track score (n_seeds_touching)
        chunk_scores: dict[str, dict] = {}
        for sid in seeds:
            cids = self.loader.entity_to_chunks.get(sid, [])
            for cid in cids:
                if cid in chunk_scores:
                    chunk_scores[cid]["score"] += 1
                    chunk_scores[cid]["seeds"].append(sid)
                else:
                    chunk_scores[cid] = {"score": 1, "seeds": [sid]}

        # Build NodeWithScore list
        results = []
        for cid, info in sorted(chunk_scores.items(), key=lambda x: -x[1]["score"]):
            chunk = self.loader.chunks_by_id.get(cid)
            if not chunk:
                continue
            text_node = TextNode(
                text=chunk["text"],
                id_=cid,
                metadata={
                    "doc_name": chunk.get("doc_name", ""),
                    "source": "kg_channel",
                    "n_seed_hits": info["score"],
                    "seeds": info["seeds"],
                },
            )
            # Normalize score to [0,1]
            score = min(1.0, info["score"] / 5.0)
            results.append(NodeWithScore(node=text_node, score=score))
            if len(results) >= self.top_k:
                break

        return results

    def _retrieve(self, query):
        # LlamaIndex BaseRetriever uses _retrieve internally
        return self.retrieve(query)


# ─── Helper: build KG channel from loader ────────────────────────────

def build_kg_retriever(loader, top_k: int = 15):
    """Build KG channel retriever (B's third channel)."""
    from src.rag.entity_seed_resolver import EntitySeedResolver
    resolver = EntitySeedResolver(loader)
    return KGEntityToChunksRetriever(loader, resolver, similarity_top_k=top_k)
