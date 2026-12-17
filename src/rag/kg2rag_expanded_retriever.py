"""V6: KG2RAG-style graph-guided orphan expansion retriever.

Inspired by KG2RAG (Wu et al., NAACL 2025), adapted for our legal corpus
with two complementary expansion mechanisms and a hub-degree penalty.

Pipeline:

    query
      → base retrieval (RRF over BM25 + vector + KG channel)
      → top-k_seed = 10 chunks
      → for each seed chunk: extract entities (Layer 3 chunk_mentions)
      → filter hub entities (degree >= hub_threshold)
      → Form 1 — collect chunks sharing entities with seeds (entity overlap)
      → Form 2 — collect chunks linked via 1-hop KG neighbors of seed entities
      → score candidates: alpha*overlap + (1-alpha)*overlap_extended - beta*hub_count
      → cap at max_expanded_total chunks
      → return seed_chunks + expanded_chunks (≤ 20 total)
      → reranker bge-large picks top-3
      → LLM

V6 is intentionally non-parametric: zero learnable parameters. It is a
deterministic, explainable baseline against which any future GNN-based
variant must justify its complexity. See `v6_design.md` for the full
pre-registered hypotheses.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Set, Tuple

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode


# Audit metadata fields produced by V6 — excluded from LLM/embed rendering
# so that the LLM never sees expansion bookkeeping in its prompt.
V6_AUDIT_KEYS = [
    "chunk_id",
    "doc_name",
    "source",
    "v6_expanded",
    "v6_overlap",
    "v6_overlap_extended",
    "v6_hub_count",
    "v6_score",
    "v6_via_entities_form1",
    "v6_via_entities_form2",
    "v6_form_contribution",
]


class KG2RAGExpandedRetriever(BaseRetriever):
    """V6 retriever wrapper: expands seed chunks via entity overlap + 1-hop
    KG neighbors, with hub-degree penalty.

    Design goals:
    - never emit a synthesized pseudo-node (only real chunks);
    - preserve seed chunks in the candidate pool with their original score;
    - add expansion candidates with a separate (configurable) score so the
      reranker can decide;
    - record per-chunk telemetry for the rescue counter
      (`v6_orphans_in_top_3` is computed downstream from these flags).
    """

    def __init__(
        self,
        base_retriever,
        loader,
        max_seeds: int = 10,
        max_entities_per_seed: int = 5,
        max_neighbors_per_entity: int = 3,
        max_chunks_per_entity: int = 3,
        max_expanded_total: int = 10,
        hub_threshold: int = 20,
        alpha: float = 0.5,
        beta: float = 0.1,
        expansion_seed_score: float = 0.78,
    ):
        super().__init__()
        self.base = base_retriever
        self.loader = loader
        self.max_seeds = max_seeds
        self.max_entities_per_seed = max_entities_per_seed
        self.max_neighbors_per_entity = max_neighbors_per_entity
        self.max_chunks_per_entity = max_chunks_per_entity
        self.max_expanded_total = max_expanded_total
        self.hub_threshold = hub_threshold
        self.alpha = alpha
        self.beta = beta
        self.expansion_seed_score = expansion_seed_score

    # ─── Public API ────────────────────────────────────────────────────

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        seeds = list(self.base.retrieve(query_bundle))[: self.max_seeds]
        if not seeds:
            return seeds

        seed_ids: Set[str] = {self._chunk_id(n) for n in seeds}
        seed_entities = self._entities_for_chunks(seed_ids)
        seed_entities = self._take_first_n_per_chunk(
            seed_ids, seed_entities, cap=self.max_entities_per_seed
        )
        if not seed_entities:
            return [self._tag_seed(n) for n in seeds]

        non_hub_seeds = self._strip_hubs(seed_entities)

        # Form 2 extension: 1-hop neighbors of non-hub seed entities.
        extended_entities = self._expand_with_neighbors(
            non_hub_seeds, max_per_entity=self.max_neighbors_per_entity
        )

        # Candidate chunks: any chunk reachable via overlap (Form 1) or
        # extended overlap (Form 2). Seed chunks are excluded from the
        # candidate pool — they are already returned with their base score.
        cand_via_form1 = self._chunks_via_entities(
            seed_entities, exclude=seed_ids,
            max_per_entity=self.max_chunks_per_entity,
        )
        cand_via_form2 = self._chunks_via_entities(
            extended_entities, exclude=seed_ids,
            max_per_entity=self.max_chunks_per_entity,
        )

        # Union; track which mechanism reached each candidate (for H_V6_8).
        candidate_ids: Set[str] = set(cand_via_form1) | set(cand_via_form2)
        if not candidate_ids:
            return [self._tag_seed(n) for n in seeds]

        scored = []
        for cid in candidate_ids:
            entities_in_chunk = self.loader.chunks_to_entities.get(cid, set())
            overlap = self._overlap(entities_in_chunk, seed_entities)
            overlap_ext = self._overlap(entities_in_chunk, extended_entities)
            hub_count = sum(
                1 for e in entities_in_chunk
                if self.loader.entity_degree.get(e, 0) >= self.hub_threshold
            )
            score = (
                self.alpha * overlap
                + (1.0 - self.alpha) * overlap_ext
                - self.beta * hub_count
            )
            via_form1 = cid in cand_via_form1
            via_form2 = cid in cand_via_form2
            if via_form1 and via_form2:
                form = "both"
            elif via_form1:
                form = "form1"
            else:
                form = "form2"
            scored.append({
                "cid": cid,
                "score": score,
                "overlap": overlap,
                "overlap_ext": overlap_ext,
                "hub_count": hub_count,
                "form": form,
                "entities": entities_in_chunk,
            })

        scored.sort(key=lambda x: -x["score"])
        scored = scored[: self.max_expanded_total]

        # Build NodeWithScore for each expanded chunk.
        out: List[NodeWithScore] = [self._tag_seed(n) for n in seeds]
        for rec in scored:
            cid = rec["cid"]
            chunk = self.loader.chunks_by_id.get(cid)
            if not chunk:
                continue
            metadata = {
                "chunk_id": cid,
                "doc_name": chunk.get("doc_name", ""),
                "source": "v6_expanded",
                "v6_expanded": True,
                "v6_overlap": float(rec["overlap"]),
                "v6_overlap_extended": float(rec["overlap_ext"]),
                "v6_hub_count": int(rec["hub_count"]),
                "v6_score": float(rec["score"]),
                "v6_form_contribution": rec["form"],
                "v6_via_entities_form1": [
                    e for e in rec["entities"] if e in seed_entities
                ][:5],
                "v6_via_entities_form2": [
                    e for e in rec["entities"]
                    if e in extended_entities and e not in seed_entities
                ][:5],
            }
            node = TextNode(
                text=chunk["text"],
                id_=cid,
                metadata=metadata,
                excluded_llm_metadata_keys=list(V6_AUDIT_KEYS),
                excluded_embed_metadata_keys=list(V6_AUDIT_KEYS),
            )
            out.append(NodeWithScore(node=node, score=self.expansion_seed_score))
        return out

    # ─── Internals ─────────────────────────────────────────────────────

    def _chunk_id(self, node_with_score: NodeWithScore) -> str:
        node = node_with_score.node
        meta = node.metadata or {}
        return meta.get("chunk_id") or meta.get("doc_id") or node.id_

    def _tag_seed(self, n: NodeWithScore) -> NodeWithScore:
        """Tag base-retrieved chunks so downstream telemetry can distinguish
        seed survivors from V6-rescued chunks."""
        meta = dict(n.node.metadata or {})
        meta.setdefault("chunk_id", self._chunk_id(n))
        meta["v6_expanded"] = False
        return NodeWithScore(node=n.node, score=n.score)

    def _entities_for_chunks(self, chunk_ids: Iterable[str]) -> Set[str]:
        out: Set[str] = set()
        for cid in chunk_ids:
            ents = self.loader.chunks_to_entities.get(cid, set())
            out |= ents
        return out

    def _take_first_n_per_chunk(
        self,
        chunk_ids: Iterable[str],
        all_entities: Set[str],
        cap: int,
    ) -> Set[str]:
        """Cap the entity set so a single dense chunk doesn't blow up the
        seed-entity universe. Order is the order entities appear in
        chunks_to_entities (set ordering is implementation-defined, but
        within a single Python session it is stable for our purposes)."""
        out: Set[str] = set()
        for cid in chunk_ids:
            ents = list(self.loader.chunks_to_entities.get(cid, set()))[:cap]
            out.update(ents)
        return out & all_entities  # intersect to keep only valid entities

    def _strip_hubs(self, entities: Set[str]) -> Set[str]:
        return {
            e for e in entities
            if self.loader.entity_degree.get(e, 0) < self.hub_threshold
        }

    def _expand_with_neighbors(
        self,
        seed_entities: Set[str],
        max_per_entity: int,
    ) -> Set[str]:
        """Form 2 — 1-hop graph traversal over edges_enriched."""
        out: Set[str] = set(seed_entities)
        for e in seed_entities:
            neighbors = self.loader.entity_neighbors.get(e, set())
            # Filter hubs from neighbors too
            non_hub_neighbors = [
                n for n in neighbors
                if self.loader.entity_degree.get(n, 0) < self.hub_threshold
            ]
            out.update(non_hub_neighbors[:max_per_entity])
        return out

    def _chunks_via_entities(
        self,
        entities: Set[str],
        exclude: Set[str],
        max_per_entity: int,
    ) -> Dict[str, Set[str]]:
        """Map chunk_id → set of source entities that reached it."""
        out: Dict[str, Set[str]] = defaultdict(set)
        for e in entities:
            cids = self.loader.entity_to_chunks.get(e, [])[:max_per_entity]
            for cid in cids:
                if cid in exclude:
                    continue
                out[cid].add(e)
        return out

    def _overlap(self, entities_in_chunk: Set[str], reference: Set[str]) -> float:
        if not reference:
            return 0.0
        return len(entities_in_chunk & reference) / len(reference)


__all__ = ["KG2RAGExpandedRetriever", "V6_AUDIT_KEYS"]
