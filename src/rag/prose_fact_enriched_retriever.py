"""
Retriever/postprocessor helpers for V5 graph prose facts.

V4's C variant injected prose facts as a standalone pseudo-node before
reranking. The first V5 implementation appended graph rationale text directly
to chunks, which made the final context hard to inspect and exposed graph
metadata to the LLM.

The current V5 shape is stricter:
1. the retriever keeps text chunks clean and can add source chunks cited by
   graph facts to the candidate pool;
2. after the reranker selects the final chunks, a postprocessor builds one
   explicit two-section context:

   Graph context:
   - prose facts only, with no triples, edge IDs, or graph notation.

   Additional text context:
   Text chunk 1:
   ...
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List

from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode


AUDIT_METADATA_KEYS = [
    "chunk_id",
    "doc_name",
    "source",
    "fusion_channels",
    "fusion_ranks",
    "graph_added_from_edge_ids",
    "graph_enriched",
    "graph_fact_count",
    "graph_fact_edge_ids",
    "graph_fact_relations",
    "graph_facts_associated_at_retriever",
    "n_seed_hits",
    "seeds",
    "v5_graph_fact_edge_ids",
    "v5_graph_fact_relations",
    "v5_text_chunk_ids",
    "v5_text_chunk_sources",
    # Audit-only payload that the postprocessor consumes (full fact records).
    # Excluded from LLM/embed rendering so triple notation never leaks.
    "_v5_fact_records",
]


class ProseFactEnrichedChunkRetriever(BaseRetriever):
    """Wrap a retriever and keep graph-linked chunks in the candidate pool.

    Design goals:
    - never emit a standalone prose-facts node;
    - preserve chunk text as primary evidence;
    - optionally add missing source chunks cited by selected graph facts;
    - keep edge IDs and relations in metadata for audit/error analysis, but
      exclude these metadata fields from LLM/embed rendering.
    """

    def __init__(
        self,
        base_retriever,
        loader,
        resolver,
        prose_builder,
        max_facts: int = 8,
        max_facts_per_chunk: int = 2,
        add_missing_source_chunks: bool = True,
        max_added_source_chunks: int = 8,
        added_chunk_score: float = 0.82,
    ):
        super().__init__()
        self.base = base_retriever
        self.loader = loader
        self.resolver = resolver
        self.prose_builder = prose_builder
        self.max_facts = max_facts
        self.max_facts_per_chunk = max_facts_per_chunk
        self.add_missing_source_chunks = add_missing_source_chunks
        self.max_added_source_chunks = max_added_source_chunks
        self.added_chunk_score = added_chunk_score

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        nodes = list(self.base.retrieve(query_bundle))
        seeds, _ = self.resolver.find_seeds(query_bundle.query_str)
        if not seeds:
            return [self._sanitize_node(n, []) for n in nodes]

        _, fact_records = self.prose_builder.build(seeds, max_facts=self.max_facts)
        if not fact_records:
            return [self._sanitize_node(n, []) for n in nodes]

        chunk_to_facts = self._facts_by_chunk(fact_records)
        if not chunk_to_facts:
            return [self._sanitize_node(n, []) for n in nodes]

        if self.add_missing_source_chunks:
            nodes = self._append_missing_source_chunks(nodes, chunk_to_facts)

        return [
            self._sanitize_node(n, chunk_to_facts.get(self._node_chunk_id(n), []))
            for n in nodes
        ]

    def _facts_by_chunk(self, records: Iterable[dict]) -> Dict[str, List[dict]]:
        chunk_to_facts: Dict[str, List[dict]] = defaultdict(list)
        for rec in records:
            for cid in rec.get("source_chunks", []) or []:
                if len(chunk_to_facts[cid]) < self.max_facts_per_chunk:
                    chunk_to_facts[cid].append(rec)
        return dict(chunk_to_facts)

    def _append_missing_source_chunks(
        self,
        nodes: List[NodeWithScore],
        chunk_to_facts: Dict[str, List[dict]],
    ) -> List[NodeWithScore]:
        present = {self._node_chunk_id(n) for n in nodes}
        added = 0
        out = list(nodes)

        for cid, facts in chunk_to_facts.items():
            if added >= self.max_added_source_chunks:
                break
            if cid in present or cid not in self.loader.chunks_by_id:
                continue

            chunk = self.loader.chunks_by_id[cid]
            node = TextNode(
                text=chunk["text"],
                id_=cid,
                metadata={
                    "chunk_id": cid,
                    "doc_name": chunk.get("doc_name", ""),
                    "source": "kg_evidence_chunk",
                    "graph_added_from_edge_ids": [
                        f.get("edge_id") for f in facts if f.get("edge_id")
                    ],
                },
                excluded_llm_metadata_keys=list(AUDIT_METADATA_KEYS),
                excluded_embed_metadata_keys=list(AUDIT_METADATA_KEYS),
            )
            out.append(NodeWithScore(node=node, score=self.added_chunk_score))
            present.add(cid)
            added += 1

        return out

    def _sanitize_node(
        self,
        node_with_score: NodeWithScore,
        facts: List[dict],
    ) -> NodeWithScore:
        original = node_with_score.node
        metadata = dict(original.metadata or {})
        metadata.setdefault("chunk_id", self._node_chunk_id(node_with_score))
        if facts:
            metadata["graph_enriched"] = True
            metadata["graph_fact_edge_ids"] = [
                f.get("edge_id") for f in facts if f.get("edge_id")
            ]
            metadata["graph_fact_relations"] = [
                f.get("relation") for f in facts if f.get("relation")
            ]
            metadata["graph_fact_count"] = len(facts)
            # Attach the full fact records so the postprocessor can render
            # the prose graph block without re-calling resolver/prose_builder.
            # Listed in AUDIT_METADATA_KEYS so it never reaches the LLM.
            metadata["_v5_fact_records"] = list(facts)
        else:
            metadata.setdefault("graph_enriched", False)
            metadata.setdefault("graph_fact_edge_ids", [])
            metadata.setdefault("graph_fact_relations", [])
            metadata.setdefault("graph_fact_count", 0)
            metadata.setdefault("_v5_fact_records", [])

        clean_node = TextNode(
            text=original.text,
            id_=original.id_,
            metadata=metadata,
            excluded_llm_metadata_keys=list(AUDIT_METADATA_KEYS),
            excluded_embed_metadata_keys=list(AUDIT_METADATA_KEYS),
        )
        return NodeWithScore(node=clean_node, score=node_with_score.score)

    @staticmethod
    def _node_chunk_id(node_with_score: NodeWithScore) -> str:
        node = node_with_score.node
        return (
            (node.metadata or {}).get("chunk_id")
            or (node.metadata or {}).get("doc_id")
            or node.id_
        )


class TwoSectionGraphContextPostprocessor(BaseNodePostprocessor):
    """Build the final V5 prompt context after reranking.

    Reads `_v5_fact_records` from each chunk's metadata (set by
    `ProseFactEnrichedChunkRetriever._sanitize_node`). Does NOT re-call the
    seed resolver or prose builder — that work was already done at retrieval
    time. This eliminates a duplicate KG traversal per query.

    Output preserves N nodes (= input N), so the AR/CR/G judge measures the
    same number of context units as A1/B/C/D. The prose-only graph block is
    prepended to the FIRST chunk; the response synthesizer in compact mode
    concatenates all chunks before invoking the LLM, so the LLM sees one
    coherent narrative.
    """

    max_facts: int = 8
    max_facts_per_chunk: int = 2
    graph_heading: str = "Graph context"
    text_section_heading: str = "Additional text context"
    text_chunk_prefix: str = "Text chunk"

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: QueryBundle | None = None,
    ) -> List[NodeWithScore]:
        if not nodes:
            return []

        # Collect facts attached to each chunk by the retriever.
        # Deduplicate by edge_id; cap per-chunk and globally.
        selected: List[dict] = []
        seen_edge_ids: set = set()
        facts_per_chunk: Dict[str, int] = defaultdict(int)
        for node_with_score in nodes:
            chunk_id = self._node_chunk_id(node_with_score)
            attached = (node_with_score.node.metadata or {}).get(
                "_v5_fact_records"
            ) or []
            for record in attached:
                edge_id = record.get("edge_id")
                if edge_id and edge_id in seen_edge_ids:
                    continue
                if facts_per_chunk[chunk_id] >= self.max_facts_per_chunk:
                    break
                selected.append(record)
                if edge_id:
                    seen_edge_ids.add(edge_id)
                facts_per_chunk[chunk_id] += 1
                if len(selected) >= self.max_facts:
                    break
            if len(selected) >= self.max_facts:
                break

        # Build the prose-only graph block (no triples, no edge IDs).
        graph_block = ""
        if selected:
            lines = [f"{self.graph_heading}:"]
            for fact in selected:
                fact_text = self._clean_fact_text(fact.get("fact_text") or "")
                if fact_text:
                    lines.append(f"- {fact_text}")
            graph_block = "\n".join(lines).strip()

        # Preserve N nodes (one per input chunk). Graph context is prepended
        # to the first chunk only; response_synthesizer in compact mode
        # concatenates the remaining chunks for the LLM.
        chunk_ids = [self._node_chunk_id(n) for n in nodes]
        chunk_sources = [
            (n.node.metadata or {}).get("source", "chunk") for n in nodes
        ]
        edge_ids = [f.get("edge_id") for f in selected if f.get("edge_id")]
        relations = [f.get("relation") for f in selected if f.get("relation")]

        out: List[NodeWithScore] = []
        for idx, node_with_score in enumerate(nodes, start=1):
            original = node_with_score.node
            chunk_text_only = original.text.strip()
            text_chunk_block = (
                f"{self.text_chunk_prefix} {idx}:\n{chunk_text_only}"
            )
            if idx == 1 and graph_block:
                # Literal two-section format matches docs/09:
                #   Graph context:
                #   - ...
                #
                #   Additional text context:
                #
                #   Text chunk 1:
                #   <chunk text>
                new_text = (
                    f"{graph_block}\n\n"
                    f"{self.text_section_heading}:\n\n"
                    f"{text_chunk_block}"
                )
            else:
                new_text = text_chunk_block

            # Strip the audit payload from the per-node metadata going forward
            # — the postprocessor has consumed it; the chunk shouldn't carry
            # all fact records into context_chunks output (avoids JSON bloat).
            metadata = dict(original.metadata or {})
            audit_facts_associated = bool(metadata.get("_v5_fact_records"))
            metadata.pop("_v5_fact_records", None)
            metadata.setdefault("chunk_id", chunk_ids[idx - 1])
            metadata.setdefault("source", chunk_sources[idx - 1])
            # S5/M7 fix: distinguish "this node has visible graph rationale
            # in its rendered text" (graph_enriched, post-postprocessor)
            # from "this node had associated facts in the retriever stage"
            # (graph_facts_associated_at_retriever, audit-only). Pre-fix,
            # `graph_enriched` was set by the retriever for every chunk
            # whose source_chunks intersected facts, even though only
            # chunk[0] ever shows the rationale block. Telemetry on the
            # row (n_chunks_enriched) over-counted as a result.
            metadata["graph_facts_associated_at_retriever"] = audit_facts_associated
            if idx == 1 and selected:
                # Only chunk[0] actually carries the rendered graph block.
                metadata["graph_enriched"] = True
                metadata["graph_fact_edge_ids"] = edge_ids
                metadata["graph_fact_relations"] = relations
                metadata["graph_fact_count"] = len(selected)
                metadata["v5_graph_fact_edge_ids"] = edge_ids
                metadata["v5_graph_fact_relations"] = relations
                metadata["v5_text_chunk_ids"] = chunk_ids
                metadata["v5_text_chunk_sources"] = chunk_sources
            else:
                # Override any True set by the retriever — the rendered
                # text on this chunk has no graph block.
                metadata["graph_enriched"] = False
                metadata["graph_fact_count"] = 0
                # M7 fix: ensure v5_text_chunk_ids is populated on every
                # chunk so post-hoc analysis can always recover the full
                # set of contributing chunks per query, not only when
                # chunk[0] happens to carry an enriched payload.
                metadata.setdefault("v5_text_chunk_ids", chunk_ids)
                metadata.setdefault("v5_text_chunk_sources", chunk_sources)

            new_node = TextNode(
                text=new_text,
                id_=original.id_,
                metadata=metadata,
                excluded_llm_metadata_keys=list(AUDIT_METADATA_KEYS),
                excluded_embed_metadata_keys=list(AUDIT_METADATA_KEYS),
            )
            out.append(NodeWithScore(node=new_node, score=node_with_score.score))
        return out

    @staticmethod
    def _clean_fact_text(text: str) -> str:
        text = " ".join(text.strip().split())
        if len(text) > 420:
            text = text[:417].rstrip() + "..."
        return text

    @staticmethod
    def _node_chunk_id(node_with_score: NodeWithScore) -> str:
        node = node_with_score.node
        return (
            (node.metadata or {}).get("chunk_id")
            or (node.metadata or {}).get("doc_id")
            or node.id_
        )


__all__ = [
    "ProseFactEnrichedChunkRetriever",
    "TwoSectionGraphContextPostprocessor",
]
