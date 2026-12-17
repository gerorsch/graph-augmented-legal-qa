"""Tests for the V5 prose-fact enriched chunk retriever."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle, TextNode

from src.rag.prose_fact_enriched_retriever import (
    ProseFactEnrichedChunkRetriever,
    TwoSectionGraphContextPostprocessor,
)


class DummyRetriever(BaseRetriever):
    def __init__(self, nodes):
        super().__init__()
        self.nodes = nodes

    def _retrieve(self, query_bundle: QueryBundle):
        return list(self.nodes)


class DummyResolver:
    def __init__(self, seeds):
        self.seeds = seeds

    def find_seeds(self, query):
        return self.seeds, []


class DummyProseBuilder:
    def __init__(self, records):
        self.records = records

    def build(self, seeds, max_facts=None):
        return "unused prose block", list(self.records[:max_facts])


class DummyLoader:
    chunks_by_id = {
        "c1": {"chunk_id": "c1", "doc_name": "Doc1.pdf", "text": "Primary chunk text."},
        "c2": {"chunk_id": "c2", "doc_name": "Doc1.pdf", "text": "Associated chunk text."},
    }


def _node(cid: str, text: str) -> NodeWithScore:
    return NodeWithScore(
        node=TextNode(text=text, id_=cid, metadata={"chunk_id": cid, "source": "chunk"}),
        score=0.5,
    )


def _fact(source_chunks):
    return {
        "fact_text": "The relation explains why this evidence is relevant.",
        "edge_id": "e_1",
        "source": "Statute:x",
        "relation": "DEFINES",
        "target": "LegalPrinciple:y",
        "source_chunks": source_chunks,
        "score": 1.0,
    }


def test_enriches_existing_chunk_without_standalone_fact_node():
    retriever = ProseFactEnrichedChunkRetriever(
        base_retriever=DummyRetriever([_node("c1", "Primary chunk text.")]),
        loader=DummyLoader(),
        resolver=DummyResolver(["Statute:x"]),
        prose_builder=DummyProseBuilder([_fact(["c1"])]),
        add_missing_source_chunks=False,
    )

    results = retriever.retrieve("What is x?")

    assert [r.node.id_ for r in results] == ["c1"]
    assert "Primary chunk text." in results[0].node.text
    assert "Graph rationale:" not in results[0].node.text
    assert "Statute:x --DEFINES--> LegalPrinciple:y" not in results[0].node.text
    assert results[0].node.metadata["graph_enriched"] is True
    assert results[0].node.metadata["graph_fact_edge_ids"] == ["e_1"]
    assert results[0].node.get_content(metadata_mode=MetadataMode.LLM) == "Primary chunk text."


def test_can_add_missing_source_chunks_from_fact_records():
    retriever = ProseFactEnrichedChunkRetriever(
        base_retriever=DummyRetriever([_node("c1", "Primary chunk text.")]),
        loader=DummyLoader(),
        resolver=DummyResolver(["Statute:x"]),
        prose_builder=DummyProseBuilder([_fact(["c1", "c2"])]),
        add_missing_source_chunks=True,
    )

    results = retriever.retrieve("What is x?")
    by_id = {r.node.id_: r for r in results}

    assert set(by_id) == {"c1", "c2"}
    assert by_id["c2"].node.metadata["source"] == "kg_evidence_chunk"
    assert by_id["c2"].node.metadata["graph_enriched"] is True
    assert "Associated chunk text." in by_id["c2"].node.text
    assert "Graph rationale:" not in by_id["c2"].node.text


def test_no_seed_returns_base_nodes_unchanged():
    base_node = _node("c1", "Primary chunk text.")
    retriever = ProseFactEnrichedChunkRetriever(
        base_retriever=DummyRetriever([base_node]),
        loader=DummyLoader(),
        resolver=DummyResolver([]),
        prose_builder=DummyProseBuilder([_fact(["c1"])]),
    )

    results = retriever.retrieve("What is x?")

    assert [r.node.id_ for r in results] == ["c1"]
    assert results[0].node.text == "Primary chunk text."
    assert "Graph rationale:" not in results[0].node.text


def _node_with_facts(cid: str, text: str, fact_records: list) -> NodeWithScore:
    """Helper that emulates a node already sanitized by the retriever."""
    metadata = {
        "chunk_id": cid,
        "source": "chunk",
        "_v5_fact_records": list(fact_records),
        "graph_enriched": bool(fact_records),
        "graph_fact_edge_ids": [
            f.get("edge_id") for f in fact_records if f.get("edge_id")
        ],
        "graph_fact_relations": [
            f.get("relation") for f in fact_records if f.get("relation")
        ],
        "graph_fact_count": len(fact_records),
    }
    return NodeWithScore(
        node=TextNode(text=text, id_=cid, metadata=metadata),
        score=0.5,
    )


def test_two_section_postprocessor_preserves_n_nodes_and_attaches_graph_to_first():
    """Postprocessor must keep N nodes (one per input chunk) so AR/CR/G judges
    measure the same number of context units as A1/B/C/D. Graph context is
    prepended to the FIRST chunk only; the LLM still sees everything when the
    response synthesizer concatenates them.

    The postprocessor reads `_v5_fact_records` from chunk metadata (set by
    the retriever) and does NOT call resolver/prose_builder again."""
    postprocessor = TwoSectionGraphContextPostprocessor()

    in_nodes = [
        # c2 also has a fact attached at retriever stage (audit) — it should
        # NOT show up as graph_enriched in the postprocessor output, because
        # the postprocessor consolidates the rendered block into chunk[0].
        _node_with_facts("c1", "Primary chunk text.", [_fact(["c1"])]),
        _node_with_facts("c2", "Second chunk text.",
                         [_fact(["c2"])]),  # retriever-stage audit only
        _node("c3", "Third chunk text."),
    ]
    results = postprocessor.postprocess_nodes(in_nodes, query_str="What is x?")

    # N in == N out — preserves CR comparability with A1/B/C
    assert len(results) == 3

    # First node carries the graph context block + its own chunk in the
    # literal two-section format documented in docs/09.
    first = results[0].node
    assert first.text.startswith("Graph context:")
    assert "- The relation explains why this evidence is relevant." in first.text
    # Explicit "Additional text context:" heading must precede the first text
    # chunk, matching the documented contract.
    assert "Additional text context:" in first.text
    # The order must be: Graph context: ... Additional text context: ... Text chunk 1: ...
    graph_idx = first.text.index("Graph context:")
    text_section_idx = first.text.index("Additional text context:")
    text_chunk_idx = first.text.index("Text chunk 1:")
    assert graph_idx < text_section_idx < text_chunk_idx
    assert "Text chunk 1:\nPrimary chunk text." in first.text
    # Triple notation and edge IDs must NOT leak into the LLM-rendered text
    assert "Statute:x --DEFINES--> LegalPrinciple:y" not in first.text
    assert "e_1" not in first.text
    # Audit metadata still carries edge IDs
    assert first.metadata["v5_graph_fact_edge_ids"] == ["e_1"]
    assert first.metadata["graph_enriched"] is True
    # Audit-only payload was consumed by the postprocessor and stripped from
    # the per-node output (avoids JSON bloat in context_chunks).
    assert "_v5_fact_records" not in first.metadata
    # Confirm the LLM-mode rendering (with metadata excluded) returns just the text
    assert first.get_content(metadata_mode=MetadataMode.LLM) == first.text

    # Subsequent nodes carry only their chunk text with the consistent prefix
    second = results[1].node
    third = results[2].node
    assert second.text == "Text chunk 2:\nSecond chunk text."
    assert third.text == "Text chunk 3:\nThird chunk text."

    # S5/M7: graph_enriched is STRICT — only chunk[0] has rendered block.
    # graph_facts_associated_at_retriever is the audit-only flag preserving
    # what the retriever knew before consolidation.
    assert second.metadata["graph_enriched"] is False, \
        "second chunk should have no rendered graph block"
    assert second.metadata["graph_facts_associated_at_retriever"] is True, \
        "second chunk had a fact at retriever stage; audit flag must reflect it"
    assert third.metadata["graph_enriched"] is False
    assert third.metadata["graph_facts_associated_at_retriever"] is False
    # M7: even non-first chunks carry the v5_text_chunk_ids list so post-hoc
    # analysis can always recover the full set of contributing chunks.
    assert second.metadata["v5_text_chunk_ids"] == ["c1", "c2", "c3"]
    assert third.metadata["v5_text_chunk_ids"] == ["c1", "c2", "c3"]


def test_two_section_postprocessor_no_facts_returns_clean_chunks():
    """When no chunk has `_v5_fact_records` attached, postprocessor still
    applies the consistent Text chunk prefix but skips BOTH the Graph
    context block AND the 'Additional text context:' heading — the heading
    only makes sense as a separator between two non-empty sections."""
    postprocessor = TwoSectionGraphContextPostprocessor()

    in_nodes = [_node("c1", "Primary."), _node("c2", "Second.")]
    results = postprocessor.postprocess_nodes(in_nodes, query_str="?")

    assert len(results) == 2
    assert results[0].node.text == "Text chunk 1:\nPrimary."
    assert "Graph context:" not in results[0].node.text
    assert "Additional text context:" not in results[0].node.text
    assert results[1].node.text == "Text chunk 2:\nSecond."


def test_retriever_attaches_fact_records_for_postprocessor_to_consume():
    """End-to-end: retriever attaches `_v5_fact_records` to each enriched
    chunk; postprocessor reads them from metadata. No second call to the
    resolver or prose builder is required."""
    fact = _fact(["c1"])

    class CountingProseBuilder(DummyProseBuilder):
        def __init__(self, records):
            super().__init__(records)
            self.call_count = 0

        def build(self, seeds, max_facts=None):
            self.call_count += 1
            return super().build(seeds, max_facts)

    builder = CountingProseBuilder([fact])
    retriever = ProseFactEnrichedChunkRetriever(
        base_retriever=DummyRetriever([_node("c1", "Primary chunk text.")]),
        loader=DummyLoader(),
        resolver=DummyResolver(["Statute:x"]),
        prose_builder=builder,
        add_missing_source_chunks=False,
    )
    postprocessor = TwoSectionGraphContextPostprocessor()

    retrieved = retriever.retrieve("What is x?")
    assert builder.call_count == 1  # retriever called the builder once

    # Postprocessor reads from metadata only — should NOT hit the builder.
    out = postprocessor.postprocess_nodes(retrieved, query_str="What is x?")
    assert builder.call_count == 1  # still only one call after postprocessing

    assert out[0].node.text.startswith("Graph context:")
    assert (
        "- The relation explains why this evidence is relevant."
        in out[0].node.text
    )
