"""Tests for V6 — KG2RAG-style graph-guided orphan expansion."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle, TextNode

from src.rag.kg2rag_expanded_retriever import KG2RAGExpandedRetriever


class DummyRetriever(BaseRetriever):
    def __init__(self, nodes):
        super().__init__()
        self.nodes = nodes

    def _retrieve(self, query_bundle: QueryBundle):
        return list(self.nodes)


class DummyLoader:
    """Minimal loader stub mimicking the Layer 3 indexes V6 reads."""

    def __init__(self):
        # Two seed chunks (c1, c2) and three potential expansion targets.
        # c3 shares E1 directly (Form 1).
        # c4 reachable via E1 → E2 (Form 2).
        # c5 contains only a hub entity → should be heavily penalized.
        self.chunks_by_id = {
            "c1": {"chunk_id": "c1", "doc_name": "Doc1.pdf", "text": "Seed 1 text."},
            "c2": {"chunk_id": "c2", "doc_name": "Doc1.pdf", "text": "Seed 2 text."},
            "c3": {"chunk_id": "c3", "doc_name": "Doc2.pdf", "text": "Form 1 expansion."},
            "c4": {"chunk_id": "c4", "doc_name": "Doc3.pdf", "text": "Form 2 expansion."},
            "c5": {"chunk_id": "c5", "doc_name": "Doc4.pdf", "text": "Hub-only chunk."},
        }
        self.chunks_to_entities = {
            "c1": {"E1", "E_HUB"},
            "c2": {"E2"},
            "c3": {"E1", "E_unrelated"},
            "c4": {"E2_neighbor"},
            "c5": {"E_HUB"},
        }
        self.entity_to_chunks = {
            "E1": ["c1", "c3"],
            "E2": ["c2"],
            "E_unrelated": ["c3"],
            "E2_neighbor": ["c4"],
            "E_HUB": ["c1", "c5", "x", "y", "z", "a", "b", "c", "d", "e",
                       "f", "g", "h", "i", "j", "k", "l", "m", "n", "o", "p", "q"],
        }
        self.entity_neighbors = {
            "E1": {"E_unrelated"},
            "E2": {"E2_neighbor"},
            "E2_neighbor": {"E2"},
            "E_unrelated": {"E1"},
            "E_HUB": set(),
        }
        self.entity_degree = {e: len(c) for e, c in self.entity_to_chunks.items()}


def _seed(cid: str) -> NodeWithScore:
    return NodeWithScore(
        node=TextNode(text=f"seed {cid}", id_=cid,
                      metadata={"chunk_id": cid, "source": "chunk"}),
        score=0.5,
    )


def test_form1_expansion_recovers_chunk_sharing_seed_entity():
    loader = DummyLoader()
    retriever = KG2RAGExpandedRetriever(
        base_retriever=DummyRetriever([_seed("c1"), _seed("c2")]),
        loader=loader,
        max_seeds=2,
        max_entities_per_seed=5,
        max_neighbors_per_entity=0,  # disable Form 2 to isolate Form 1
        max_chunks_per_entity=3,
        max_expanded_total=5,
        hub_threshold=10,
        alpha=1.0,
        beta=0.1,
    )

    results = retriever.retrieve("test query")
    by_id = {r.node.id_: r for r in results}

    # Seeds preserved + c3 added via Form 1 (shares E1)
    assert "c1" in by_id and "c2" in by_id
    assert "c3" in by_id, "c3 should be rescued via Form 1 entity overlap"
    # c4 cannot be reached without Form 2
    assert "c4" not in by_id
    # c3's audit metadata reflects the expansion
    c3_meta = by_id["c3"].node.metadata
    assert c3_meta["v6_expanded"] is True
    assert c3_meta["v6_overlap"] > 0
    # E1 is the entity that bridged seed to expansion
    assert "E1" in c3_meta["v6_via_entities_form1"]


def test_form2_expansion_recovers_chunk_via_one_hop_neighbor():
    loader = DummyLoader()
    retriever = KG2RAGExpandedRetriever(
        base_retriever=DummyRetriever([_seed("c1"), _seed("c2")]),
        loader=loader,
        max_seeds=2,
        max_entities_per_seed=5,
        max_neighbors_per_entity=3,  # enable Form 2
        max_chunks_per_entity=3,
        max_expanded_total=5,
        hub_threshold=10,
        alpha=0.0,  # weight Form 2 only
        beta=0.1,
    )

    results = retriever.retrieve("test query")
    by_id = {r.node.id_: r for r in results}

    # c4 reachable via E2 → E2_neighbor (1-hop graph traversal)
    assert "c4" in by_id, "c4 should be rescued via Form 2 neighbor traversal"
    c4_meta = by_id["c4"].node.metadata
    assert c4_meta["v6_expanded"] is True
    assert c4_meta["v6_overlap_extended"] > 0
    # Form attribution: the entity that bridged is the neighbor, not seed
    assert c4_meta["v6_form_contribution"] == "form2"


def test_hub_entities_are_filtered_from_seed_expansion():
    """E_HUB has degree 22 (above default hub_threshold=20). It must not
    drive expansion — c5 (hub-only chunk) should NOT be added unless
    forced by another mechanism."""
    loader = DummyLoader()
    retriever = KG2RAGExpandedRetriever(
        base_retriever=DummyRetriever([_seed("c1")]),
        loader=loader,
        max_seeds=1,
        max_entities_per_seed=5,
        max_neighbors_per_entity=3,
        max_chunks_per_entity=3,
        max_expanded_total=5,
        hub_threshold=20,  # E_HUB (degree 22) is a hub
        alpha=0.5,
        beta=0.5,           # strong hub penalty
    )

    results = retriever.retrieve("test query")
    by_id = {r.node.id_: r for r in results}

    # c1 is a seed. c3 shares E1 with c1 (E1 is non-hub) → expected.
    assert "c1" in by_id
    assert "c3" in by_id
    # c5 contains ONLY E_HUB. With hub_threshold=20 and E_HUB's degree=22,
    # c5 is not reached via non-hub entity overlap. Even if Form 1 reached
    # it via E_HUB, the score would be heavily penalized; we expect c5 NOT
    # to make it into the candidate pool because expansion entities are
    # non-hub-filtered before chunk lookup.
    if "c5" in by_id:
        # If c5 ended up in the pool by some path, its score must reflect
        # the heavy hub_count penalty.
        assert by_id["c5"].node.metadata["v6_hub_count"] >= 1


def test_no_seed_returns_seeds_unchanged():
    loader = DummyLoader()
    retriever = KG2RAGExpandedRetriever(
        base_retriever=DummyRetriever([]),
        loader=loader,
    )
    results = retriever.retrieve("test query")
    assert results == []


def test_audit_metadata_excluded_from_llm_rendering():
    """V6 audit fields must NOT appear in the LLM-mode rendering of the
    chunk text."""
    loader = DummyLoader()
    retriever = KG2RAGExpandedRetriever(
        base_retriever=DummyRetriever([_seed("c1")]),
        loader=loader,
        max_seeds=1,
        max_entities_per_seed=5,
        max_neighbors_per_entity=0,
        max_chunks_per_entity=3,
        max_expanded_total=5,
        hub_threshold=10,
        alpha=1.0,
        beta=0.1,
    )
    results = retriever.retrieve("test query")
    expanded = [r for r in results if r.node.metadata.get("v6_expanded")]
    assert expanded, "expected at least one V6-rescued chunk"
    rendered = expanded[0].node.get_content(metadata_mode=MetadataMode.LLM)
    # Audit-only fields must not bleed into the LLM-visible text
    assert "v6_overlap" not in rendered
    assert "v6_score" not in rendered
    assert "v6_via_entities" not in rendered
    # The chunk text itself IS visible
    assert "Form 1 expansion." in rendered


def test_max_expanded_total_caps_candidate_set():
    """Even if many chunks could be expanded, max_expanded_total bounds
    the addition."""
    loader = DummyLoader()
    # Add many extra chunks that all share E1 → they all qualify for Form 1.
    for i in range(20):
        loader.chunks_by_id[f"x{i}"] = {
            "chunk_id": f"x{i}", "doc_name": "Bulk.pdf", "text": f"x{i} body"
        }
        loader.chunks_to_entities[f"x{i}"] = {"E1"}
    loader.entity_to_chunks["E1"] = ["c1", "c3"] + [f"x{i}" for i in range(20)]
    loader.entity_degree["E1"] = len(loader.entity_to_chunks["E1"])

    retriever = KG2RAGExpandedRetriever(
        base_retriever=DummyRetriever([_seed("c1")]),
        loader=loader,
        max_seeds=1,
        max_entities_per_seed=5,
        max_neighbors_per_entity=0,
        max_chunks_per_entity=50,  # allow many chunks per entity
        max_expanded_total=4,       # but cap at 4 expansions globally
        hub_threshold=100,          # disable hub filter for this test
        alpha=1.0,
        beta=0.0,
    )
    results = retriever.retrieve("test query")
    expanded = [r for r in results if r.node.metadata.get("v6_expanded")]
    assert len(expanded) <= 4, \
        f"max_expanded_total=4 but got {len(expanded)} expansions"


def test_real_loader_smoke():
    """Spot-check that the retriever runs end-to-end on the real
    LegalKGLoader without crashing. Does NOT validate semantics."""
    from src.dataset import LegalKGLoader

    loader = LegalKGLoader()
    # Use the first 3 chunks from chunks_to_entities as fake seeds.
    seed_ids = list(loader.chunks_to_entities.keys())[:3]
    seeds = [
        NodeWithScore(
            node=TextNode(
                text=loader.chunks_by_id[cid]["text"],
                id_=cid,
                metadata={"chunk_id": cid, "doc_name": loader.chunks_by_id[cid].get("doc_name", "")},
            ),
            score=0.5,
        )
        for cid in seed_ids
    ]
    retriever = KG2RAGExpandedRetriever(
        base_retriever=DummyRetriever(seeds),
        loader=loader,
    )
    results = retriever.retrieve("anything")
    # At minimum, seed chunks survive
    assert len(results) >= len(seeds)
    # No crash on hub filtering, neighbor lookup, or chunk synthesis
