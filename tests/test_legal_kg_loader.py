"""Tests for LegalKGLoader."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import LegalKGLoader


@pytest.fixture(scope="module")
def loader():
    return LegalKGLoader()


def test_loads_layers(loader):
    assert loader.version == "legal_kg_v1"
    assert len(loader.chunks) > 0
    assert len(loader.clean_triples) > 0
    assert len(loader.nodes) > 0
    assert len(loader.edges) > 0
    assert len(loader.communities) > 0
    assert len(loader.community_reports) > 0


def test_node_and_edge_indexes(loader):
    n = loader.nodes[0]
    assert loader.node_by_id[n["node_id"]] == n
    if "node_short_id" in n:
        assert loader.node_by_short_id[n["node_short_id"]] == n

    e = loader.edges[0]
    assert loader.edge_by_id[e["edge_id"]] == e
    if "edge_short_id" in e:
        assert loader.edge_by_short_id[e["edge_short_id"]] == e


def test_alias_lookup_resolves_known_form(loader):
    # `art 6 eu` é canonical; deve resolver via canonical e via alias `article 6 eu`
    canon_id_canonical = loader.lookup_canonical("art 6 eu")
    canon_id_alias = loader.lookup_canonical("article 6 eu")
    assert canon_id_canonical is not None
    assert canon_id_canonical == canon_id_alias


def test_chunks_for_entity_returns_full_chunks(loader):
    # Pick first entity with non-empty chunks
    entity_id = next(eid for eid, cids in loader.entity_to_chunks.items() if cids)
    chunks = loader.chunks_for_entity(entity_id)
    assert len(chunks) > 0
    assert all("text" in c and "chunk_id" in c for c in chunks)


def test_edges_for_node(loader):
    # First node with degree > 0
    n = next(n for n in loader.nodes if n.get("degree", 0) > 0)
    edges = loader.edges_for_node(n["node_id"])
    assert len(edges) > 0
    assert all(e["source"] == n["node_id"] or e["target"] == n["node_id"] for e in edges)


def test_communities_for_node_returns_hierarchy(loader):
    n = loader.nodes[0]
    comms = loader.communities_for_node(n["node_id"])
    # Every node should be in at least one community at level 0
    assert len(comms) >= 1
    assert all("level" in c for c in comms)


def test_reports_for_node(loader):
    # Pick a node from a community with a report (size >= 3)
    comm_with_report = next(
        c for c in loader.communities
        if c["community_id"] in loader.report_by_community_id
    )
    nid = comm_with_report["node_ids"][0]
    reports = loader.reports_for_node(nid)
    assert any(r["community_id"] == comm_with_report["community_id"] for r in reports)


def test_query_lookup(loader):
    # First local test query
    qs = loader.queries["local"]["test"]
    assert len(qs) > 0
    qid = qs[0]["query_id"]
    q = loader.get_query(qid)
    assert q is not None
    assert q["_benchmark"] == "local"
    assert q["_split"] == "test"


def test_summary_runs(loader):
    s = loader.summary()
    assert "LegalKGLoader" in s
    assert "L1:" in s and "L5:" in s
