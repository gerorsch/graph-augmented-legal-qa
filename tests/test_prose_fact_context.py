"""Tests for ProseFactContext."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import LegalKGLoader
from src.rag.entity_seed_resolver import EntitySeedResolver
from src.rag.prose_fact_context import ProseFactContext


@pytest.fixture(scope="module")
def loader():
    return LegalKGLoader()


@pytest.fixture(scope="module")
def context(loader):
    return ProseFactContext(loader)


def test_build_with_known_seed(loader, context):
    # Use art 6 eu (seed populoso, 17 edges)
    canonical = loader.lookup_canonical("art 6 eu")
    assert canonical is not None
    text, records = context.build([canonical], max_facts=5)
    assert text  # non-empty
    assert len(records) <= 5
    assert all("edge_id" in r for r in records)
    assert all("fact_text" in r for r in records)


def test_build_with_no_seed_returns_empty(loader, context):
    text, records = context.build([], max_facts=5)
    assert text == ""
    assert records == []


def test_build_caps_at_max_facts(loader, context):
    # Hub entity with many edges
    seed_node = max(loader.nodes, key=lambda n: n.get("degree", 0))
    text, records = context.build([seed_node["node_id"]], max_facts=3)
    assert len(records) <= 3


def test_seed_entity_blurb_appears(loader, context):
    canonical = loader.lookup_canonical("art 6 eu")
    text, _ = context.build([canonical])
    assert "Relevant entities" in text


def test_records_have_audit_fields(loader, context):
    canonical = loader.lookup_canonical("art 6 eu")
    _, records = context.build([canonical], max_facts=3)
    if records:
        r = records[0]
        for k in ["fact_text", "edge_id", "source", "relation", "target",
                  "source_chunks", "score"]:
            assert k in r


def test_resolves_query_path_via_seeder(loader, context):
    """Integration: query → seeder → context."""
    resolver = EntitySeedResolver(loader)
    seeds, _ = resolver.find_seeds(
        "What does Article 6 of the EU legislation address?"
    )
    text, records = context.build(seeds, max_facts=5)
    # Should produce something, given Article 6 EU has many edges
    assert text or records  # at least one
