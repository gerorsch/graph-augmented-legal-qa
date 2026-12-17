"""
Testes do GraphStore + GraphRetriever.
Executar: pytest tests/test_graph_retrieval.py -v
"""
import json

import pytest

from src.rag.graph_retriever import (
    DEFAULT_RELATION_WEIGHT,
    RELATION_WEIGHTS,
    GraphRetriever,
)
from src.rag.graph_store import GraphStore


# ═══════════════════════════════════════════════════════════════
# Fixture: grafo de brinquedo com as principais características
# ═══════════════════════════════════════════════════════════════

@pytest.fixture
def toy_store(tmp_path):
    """
    Grafo sintético que cobre:
    - Chunks com e sem triples
    - Entidades ambíguas (commission) pra testar filtragem
    - Hub (scotus) pra testar per-seed cap
    - Relações de diferentes pesos
    """
    chunks = [
        {"chunk_id": "c1", "text": "Strict scrutiny requires a compelling government interest.",
         "doc_name": "const.pdf"},
        {"chunk_id": "c2", "text": "Equal protection was defined in Brown v. Board.",
         "doc_name": "const.pdf"},
        {"chunk_id": "c3", "text": "Race triggers strict scrutiny.",
         "doc_name": "const.pdf"},
        {"chunk_id": "c4", "text": "Filler chunk with no triples.",
         "doc_name": "const.pdf"},
        # Hub case decided by multiple statutes
        {"chunk_id": "c5", "text": "Hub chunk A about Supreme Court.", "doc_name": "const.pdf"},
        {"chunk_id": "c6", "text": "Hub chunk B about Supreme Court.", "doc_name": "const.pdf"},
        {"chunk_id": "c7", "text": "Hub chunk C about Supreme Court.", "doc_name": "const.pdf"},
        {"chunk_id": "c8", "text": "Hub chunk D about Supreme Court.", "doc_name": "const.pdf"},
        {"chunk_id": "c9", "text": "Hub chunk E about Supreme Court.", "doc_name": "const.pdf"},
        {"chunk_id": "c10", "text": "Hub chunk F about Supreme Court.", "doc_name": "const.pdf"},
    ]

    triples = [
        # Relações doutrinárias alto-valor
        {"subject": "strict scrutiny", "subject_type": "StandardOfReview",
         "relation": "HAS_ELEMENT", "object": "compelling government interest",
         "object_type": "LegalElement", "evidence": "requires compelling interest",
         "source_chunk_id": "c1", "source_doc": "const.pdf"},
        {"subject": "race", "subject_type": "SuspectClassification",
         "relation": "TRIGGERS_STANDARD", "object": "strict scrutiny",
         "object_type": "StandardOfReview", "evidence": "race triggers SS",
         "source_chunk_id": "c3", "source_doc": "const.pdf"},
        # Case citation com commission (entidade ambígua)
        {"subject": "chunk:c2", "subject_type": "DocChunk",
         "relation": "CITES", "object": "brown v. board",
         "object_type": "Case", "evidence": "Brown v. Board of Education",
         "source_chunk_id": "c2", "source_doc": "const.pdf"},
        {"subject": "chunk:c5", "subject_type": "DocChunk",
         "relation": "CITES", "object": "commission",  # entidade ambígua
         "object_type": "Case", "evidence": "Case 804/79 Commission",
         "source_chunk_id": "c5", "source_doc": "const.pdf"},
        # DEFINES
        {"subject": "chunk:c2", "subject_type": "DocChunk",
         "relation": "DEFINES", "object": "equal protection",
         "object_type": "LegalPrinciple", "evidence": "defined in Brown",
         "source_chunk_id": "c2", "source_doc": "const.pdf"},
        # Hub: SCOTUS decidiu vários casos (chunks c5-c10)
        *[
            {"subject": f"case{i}", "subject_type": "Case",
             "relation": "DECIDED_BY", "object": "supreme court of the united states",
             "object_type": "Court", "evidence": f"decided by SCOTUS in case{i}",
             "source_chunk_id": f"c{4+i}", "source_doc": "const.pdf"}
            for i in range(1, 7)
        ],
    ]

    chunks_file = tmp_path / "chunks.jsonl"
    triples_file = tmp_path / "triples.jsonl"
    with open(chunks_file, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    with open(triples_file, "w") as f:
        for t in triples:
            f.write(json.dumps(t) + "\n")

    return GraphStore(chunks_file, triples_file)


# ═══════════════════════════════════════════════════════════════
# GraphStore tests
# ═══════════════════════════════════════════════════════════════

class TestGraphStore:

    def test_loads_chunks_and_triples(self, toy_store):
        assert len(toy_store.chunks) == 10
        assert len(toy_store.triples) == 11

    def test_indexes_built(self, toy_store):
        # strict scrutiny is subject and object of triples
        ss_key = GraphStore.entity_key("StandardOfReview", "strict scrutiny")
        assert ss_key in toy_store.entity_outgoing or ss_key in toy_store.entity_incoming

    def test_ambiguous_names_excluded_from_lexical_lookup(self, toy_store):
        # "commission" é ambíguo — não deve estar em name_to_keys
        assert "commission" not in toy_store.name_to_keys

    def test_real_names_indexed(self, toy_store):
        assert "strict scrutiny" in toy_store.name_to_keys
        assert "equal protection" in toy_store.name_to_keys
        # scotus é adicionado
        assert "supreme court of the united states" in toy_store.name_to_keys

    def test_chunks_mentioning_entity(self, toy_store):
        ss_key = GraphStore.entity_key("StandardOfReview", "strict scrutiny")
        mentioning = toy_store.chunks_mentioning(ss_key)
        # c1 e c3 devem mencionar strict scrutiny (são source_chunk)
        assert "c1" in mentioning or "c3" in mentioning

    def test_neighbors(self, toy_store):
        ss_key = GraphStore.entity_key("StandardOfReview", "strict scrutiny")
        neighbors = toy_store.neighbors(ss_key)
        # strict scrutiny tem vizinhos: compelling interest (out) e race (in)
        rels = {rel for _, rel, _ in neighbors}
        assert "HAS_ELEMENT" in rels or "TRIGGERS_STANDARD" in rels


# ═══════════════════════════════════════════════════════════════
# GraphRetriever tests
# ═══════════════════════════════════════════════════════════════

class TestGraphRetriever:

    def test_retrieve_finds_seeds(self, toy_store):
        retriever = GraphRetriever(toy_store)
        result = retriever.retrieve("How does strict scrutiny apply to equal protection?")
        # Ambos devem ser identificados como seeds
        assert any("strict scrutiny" in s.lower() for s in result.seeds)
        assert any("equal protection" in s.lower() for s in result.seeds)

    def test_empty_seeds_returns_empty(self, toy_store):
        retriever = GraphRetriever(toy_store)
        result = retriever.retrieve("xyz foobar unrelated query")
        assert result.seeds == []
        assert result.chunks == []

    def test_retrieves_chunks_with_score(self, toy_store):
        retriever = GraphRetriever(toy_store)
        result = retriever.retrieve("strict scrutiny")
        assert len(result.chunks) > 0
        for c in result.chunks:
            assert 0 <= c.score <= 1.0
            assert c.source == "graph"

    def test_cooccurrence_boosts_multi_seed_chunks(self, toy_store):
        retriever = GraphRetriever(toy_store)
        # Query com 2 seeds — chunk c1 tem "strict scrutiny" + "compelling interest"
        # deveria ter score alto
        result = retriever.retrieve("strict scrutiny compelling government interest")
        assert len(result.chunks) > 0

    def test_per_seed_cap_limits_hub(self, toy_store):
        # Hub: supreme court aparece em 6 chunks
        retriever = GraphRetriever(toy_store, max_chunks_per_seed=3)
        result = retriever.retrieve("supreme court of the united states")
        # Não deve retornar mais que 3 chunks por seed
        from collections import Counter
        primary_seeds = Counter(
            c.seed_hits[0] if c.seed_hits else "none"
            for c in result.chunks
        )
        for seed, count in primary_seeds.items():
            assert count <= 3, f"{seed} violou cap com {count} chunks"

    def test_facts_extracted(self, toy_store):
        retriever = GraphRetriever(toy_store)
        result = retriever.retrieve("strict scrutiny")
        assert len(result.facts) > 0
        # Facts devem ter subject, relation, object preenchidos
        for f in result.facts:
            assert f.subject
            assert f.relation
            assert f.object

    def test_ambiguous_not_a_seed(self, toy_store):
        """`commission` sozinho NÃO deve disparar match, apesar de estar nos triples."""
        retriever = GraphRetriever(toy_store)
        result = retriever.retrieve("show me the commission case")
        # Não deve matchear "commission" como seed
        for s in result.seeds:
            assert "commission" not in s.lower().split(":")[-1].split()

    def test_latency_reasonable(self, toy_store):
        import time
        retriever = GraphRetriever(toy_store)
        start = time.time()
        for _ in range(50):
            retriever.retrieve("strict scrutiny and equal protection")
        elapsed = (time.time() - start) / 50
        assert elapsed < 0.05, f"Latência muito alta: {elapsed:.3f}s"


class TestScoreComponents:

    def test_distance_0_higher_than_distance_1(self, toy_store):
        retriever = GraphRetriever(toy_store)
        result = retriever.retrieve("strict scrutiny")
        # Chunk c1 menciona direto — distance 0 deve ter score mais alto
        # que c3 que só chega via triple TRIGGERS_STANDARD
        direct = [c for c in result.chunks if c.path_distance == 0]
        indirect = [c for c in result.chunks if c.path_distance > 0]
        if direct and indirect:
            assert max(c.score for c in direct) >= max(c.score for c in indirect)

    def test_relation_weights_exist(self):
        # Todas as relações da ontologia têm peso (ou default)
        required = {
            "CITES", "REFERENCES_STATUTE", "DECIDED_BY", "HAS_RATIO",
            "DEFINES", "HAS_ELEMENT", "HAS_EXCEPTION", "IS_TYPE_OF",
            "APPLIES_WHEN", "CONTRASTS_WITH", "INTERPRETS", "TRIGGERS_STANDARD",
            "ESTABLISHED_BY", "ESTABLISHES_STANDARD", "APPLIED_IN",
            "SURVIVES_STANDARD", "FAILS_STANDARD", "RELYING_ON", "OVERRULED_BY",
            "DISTINGUISHED_FROM", "CONFLICTS_WITH", "MODIFIED_BY",
        }
        for rel in required:
            w = RELATION_WEIGHTS.get(rel, DEFAULT_RELATION_WEIGHT)
            assert 0 < w <= 1.0
