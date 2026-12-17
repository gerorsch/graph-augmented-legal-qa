"""
Testes do GraphLlamaIndexRetriever.
Executar: pytest tests/test_graph_llamaindex.py -v
"""
import json

import pytest
from llama_index.core.schema import NodeWithScore, TextNode

from src.rag.graph_llamaindex import GraphLlamaIndexRetriever
from src.rag.graph_retriever import GraphRetriever
from src.rag.graph_store import GraphStore


@pytest.fixture
def toy_retriever(tmp_path):
    """GraphRetriever sobre grafo mínimo (reutiliza fixture parecida)."""
    chunks = [
        {"chunk_id": "c1",
         "text": "Strict scrutiny requires a compelling government interest.",
         "doc_name": "const.pdf"},
        {"chunk_id": "c2",
         "text": "Race triggers strict scrutiny under equal protection.",
         "doc_name": "const.pdf"},
    ]
    triples = [
        {"subject": "strict scrutiny", "subject_type": "StandardOfReview",
         "relation": "HAS_ELEMENT", "object": "compelling government interest",
         "object_type": "LegalElement", "evidence": "requires compelling interest",
         "source_chunk_id": "c1", "source_doc": "const.pdf"},
        {"subject": "race", "subject_type": "SuspectClassification",
         "relation": "TRIGGERS_STANDARD", "object": "strict scrutiny",
         "object_type": "StandardOfReview", "evidence": "race triggers SS",
         "source_chunk_id": "c2", "source_doc": "const.pdf"},
        {"subject": "chunk:c2", "subject_type": "DocChunk",
         "relation": "REFERENCES_STATUTE", "object": "equal protection clause",
         "object_type": "Statute", "evidence": "equal protection clause",
         "source_chunk_id": "c2", "source_doc": "const.pdf"},
    ]
    chunks_file = tmp_path / "chunks.jsonl"
    triples_file = tmp_path / "triples.jsonl"
    with open(chunks_file, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    with open(triples_file, "w") as f:
        for t in triples:
            f.write(json.dumps(t) + "\n")

    store = GraphStore(chunks_file, triples_file)
    return GraphRetriever(store)


class TestBasicBehavior:

    def test_returns_node_with_score_list(self, toy_retriever):
        wrapper = GraphLlamaIndexRetriever(toy_retriever)
        nodes = wrapper.retrieve("strict scrutiny")
        assert isinstance(nodes, list)
        assert all(isinstance(n, NodeWithScore) for n in nodes)

    def test_node_is_textnode(self, toy_retriever):
        wrapper = GraphLlamaIndexRetriever(toy_retriever)
        nodes = wrapper.retrieve("strict scrutiny")
        assert all(isinstance(n.node, TextNode) for n in nodes)

    def test_scores_are_valid(self, toy_retriever):
        wrapper = GraphLlamaIndexRetriever(toy_retriever)
        nodes = wrapper.retrieve("strict scrutiny")
        for n in nodes:
            assert 0 <= n.score <= 1.0

    def test_empty_query_returns_empty_list(self, toy_retriever):
        wrapper = GraphLlamaIndexRetriever(toy_retriever)
        nodes = wrapper.retrieve("xyzzy no match")
        assert nodes == []


class TestGraphFactsNode:

    def test_facts_node_included_by_default(self, toy_retriever):
        wrapper = GraphLlamaIndexRetriever(toy_retriever, include_facts=True)
        nodes = wrapper.retrieve("strict scrutiny")
        fact_nodes = [n for n in nodes if n.node.metadata.get("source") == "graph_facts"]
        assert len(fact_nodes) == 1, "Deve haver exatamente 1 fact node"

    def test_facts_node_excluded_when_disabled(self, toy_retriever):
        wrapper = GraphLlamaIndexRetriever(toy_retriever, include_facts=False)
        nodes = wrapper.retrieve("strict scrutiny")
        assert not any(n.node.metadata.get("source") == "graph_facts" for n in nodes)

    def test_facts_node_id_deterministic(self, toy_retriever):
        wrapper = GraphLlamaIndexRetriever(toy_retriever, include_facts=True)
        nodes1 = wrapper.retrieve("strict scrutiny")
        nodes2 = wrapper.retrieve("strict scrutiny")
        id1 = next(n.node.id_ for n in nodes1 if n.node.metadata.get("source") == "graph_facts")
        id2 = next(n.node.id_ for n in nodes2 if n.node.metadata.get("source") == "graph_facts")
        assert id1 == id2, "ID do fact-node deve ser determinístico pra cache"

    def test_facts_node_text_contains_relations(self, toy_retriever):
        wrapper = GraphLlamaIndexRetriever(toy_retriever, include_facts=True)
        nodes = wrapper.retrieve("strict scrutiny")
        fact = next(n for n in nodes if n.node.metadata.get("source") == "graph_facts")
        text = fact.node.text.lower()
        assert "graph facts" in text
        assert "strict scrutiny" in text

    def test_facts_node_no_facts_no_node(self, toy_retriever):
        """Se query não produz facts, não cria o nó."""
        wrapper = GraphLlamaIndexRetriever(toy_retriever, include_facts=True)
        nodes = wrapper.retrieve("xyzzy")
        assert not any(n.node.metadata.get("source") == "graph_facts" for n in nodes)


class TestMetadata:

    def test_chunks_have_source_graph(self, toy_retriever):
        wrapper = GraphLlamaIndexRetriever(toy_retriever)
        nodes = wrapper.retrieve("strict scrutiny")
        chunks = [n for n in nodes if n.node.metadata.get("source") == "graph"]
        assert len(chunks) > 0
        for c in chunks:
            assert "doc_name" in c.node.metadata
            assert "seed_hits" in c.node.metadata
            assert "path_distance" in c.node.metadata

    def test_chunk_text_preserved(self, toy_retriever):
        wrapper = GraphLlamaIndexRetriever(toy_retriever)
        nodes = wrapper.retrieve("strict scrutiny")
        chunk_node = next(
            n for n in nodes if n.node.metadata.get("source") == "graph"
        )
        # O texto do chunk toy foi preservado
        assert "strict scrutiny" in chunk_node.node.text.lower()

    def test_chunk_id_equals_node_id(self, toy_retriever):
        """Fundamental: o id_ do TextNode é o chunk_id, mesmo formato do FAISS."""
        wrapper = GraphLlamaIndexRetriever(toy_retriever)
        nodes = wrapper.retrieve("strict scrutiny")
        chunk_node = next(
            n for n in nodes if n.node.metadata.get("source") == "graph"
        )
        assert chunk_node.node.id_ in ("c1", "c2")


class TestCompatibilityWithLQRAG:
    """Checks que o wrapper cumpre o contrato do BaseRetriever do LQ-RAG."""

    def test_retrieve_accepts_string(self, toy_retriever):
        """LlamaIndex BaseRetriever.retrieve aceita string OU QueryBundle."""
        wrapper = GraphLlamaIndexRetriever(toy_retriever)
        nodes = wrapper.retrieve("strict scrutiny")
        assert len(nodes) > 0

    def test_node_ids_unique(self, toy_retriever):
        """Dedup downstream (RRF) requer ids únicos."""
        wrapper = GraphLlamaIndexRetriever(toy_retriever)
        nodes = wrapper.retrieve("strict scrutiny")
        ids = [n.node.id_ for n in nodes]
        assert len(ids) == len(set(ids))
