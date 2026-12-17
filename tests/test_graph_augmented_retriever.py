"""
Testes do GraphAugmentedRetriever (fusão RRF).
Executar: pytest tests/test_graph_augmented_retriever.py -v
"""
import pytest
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from src.rag.graph_augmented_retriever import GraphAugmentedRetriever


class DummyRetriever(BaseRetriever):
    """Retriever fake que devolve nodes pré-definidos."""

    def __init__(self, nodes: list):
        super().__init__()
        self._nodes = nodes

    def _retrieve(self, query_bundle: QueryBundle):
        return list(self._nodes)


def _mknode(nid: str, text: str = "", score: float = 0.5) -> NodeWithScore:
    node = TextNode(text=text or f"text of {nid}", id_=nid)
    return NodeWithScore(node=node, score=score)


# ═══════════════════════════════════════════════════════════════
# RRF math
# ═══════════════════════════════════════════════════════════════

class TestRRFMath:

    def test_single_retriever_preserves_order(self):
        r = DummyRetriever([_mknode("a"), _mknode("b"), _mknode("c")])
        fusor = GraphAugmentedRetriever({"x": r}, k=60)
        result = fusor.retrieve("q")
        assert [n.node.id_ for n in result] == ["a", "b", "c"]

    def test_rrf_top_rank_dominates(self):
        """Doc no rank 1 em TODOS canais deve superar doc em ranks piores."""
        r1 = DummyRetriever([_mknode("top"), _mknode("mid"), _mknode("low")])
        r2 = DummyRetriever([_mknode("top"), _mknode("other1"), _mknode("other2")])
        r3 = DummyRetriever([_mknode("top"), _mknode("other3"), _mknode("other4")])
        fusor = GraphAugmentedRetriever({"a": r1, "b": r2, "c": r3}, k=60)
        result = fusor.retrieve("q")
        assert result[0].node.id_ == "top"
        # Score de "top" = 3 * (1 / (60 + 1)) ≈ 0.0492
        expected = 3 * (1 / 61)
        assert abs(result[0].score - expected) < 1e-4

    def test_multi_channel_beats_single_channel(self):
        """Doc em 2 canais (ambos rank 2) supera doc em 1 canal (rank 1)."""
        r1 = DummyRetriever([_mknode("solo"), _mknode("common")])
        r2 = DummyRetriever([_mknode("x"), _mknode("common")])
        fusor = GraphAugmentedRetriever({"a": r1, "b": r2}, k=60)
        result = fusor.retrieve("q")
        # common: 1/62 + 1/62 = 2/62 ≈ 0.0323
        # solo:   1/61             ≈ 0.0164
        ids = [n.node.id_ for n in result]
        assert ids.index("common") < ids.index("solo")

    def test_weights_shift_ranking(self):
        r1 = DummyRetriever([_mknode("a"), _mknode("b")])
        r2 = DummyRetriever([_mknode("b"), _mknode("a")])
        # Sem peso: empate
        fusor = GraphAugmentedRetriever({"r1": r1, "r2": r2}, k=60)
        result_uniform = fusor.retrieve("q")
        # Scores iguais
        assert result_uniform[0].score == pytest.approx(result_uniform[1].score)

        # Peso grande no r1 → a vira 1º
        fusor_w = GraphAugmentedRetriever(
            {"r1": r1, "r2": r2}, weights={"r1": 10.0, "r2": 1.0}, k=60,
        )
        result_w = fusor_w.retrieve("q")
        assert result_w[0].node.id_ == "a"

    def test_top_n_cap(self):
        r1 = DummyRetriever([_mknode(f"n{i}") for i in range(50)])
        fusor = GraphAugmentedRetriever({"a": r1}, top_n=10)
        result = fusor.retrieve("q")
        assert len(result) == 10

    def test_empty_retriever_does_not_crash(self):
        r1 = DummyRetriever([_mknode("a")])
        r_empty = DummyRetriever([])
        fusor = GraphAugmentedRetriever({"a": r1, "empty": r_empty})
        result = fusor.retrieve("q")
        assert len(result) == 1
        assert result[0].node.id_ == "a"

    def test_exception_in_retriever_degrades_gracefully(self):
        class Broken(BaseRetriever):
            def _retrieve(self, qb):
                raise RuntimeError("boom")

        r1 = DummyRetriever([_mknode("a"), _mknode("b")])
        fusor = GraphAugmentedRetriever({"ok": r1, "bad": Broken()})
        result = fusor.retrieve("q")
        assert len(result) == 2
        assert {n.node.id_ for n in result} == {"a", "b"}


class TestConstruction:

    def test_requires_at_least_one_retriever(self):
        with pytest.raises(ValueError):
            GraphAugmentedRetriever({})

    def test_default_weights_are_uniform(self):
        r = DummyRetriever([_mknode("a")])
        fusor = GraphAugmentedRetriever({"x": r, "y": r})
        assert fusor.weights == {"x": 1.0, "y": 1.0}

    def test_partial_weights_filled_with_default(self):
        r = DummyRetriever([_mknode("a")])
        fusor = GraphAugmentedRetriever(
            {"x": r, "y": r, "z": r},
            weights={"x": 2.0},
        )
        assert fusor.weights == {"x": 2.0, "y": 1.0, "z": 1.0}


class TestMetadata:

    def test_fusion_channels_in_metadata(self):
        r1 = DummyRetriever([_mknode("a"), _mknode("b")])
        r2 = DummyRetriever([_mknode("a"), _mknode("c")])
        fusor = GraphAugmentedRetriever({"chan1": r1, "chan2": r2})
        result = fusor.retrieve("q")
        a_node = next(n for n in result if n.node.id_ == "a")
        assert set(a_node.node.metadata["fusion_channels"]) == {"chan1", "chan2"}

    def test_fusion_ranks_recorded(self):
        r1 = DummyRetriever([_mknode("a"), _mknode("b")])
        r2 = DummyRetriever([_mknode("c"), _mknode("a"), _mknode("b")])
        fusor = GraphAugmentedRetriever({"c1": r1, "c2": r2})
        result = fusor.retrieve("q")
        a_node = next(n for n in result if n.node.id_ == "a")
        ranks = a_node.node.metadata["fusion_ranks"]
        assert ranks["c1"] == 1
        assert ranks["c2"] == 2


class TestIntrospection:

    def test_retrieve_with_trace_returns_per_channel(self):
        r1 = DummyRetriever([_mknode("a")])
        r2 = DummyRetriever([_mknode("a"), _mknode("b")])
        fusor = GraphAugmentedRetriever({"c1": r1, "c2": r2})
        trace = fusor.retrieve_with_trace("q")
        assert "c1" in trace["per_channel"]
        assert "c2" in trace["per_channel"]
        assert len(trace["fused"]) == 2


class TestAblationScenarios:
    """Simula configs A/B/C do plano."""

    def test_config_A_baseline(self):
        """A: só BM25 + Vector."""
        bm25 = DummyRetriever([_mknode("doc1"), _mknode("doc2")])
        vec = DummyRetriever([_mknode("doc1"), _mknode("doc3")])
        fusor = GraphAugmentedRetriever({"bm25": bm25, "vector": vec})
        result = fusor.retrieve("q")
        ids = [n.node.id_ for n in result]
        assert "doc1" in ids  # em ambos → top

    def test_config_B_with_graph(self):
        """B: + graph (sem facts)."""
        bm25 = DummyRetriever([_mknode("doc1"), _mknode("doc2")])
        vec = DummyRetriever([_mknode("doc1"), _mknode("doc3")])
        graph = DummyRetriever([_mknode("doc4")])  # doc exclusivo do graph
        fusor = GraphAugmentedRetriever(
            {"bm25": bm25, "vector": vec, "graph": graph}
        )
        result = fusor.retrieve("q")
        ids = [n.node.id_ for n in result]
        assert "doc4" in ids  # graph trouxe novo documento
