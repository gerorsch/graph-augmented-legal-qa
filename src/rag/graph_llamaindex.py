"""
Wrapper LlamaIndex do GraphRetriever.

Expõe o retrieval simbólico via `BaseRetriever` do LlamaIndex, retornando
`NodeWithScore[TextNode]` compatíveis com o reranker (BGE) e o pipeline
de geração do LQ-RAG.

Dois tipos de nós emitidos:

1. **DocChunk nodes** — chunks reais do corpus (mesmos que o FAISS retorna)
   com `source="graph"` no metadata. Score do grafo preservado.

2. **Graph-fact nodes** (Opção A do plano) — nó textual sintético contendo
   os facts do grafo relevantes à query, formatado como texto linear.
   Permite ao LLM ver a estrutura do grafo junto dos chunks de BM25/Vector.

Uso:
    from src.rag.graph_llamaindex import GraphLlamaIndexRetriever

    retriever = GraphLlamaIndexRetriever(graph_retriever, include_facts=True)
    nodes = retriever.retrieve("How does strict scrutiny apply?")
    # `nodes: List[NodeWithScore]` prontos pra reranker/LLM do LQ-RAG
"""
from __future__ import annotations

import hashlib
from typing import List

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from src.rag.graph_retriever import GraphFact, GraphRetriever


# Score fixo atribuído a graph-fact nodes. Valor relativamente alto (0.85)
# pra que, no RRF downstream, os facts não sejam descartados — mas abaixo
# de 1.0 pra não dominar chunks realmente de alta relevância.
GRAPH_FACT_NODE_SCORE = 0.85

# Cap de facts no pseudo-node pra não inundar contexto
MAX_FACTS_IN_NODE = 12


class GraphLlamaIndexRetriever(BaseRetriever):
    """Wrapper LlamaIndex do GraphRetriever.

    Args:
        graph_retriever: instância de GraphRetriever configurada
        include_facts: se True, adiciona um nó sintético com os facts
            do grafo. Se False, só retorna chunks reais.
        fact_node_score: score atribuído ao fact-node no ranking.
    """

    def __init__(
        self,
        graph_retriever: GraphRetriever,
        include_facts: bool = True,
        fact_node_score: float = GRAPH_FACT_NODE_SCORE,
    ):
        super().__init__()
        self.graph_retriever = graph_retriever
        self.include_facts = include_facts
        self.fact_node_score = fact_node_score

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        query = query_bundle.query_str
        result = self.graph_retriever.retrieve(query)

        nodes: List[NodeWithScore] = []

        # 1. Chunks reais (DocChunk nodes)
        for chunk in result.chunks:
            text_node = TextNode(
                text=chunk.text,
                id_=chunk.chunk_id,
                metadata={
                    "doc_name": chunk.doc_name,
                    "source": "graph",
                    "seed_hits": list(chunk.seed_hits),
                    "path_distance": chunk.path_distance,
                },
                excluded_llm_metadata_keys=["seed_hits", "path_distance"],
                excluded_embed_metadata_keys=[
                    "source", "seed_hits", "path_distance",
                ],
            )
            nodes.append(NodeWithScore(node=text_node, score=chunk.score))

        # 2. Graph facts node (sintético) — Opção A do plano
        if self.include_facts and result.facts:
            fact_text = self._format_facts(result.facts, query)
            fact_id = self._fact_node_id(query, result.facts)
            fact_node = TextNode(
                text=fact_text,
                id_=fact_id,
                metadata={
                    "source": "graph_facts",
                    "num_facts": len(result.facts),
                    "seeds": list(result.seeds),
                },
                excluded_llm_metadata_keys=["source", "num_facts", "seeds"],
                excluded_embed_metadata_keys=["source", "num_facts", "seeds"],
            )
            nodes.append(NodeWithScore(node=fact_node, score=self.fact_node_score))

        return nodes

    # ═══════════════════════════════════════════════════════════════
    # Formatação de facts
    # ═══════════════════════════════════════════════════════════════

    def _format_facts(self, facts: List[GraphFact], query: str) -> str:
        """
        Formata os facts como pseudo-chunk textual.

        Formato pensado pra o LLM: introdução contextual + lista legível,
        com tipos de entidade visíveis pra desambiguar termos homônimos
        (ex: "fourth amendment" como Statute vs LegalDoctrine).
        """
        lines = [
            "Graph facts retrieved from the legal knowledge graph, "
            "structurally related to the query:",
            "",
        ]
        facts = facts[:MAX_FACTS_IN_NODE]

        for i, f in enumerate(facts, 1):
            # "[Type] subject --RELATION--> [Type] object"
            line = (
                f"  {i}. [{f.subject_type}] {f.subject} "
                f"--{f.relation}--> "
                f"[{f.object_type}] {f.object}"
            )
            lines.append(line)

        # Dica de interpretação pro LLM
        lines.append("")
        lines.append(
            "These facts represent verified legal relationships extracted "
            "from the source textbooks and may help ground the answer."
        )
        return "\n".join(lines)

    @staticmethod
    def _fact_node_id(query: str, facts: list) -> str:
        """ID determinístico baseado em query + facts (útil pra cache/dedup)."""
        fact_keys = "|".join(
            f"{f.subject}:{f.relation}:{f.object}" for f in facts[:MAX_FACTS_IN_NODE]
        )
        h = hashlib.md5(f"{query}|{fact_keys}".encode()).hexdigest()[:12]
        return f"graph_facts:{h}"
