"""
GraphAugmentedRetriever — fusão Reciprocal Rank Fusion (RRF) de múltiplos
canais de retrieval.

Baseline LQ-RAG:
    BM25 + Vector    (via HybridRetriever com dedup simples)

Nossa versão:
    BM25 + Vector + Graph    (via RRF, pondera rank e não score bruto)

RRF (Cormack et al., SIGIR 2009):

    rrf_score(doc) = Σ_c  w_c / (k + rank_c(doc))

Onde:
    c          = canal (retriever)
    rank_c     = posição (1-indexed) do doc no ranking do canal c
    w_c        = peso opcional do canal (default: 1.0 — uniforme)
    k          = constante (default 60; suaviza variações de rank)

Vantagens:
    - Não precisa calibrar scores entre canais (BM25 vs FAISS cosine vs Graph)
    - Robusto a escalas diferentes
    - Documento que aparece em múltiplos canais recebe score maior
      (favorece consenso sem requerer calibração)

Desativar canais é só não incluir no dict `retrievers` — útil pra ablação
A/B/C:
    A (baseline):  {"bm25": ..., "vector": ...}
    B:             {"bm25": ..., "vector": ..., "graph": ...}
    C:             {"bm25": ..., "vector": ..., "graph": ...}  # graph inclui facts
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle

logger = logging.getLogger(__name__)


class GraphAugmentedRetriever(BaseRetriever):
    """Fusão RRF de múltiplos retrievers.

    Args:
        retrievers: dict {nome: BaseRetriever} — nome é usado em metadata
            e em weights pra distinguir canais.
        weights: dict {nome: float} — pesos opcionais por canal.
            Default: uniforme (1.0 por canal).
        k: constante do RRF. 60 é o default do paper original (Cormack et al.
            SIGIR 2009); k menor = ranks do topo dominam mais.
        top_n: número máximo de nodes retornados após fusão.
    """

    def __init__(
        self,
        retrievers: Dict[str, BaseRetriever],
        weights: Optional[Dict[str, float]] = None,
        k: int = 60,
        top_n: int = 20,
    ):
        super().__init__()
        if not retrievers:
            raise ValueError("GraphAugmentedRetriever requer pelo menos 1 retriever")
        self.retrievers = retrievers
        self.weights = weights or {name: 1.0 for name in retrievers}
        for name in retrievers:
            self.weights.setdefault(name, 1.0)
        self.k = k
        self.top_n = top_n

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        # 1. Chamar cada canal independentemente
        per_channel: Dict[str, List[NodeWithScore]] = {}
        for name, retriever in self.retrievers.items():
            try:
                nodes = retriever.retrieve(query_bundle)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Retriever '{name}' falhou: {e}. Tratando como vazio.")
                nodes = []
            per_channel[name] = nodes

        # 2. RRF fusion — agrupa por node.id_
        # fused: node_id -> {"score": float, "node": BaseNode,
        #                    "channels": [(name, rank), ...]}
        fused: Dict[str, dict] = {}
        for channel, nodes in per_channel.items():
            w = self.weights[channel]
            for rank, nws in enumerate(nodes, start=1):
                nid = nws.node.id_
                rrf_contrib = w / (self.k + rank)
                entry = fused.setdefault(nid, {
                    "score": 0.0,
                    "node": nws.node,
                    "channels": [],
                })
                entry["score"] += rrf_contrib
                entry["channels"].append((channel, rank))

        # 3. Ordenar por RRF e cap no top_n
        ranked = sorted(fused.values(), key=lambda x: -x["score"])[: self.top_n]

        # 4. Empacotar como NodeWithScore, enriquecendo metadata
        result = []
        for entry in ranked:
            node = entry["node"]
            # Anota metadata de fusão (não sobrescreve se já presente)
            node.metadata.setdefault(
                "fusion_channels",
                [c for c, _ in entry["channels"]],
            )
            node.metadata.setdefault(
                "fusion_ranks",
                {c: r for c, r in entry["channels"]},
            )
            result.append(NodeWithScore(node=node, score=entry["score"]))

        return result

    # ═══════════════════════════════════════════════════════════════
    # Utilitários de diagnóstico
    # ═══════════════════════════════════════════════════════════════

    def retrieve_with_trace(self, query: str) -> dict:
        """
        Versão introspectiva: retorna também os rankings per-canal.
        Útil pra debug/análise qualitativa (quais canais contribuíram).
        """
        bundle = QueryBundle(query_str=query)
        per_channel = {}
        for name, retriever in self.retrievers.items():
            try:
                nodes = retriever.retrieve(bundle)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Retriever '{name}' falhou: {e}")
                nodes = []
            per_channel[name] = [
                {"id": n.node.id_, "score": n.score,
                 "text_preview": n.node.text[:100]}
                for n in nodes
            ]

        fused_nodes = self._retrieve(bundle)
        return {
            "per_channel": per_channel,
            "fused": [
                {"id": n.node.id_, "score": n.score,
                 "channels": n.node.metadata.get("fusion_channels", []),
                 "ranks": n.node.metadata.get("fusion_ranks", {}),
                 "text_preview": n.node.text[:100]}
                for n in fused_nodes
            ],
        }
