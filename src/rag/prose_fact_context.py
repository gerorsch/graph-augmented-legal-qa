"""
ProseFactContext: monta contexto graph-augmented em **prosa** para
configuração C, usando descrições já presentes no Layer 3 do dataset.

Diferença vs `graph_llamaindex.py` (v0):
- v0: facts concatenados em formato sintético `[Type] subj --REL--> obj`
- v1: facts em prosa direta de `edges_enriched[*].description`, com
       `nodes_enriched[*].description` para sumário das entidades-chave,
       preservando `edge_id` / `source_chunks` / `evidence` para auditoria.

A motivação vem do post-mortem com paper Edge et al. (§3.1.5) e do nosso
diagnóstico em `docs/05_trulens_evaluation_v0.md`: triples sintéticas atrapalham
Groundedness porque o judge GPT-4o procura suporte textual literal — prosa
agregada elimina esse mismatch.

Uso:
    from src.rag.entity_seed_resolver import EntitySeedResolver
    from src.rag.prose_fact_context import ProseFactContext
    from src.dataset import LegalKGLoader

    loader = LegalKGLoader()
    resolver = EntitySeedResolver(loader)
    context = ProseFactContext(loader)

    seeds, _ = resolver.find_seeds("How does strict scrutiny apply?")
    fact_block, fact_records = context.build(seeds, max_facts=10)
    # fact_block é string pra injetar no prompt
    # fact_records é lista de dicts com edge_id/source_chunks/evidence pra audit
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class ProseFactContext:
    """Build prose-form fact context for Configuração C.

    Strategy:
    1. From a list of seed entity_ids, expand to N adjacent edges (1-hop).
    2. Score edges by `weight_semantic` (or `weight_freq` fallback).
    3. Take top-K edges, format each as a 1-2 sentence prose fact using
       the existing `description` from Layer 3.
    4. Optionally prepend entity descriptions for the seeds themselves
       (helps LLM grounding when seed entity is asked about directly).
    5. Return formatted block + audit records.
    """
    loader: object
    seed_entity_blurb: bool = True  # include description of seed entities
    max_facts: int = 10
    max_seed_blurbs: int = 5

    # ─── Public API ──────────────────────────────────────────────────

    def build(
        self,
        seeds: List[str],
        max_facts: Optional[int] = None,
        scoring: str = "weight_semantic",
    ) -> Tuple[str, List[dict]]:
        """Build prose context from seed entity_ids.

        Args:
            seeds: list of canonical_id (e.g., "Statute:art 6 eu")
            max_facts: cap on edges to include; defaults to self.max_facts
            scoring: "weight_semantic" or "weight_freq"

        Returns:
            (text, records) where:
              text is markdown-style block ready for prompt injection
              records is list of {"fact_text", "edge_id", "edge_short_id",
                                  "source_chunks", "evidence_ids"}
        """
        if not seeds:
            return "", []

        max_facts = max_facts or self.max_facts

        # 1. Collect candidate edges (incident to seeds)
        seed_set = set(seeds)
        candidates = []
        seen_edges = set()
        for sid in seeds:
            for e in self.loader.edges_for_node(sid, role="both"):
                if e["edge_id"] in seen_edges:
                    continue
                seen_edges.add(e["edge_id"])
                # how many seeds touch this edge
                n_seed_touch = sum(
                    1 for end in (e["source"], e["target"]) if end in seed_set
                )
                score = e.get(scoring, e.get("weight_freq", 1))
                # boost edges connecting two seeds (path-like)
                score *= (1 + 0.3 * (n_seed_touch - 1))
                candidates.append((score, e))

        # 2. Sort and cap
        candidates.sort(key=lambda x: -x[0])
        candidates = candidates[:max_facts]

        # 3. Build blocks
        lines = []
        records = []

        if self.seed_entity_blurb:
            lines.append("## Relevant entities")
            lines.append("")
            for sid in seeds[: self.max_seed_blurbs]:
                node = self.loader.node_by_id.get(sid)
                if not node:
                    continue
                desc = node.get("description") or "(no description available)"
                # Skip empty/fallback descriptions
                if "entity referring to" in desc:
                    desc = f"A {node['type']} entity: {node['name']}."
                lines.append(f"- **{node['name']}** ({node['type']}). {desc}")
            lines.append("")

        if candidates:
            lines.append("## Relationships")
            lines.append("")
            for score, e in candidates:
                desc = e.get("description") or ""
                if not desc.strip():
                    # fallback: build from raw triple
                    desc = f"{e['source']} {e['relation']} {e['target']}."
                lines.append(f"- {desc}")
                records.append({
                    "fact_text": desc,
                    "edge_id": e["edge_id"],
                    "edge_short_id": e.get("edge_short_id"),
                    "source": e["source"],
                    "relation": e["relation"],
                    "target": e["target"],
                    "source_chunks": e.get("source_chunks", []),
                    "score": round(float(score), 4),
                })

        text = "\n".join(lines).strip()
        return text, records


__all__ = ["ProseFactContext"]
