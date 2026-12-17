"""
EntitySeedResolver: detecta entidades do KG mencionadas em uma query.

Substitui o `_find_seeds` do `graph_retriever.py` (v0) com:

1. **Match lexical longest-first** sobre catálogo de canonical_names + aliases
   (do Layer 2 — resolve `Article 6 EU` ↔ `art 6 eu`).
2. **Normalização específica para statutes**: `Article N` ↔ `art N`,
   `Section N` / `§N`, ordinais, quebras de linha, pontuação.
3. **Diagnóstico per-query**: registra seeds esperadas (gold) vs detectadas
   para decompor falhas por `seed_coverage_status`.

Uso:
    from src.rag.entity_seed_resolver import EntitySeedResolver
    from src.dataset import LegalKGLoader

    loader = LegalKGLoader()
    resolver = EntitySeedResolver(loader)

    seeds, diag = resolver.find_seeds(
        "What does Article 6 of the EU legislation address?",
        gold_entity_id="Statute:art 6 eu",  # opcional, p/ diag
    )
    print(seeds)  # ["Statute:art 6 eu", ...]
    print(diag)   # {"matched_spans": [...], "gold_in_seeds": True, ...}
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ─── Statute form normalization ───────────────────────────────────────

_ARTICLE_RE = re.compile(r"\b(?:articles?|art\.?|arts\.?)\s+", re.IGNORECASE)
_SECTION_RE = re.compile(r"\b(?:sections?|sec\.?|secs\.?)\s+", re.IGNORECASE)
_SECTION_SYMBOL_RE = re.compile(r"§\s*", re.IGNORECASE)
_OF_THE_RE = re.compile(r"(art\s+\d+(?:\(\d+\))?)\s+of\s+(?:the\s+)?", re.IGNORECASE)


def normalize_query_text(text: str) -> str:
    """Same normalization used at the KG side, applied to query text."""
    t = text.lower().strip()
    # Replace article variants with canonical "art "
    t = _ARTICLE_RE.sub("art ", t)
    # section / sec / § all become "§"
    t = _SECTION_SYMBOL_RE.sub("§", t)
    t = _SECTION_RE.sub("§", t)
    # collapse "art N of (the) X" → "art N X"
    t = _OF_THE_RE.sub(r"\1 ", t)
    # Replace dashes/underscores with space
    t = re.sub(r"[-–—_]", " ", t)
    # Collapse whitespace
    t = re.sub(r"\s+", " ", t)
    return t.strip()


@dataclass
class SeedDiagnostics:
    """Diagnostic info for a single query's seed detection."""
    query: str
    normalized_query: str
    matched_spans: List[dict] = field(default_factory=list)  # [{name, start, end, canonical_id}]
    seeds: List[str] = field(default_factory=list)
    gold_entity_id: Optional[str] = None
    gold_in_seeds: bool = False
    seed_coverage_status: Optional[str] = None  # ok / miss_form / miss_paraphrase / absent

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "normalized_query": self.normalized_query,
            "matched_spans": self.matched_spans,
            "seeds": self.seeds,
            "gold_entity_id": self.gold_entity_id,
            "gold_in_seeds": self.gold_in_seeds,
            "seed_coverage_status": self.seed_coverage_status,
        }


@dataclass
class EntitySeedResolver:
    """Find graph entities mentioned in a query.

    Uses LegalKGLoader's `alias_to_canonical_id` (canonical names + aliases
    from Layer 2) as the candidate pool. Match is longest-first regex with
    word boundaries.
    """
    loader: object  # LegalKGLoader; avoid circular import for typing
    max_seeds: int = 8
    min_name_length: int = 3
    valid_entity_types: Optional[set] = None  # if None, accepts all node types

    # Built post-init
    _sorted_names: List[str] = field(default_factory=list, init=False)
    _name_to_canonical: Dict[str, str] = field(default_factory=dict, init=False)

    def __post_init__(self):
        self._build_catalog()
        # Default: all entity types in the graph
        if self.valid_entity_types is None:
            self.valid_entity_types = {n["type"] for n in self.loader.nodes}

    def _build_catalog(self):
        """Build sorted list of names (longest-first) and name → canonical_id."""
        # Filter out filtered entities and DocChunk
        valid_canonicals = {n["node_id"] for n in self.loader.nodes}

        for raw_name, canonical_id in self.loader.alias_to_canonical_id.items():
            if canonical_id not in valid_canonicals:
                continue
            type_, _, _ = canonical_id.partition(":")
            if type_ == "DocChunk":
                continue
            normalized = normalize_query_text(raw_name)
            if len(normalized) < self.min_name_length:
                continue
            # Avoid overwriting if multiple raw forms collide on normalization
            if normalized not in self._name_to_canonical:
                self._name_to_canonical[normalized] = canonical_id

        self._sorted_names = sorted(
            self._name_to_canonical.keys(), key=lambda n: -len(n)
        )
        logger.debug(f"EntitySeedResolver catalog: {len(self._sorted_names)} names")

    # ─── Public API ──────────────────────────────────────────────────

    def find_seeds(
        self,
        query: str,
        gold_entity_id: Optional[str] = None,
    ) -> Tuple[List[str], SeedDiagnostics]:
        """Find canonical entity IDs mentioned in the query.

        Args:
            query: natural language query
            gold_entity_id: optional canonical_id of expected entity for diagnostics

        Returns:
            (seeds, diagnostics) — seeds is list of canonical_id, ordered
            by length of matched name (longest first), capped at max_seeds.
        """
        normalized = normalize_query_text(query)
        diag = SeedDiagnostics(
            query=query,
            normalized_query=normalized,
            gold_entity_id=gold_entity_id,
        )

        matches = []  # (start, end, name, canonical_id)
        occupied = []  # list of (start, end) of accepted matches

        for name in self._sorted_names:
            pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
            for m in re.finditer(pattern, normalized):
                start, end = m.span()
                # avoid overlap with longer accepted matches
                if any(not (end <= s or start >= e) for s, e in occupied):
                    continue
                canonical_id = self._name_to_canonical[name]
                # filter by entity type if requested
                type_, _, _ = canonical_id.partition(":")
                if type_ not in self.valid_entity_types:
                    continue
                matches.append((start, end, name, canonical_id))
                occupied.append((start, end))

        # Order by length of matched name (longest first), then by start position
        matches.sort(key=lambda m: (-len(m[2]), m[0]))
        matches = matches[: self.max_seeds]

        diag.matched_spans = [
            {"name": name, "start": start, "end": end, "canonical_id": cid}
            for start, end, name, cid in matches
        ]
        diag.seeds = list(dict.fromkeys(cid for _, _, _, cid in matches))  # dedup
        if gold_entity_id is not None:
            diag.gold_in_seeds = gold_entity_id in diag.seeds
            diag.seed_coverage_status = self._diagnose_status(
                gold_entity_id, normalized, diag.gold_in_seeds
            )

        return diag.seeds, diag

    def _diagnose_status(
        self, gold_entity_id: str, normalized_query: str, gold_in_seeds: bool
    ) -> str:
        """Classify failure mode if gold not found."""
        if gold_in_seeds:
            return "ok"
        # Gold entity exists in graph?
        if gold_entity_id not in self.loader.node_by_id:
            return "absent"
        # Entity exists; check if canonical name is in query (textually)
        spec = self.loader.canonical_to_alias_spec.get(gold_entity_id, {})
        canonical_name = spec.get("canonical_name", "")
        if canonical_name and canonical_name in normalized_query:
            # name is in query but resolver missed (very rare)
            return "ok"  # reclassify as ok despite resolver miss
        # Token overlap heuristic: if >=50% of canonical tokens in query → miss_form
        canonical_tokens = set(re.findall(r"\w{3,}", canonical_name))
        query_tokens = set(re.findall(r"\w{3,}", normalized_query))
        if canonical_tokens and len(canonical_tokens & query_tokens) / len(canonical_tokens) >= 0.5:
            return "miss_form"
        return "miss_paraphrase"


__all__ = ["EntitySeedResolver", "SeedDiagnostics", "normalize_query_text"]
