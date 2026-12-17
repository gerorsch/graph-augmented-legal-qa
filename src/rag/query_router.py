"""
QueryRouter: classifica query em local / multi_hop / global.

Heurística baseada em palavras-chave (paper §3 sugere local/global; nosso
benchmark adiciona multi_hop). Calibrável em dev splits do Layer 5.

Uso:
    from src.rag.query_router import QueryRouter

    router = QueryRouter()  # default rules
    qtype = router.classify("What case is cited in...")  # → "local"
    qtype = router.classify("How does the corpus describe...")  # → "global"

    # Modo fixo para experimentos:
    router_local = QueryRouter(force_mode="local")
    router_auto = QueryRouter()  # default = auto

    # Calibração contra splits dev do Layer 5:
    from src.dataset import LegalKGLoader
    loader = LegalKGLoader()
    metrics = router.calibrate(loader)
"""
from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ─── Default keyword catalogs ─────────────────────────────────────────

# Strong global signals (sensemaking)
GLOBAL_KEYWORDS = [
    # paper-style themes
    "themes", "trends", "main themes", "key themes", "patterns",
    "evolution", "evolved", "evolving", "evolution of",
    "across documents", "across the corpus", "across cases", "throughout",
    "compare", "comparing", "comparison", "contrasts", "contrast",
    "differences between", "similarities between",
    "main issues", "main doctrines", "main principles",
    "overview", "summarize", "summarise", "summary of",
    "doctrinal tensions", "doctrinal lineage",
    "how does the corpus", "how does the dataset",
    "circuit splits", "circuit split",
    "convergence", "divergence", "borrowing",
    "across jurisdictions", "us and eu", "european and american",
    "historical", "historically", "across time",
    # task-style
    "synthesize", "synthesis", "synthesise",
    "trace", "tracing",
    "identify recurring", "identify themes",
]

# Strong local signals (factual / one-entity-anchored)
LOCAL_KEYWORDS = [
    "which case", "what case", "what cases",
    "what statute", "which statute", "what article",
    "what does article", "what does section", "what does §",
    "who decided", "who heard", "decided by",
    "citation for", "citation of", "what is the citation",
    "definition of", "defined as", "what is the definition",
    "cited in", "cited by",
    "interprets", "interpreted by",
    "what is the holding",
    "how is", "how does",  # weak, but factual-leaning
]

# Strong multi-hop signals (chain-of-relations)
MULTIHOP_KEYWORDS = [
    "established", "established by", "established standards",
    "later applied", "subsequently applied", "applied in",
    "overruled", "overruled by",
    "modified by",
    "what concept is modified",
    "linked to", "connected to", "connects to",
    "leading to", "leads to",
    "derived from", "derivation",
    "cases satisfying", "cases failing",
]


@dataclass
class QueryRouter:
    """Lightweight rule-based classifier with optional override."""

    force_mode: Optional[str] = None  # "local", "multi_hop", "global", or None
    global_keywords: List[str] = field(default_factory=lambda: list(GLOBAL_KEYWORDS))
    local_keywords: List[str] = field(default_factory=lambda: list(LOCAL_KEYWORDS))
    multihop_keywords: List[str] = field(default_factory=lambda: list(MULTIHOP_KEYWORDS))

    def classify(self, query: str) -> str:
        """Return 'local', 'multi_hop', or 'global'."""
        if self.force_mode:
            return self.force_mode

        q = query.lower()
        # Score each category by number of keyword matches
        global_score = sum(1 for kw in self.global_keywords if kw in q)
        multihop_score = sum(1 for kw in self.multihop_keywords if kw in q)
        local_score = sum(1 for kw in self.local_keywords if kw in q)

        # Weight: global keywords are strong indicators (rare); local more common
        # Tie-break: global > multi_hop > local (since false positives hurt local more)
        scores = [
            ("global", global_score * 1.5),
            ("multi_hop", multihop_score * 1.2),
            ("local", local_score * 1.0),
        ]
        scores.sort(key=lambda x: -x[1])
        if scores[0][1] == 0:
            # No keywords matched — default to local (LQ-RAG pipeline)
            return "local"
        return scores[0][0]

    def classify_with_diag(self, query: str) -> Tuple[str, dict]:
        """Return (label, diagnostics dict)."""
        if self.force_mode:
            return self.force_mode, {"forced": True, "mode": self.force_mode}
        q = query.lower()
        matched = {
            "global": [kw for kw in self.global_keywords if kw in q],
            "multi_hop": [kw for kw in self.multihop_keywords if kw in q],
            "local": [kw for kw in self.local_keywords if kw in q],
        }
        scores = {
            "global": len(matched["global"]) * 1.5,
            "multi_hop": len(matched["multi_hop"]) * 1.2,
            "local": len(matched["local"]) * 1.0,
        }
        if max(scores.values()) == 0:
            return "local", {"matched": matched, "scores": scores, "fallback": True}
        label = max(scores, key=scores.get)
        return label, {"matched": matched, "scores": scores, "fallback": False}

    # ─── Calibration ─────────────────────────────────────────────────

    def calibrate(self, loader, split: str = "dev", verbose: bool = True) -> dict:
        """Evaluate classification accuracy on dev splits.

        Returns dict with accuracy, confusion matrix, examples of misclassifications.
        """
        # Collect labeled queries from dev splits
        dataset = []
        for benchmark in ("local", "multi_hop", "global"):
            for q in loader.queries.get(benchmark, {}).get(split, []):
                dataset.append((q["query"], benchmark, q.get("query_id", "")))

        confusion = defaultdict(int)
        misses = []
        for query, true_label, qid in dataset:
            pred = self.classify(query)
            confusion[(true_label, pred)] += 1
            if pred != true_label:
                misses.append({
                    "query_id": qid,
                    "query": query[:120],
                    "true": true_label,
                    "pred": pred,
                })

        n = len(dataset)
        n_correct = sum(c for (t, p), c in confusion.items() if t == p)
        accuracy = n_correct / n if n else 0

        # Per-class accuracy
        per_class: Dict[str, dict] = {}
        for benchmark in ("local", "multi_hop", "global"):
            n_class = sum(c for (t, p), c in confusion.items() if t == benchmark)
            n_correct_class = confusion.get((benchmark, benchmark), 0)
            per_class[benchmark] = {
                "n": n_class,
                "correct": n_correct_class,
                "accuracy": n_correct_class / n_class if n_class else 0,
            }

        return {
            "split": split,
            "n_total": n,
            "n_correct": n_correct,
            "accuracy_macro": accuracy,
            "per_class": per_class,
            "confusion_matrix": {
                f"{t}__{p}": c for (t, p), c in confusion.items()
            },
            "misclassifications": misses,
        }


__all__ = ["QueryRouter", "GLOBAL_KEYWORDS", "LOCAL_KEYWORDS", "MULTIHOP_KEYWORDS"]
