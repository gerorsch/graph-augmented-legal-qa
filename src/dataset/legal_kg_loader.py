"""
LegalKGLoader: read-only consumer of the `legal_kg_v1` dataset.

Carrega Layers 1-5 do dataset publicado e constrói índices em memória para
acesso O(1) por (a) entity_id canonical, (b) edge_id, (c) alias raw → canonical,
(d) entity_id → chunks, (e) chunk_id → mentions, (f) community_id → report,
(g) query_id → benchmark item.

Uso:
    from src.dataset import LegalKGLoader
    loader = LegalKGLoader()  # default: data/releases/legal_kg_v1/
    loader.validate_checksums()  # opcional, ~30s

    # Acesso direto
    node = loader.node_by_id["StandardOfReview:strict scrutiny"]
    edge = loader.edge_by_id["e_001234"]
    canonical = loader.alias_to_canonical_id["article 6 eu"]
    chunks = loader.chunks_for_entity(canonical)
    report = loader.report_by_community_id["L1_042"]

    # Splits do Layer 5
    test_local = loader.queries["local"]["test"]
    dev_global = loader.queries["global"]["dev"]
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set

logger = logging.getLogger(__name__)


def _load_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    return [json.loads(l) for l in path.read_text().strip().split("\n") if l]


def _load_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def _load_jsonl_optional(path: Path) -> List[dict]:
    return _load_jsonl(path) if path.exists() else []


def _load_json_optional(path: Path, default: dict | None = None) -> dict:
    return _load_json(path) if path.exists() else (default or {})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class LegalKGLoader:
    """Read-only loader for `legal_kg_v1`.

    All Layer 1-5 artifacts are loaded into in-memory dicts/lists. Total
    footprint ~150-200 MB RAM for the current release size.
    """

    release_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
        / "data" / "releases" / "legal_kg_v3"
    )

    # Top-level metadata
    version: str = ""
    ontology: dict = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)
    checksums: dict = field(default_factory=dict)

    # Layer 1
    chunks: List[dict] = field(default_factory=list)
    chunks_by_id: Dict[str, dict] = field(default_factory=dict)
    raw_triples: List[dict] = field(default_factory=list)

    # Layer 2
    clean_triples: List[dict] = field(default_factory=list)
    aliases: List[dict] = field(default_factory=list)
    alias_to_canonical_id: Dict[str, str] = field(default_factory=dict)
    canonical_to_alias_spec: Dict[str, dict] = field(default_factory=dict)

    # Layer 3
    nodes: List[dict] = field(default_factory=list)
    node_by_id: Dict[str, dict] = field(default_factory=dict)
    node_by_short_id: Dict[int, dict] = field(default_factory=dict)
    edges: List[dict] = field(default_factory=list)
    edge_by_id: Dict[str, dict] = field(default_factory=dict)
    edge_by_short_id: Dict[int, dict] = field(default_factory=dict)
    entity_to_chunks: Dict[str, List[str]] = field(default_factory=dict)
    chunk_mentions: Dict[str, List[dict]] = field(default_factory=dict)
    # V6 indexes — built in _build_indexes() from edges_enriched + chunk_mentions
    # entity_neighbors[entity_id] = set of entity_ids 1-hop away in the KG
    # chunks_to_entities[chunk_id] = set of entity_ids mentioned in that chunk
    entity_neighbors: Dict[str, set] = field(default_factory=dict)
    chunks_to_entities: Dict[str, set] = field(default_factory=dict)
    entity_degree: Dict[str, int] = field(default_factory=dict)
    evidence_rows: List[dict] = field(default_factory=list)
    recovered_entities: List[dict] = field(default_factory=list)

    # Layer 4
    communities: List[dict] = field(default_factory=list)
    community_by_id: Dict[str, dict] = field(default_factory=dict)
    community_memberships: List[dict] = field(default_factory=list)
    community_membership_by_node: Dict[str, List[dict]] = field(default_factory=dict)
    community_reports: List[dict] = field(default_factory=list)
    report_by_community_id: Dict[str, dict] = field(default_factory=dict)

    # Layer 5
    queries: Dict[str, Dict[str, List[dict]]] = field(default_factory=dict)
    query_by_id: Dict[str, dict] = field(default_factory=dict)

    def __post_init__(self):
        self._load()
        self._build_indexes()
        logger.info(self.summary())

    # ─── Loading ──────────────────────────────────────────────────────

    def _load(self):
        rd = Path(self.release_dir)
        if not rd.exists():
            raise FileNotFoundError(f"Release directory not found: {rd}")

        # Top-level. Dataset workspaces under construction, such as
        # legal_kg_v2_phase1, may not yet have publication metadata files.
        self.manifest = _load_json(rd / "corpus_manifest.json")
        self.ontology = _load_json_optional(
            rd / "ontology.json",
            {"dataset_version": self.manifest.get("dataset_version", rd.name)},
        )
        self.version = self.ontology.get(
            "dataset_version",
            self.manifest.get("dataset_version", rd.name),
        )
        self.checksums = _load_json_optional(rd / "checksums.json", {"files": {}})

        # Layer 1
        self.chunks = _load_jsonl(rd / "layer1_raw" / "chunks.jsonl")
        self.raw_triples = _load_jsonl(rd / "layer1_raw" / "raw_triples.jsonl")

        # Layer 2
        self.clean_triples = _load_jsonl(rd / "layer2_clean" / "clean_triples.jsonl")
        self.aliases = _load_jsonl(rd / "layer2_clean" / "entity_aliases.jsonl")

        # Layer 3
        self.nodes = _load_jsonl(rd / "layer3_enriched" / "nodes_enriched.jsonl")
        self.edges = _load_jsonl(rd / "layer3_enriched" / "edges_enriched.jsonl")
        e2c_rows = _load_jsonl(rd / "layer3_enriched" / "entity_to_chunks.jsonl")
        self.entity_to_chunks = {r["entity_id"]: r["chunk_ids"] for r in e2c_rows}
        cm_rows = _load_jsonl(rd / "layer3_enriched" / "chunk_mentions.jsonl")
        self.chunk_mentions = {r["chunk_id"]: r["mentions"] for r in cm_rows}
        self.evidence_rows = _load_jsonl(rd / "layer3_enriched" / "evidence.jsonl")
        rec_path = rd / "layer3_enriched" / "recovered_entities.jsonl"
        self.recovered_entities = _load_jsonl(rec_path) if rec_path.exists() else []

        # Layer 4
        self.communities = _load_jsonl_optional(
            rd / "layer4_graphrag" / "leiden_communities.jsonl"
        )
        self.community_memberships = _load_jsonl_optional(
            rd / "layer4_graphrag" / "community_memberships.jsonl"
        )
        self.community_reports = _load_jsonl_optional(
            rd / "layer4_graphrag" / "community_reports.jsonl"
        )

        # Layer 5
        for benchmark in ("local", "multi_hop", "global"):
            self.queries[benchmark] = {}
            for split in ("dev", "test"):
                path = (
                    rd / "layer5_benchmarks" / "splits"
                    / benchmark / f"{split}_queries.jsonl"
                )
                if path.exists():
                    self.queries[benchmark][split] = _load_jsonl(path)
                else:
                    self.queries[benchmark][split] = []

    # ─── Index building ────────────────────────────────────────────────

    def _build_indexes(self):
        # Layer 1
        self.chunks_by_id = {c["chunk_id"]: c for c in self.chunks}

        # Layer 2 — alias maps
        for a in self.aliases:
            self.canonical_to_alias_spec[a["canonical_id"]] = a
            # canonical name → canonical_id
            self.alias_to_canonical_id[a["canonical_name"].lower().strip()] = a["canonical_id"]
            # raw aliases → canonical_id
            for raw in a.get("aliases", []):
                self.alias_to_canonical_id[raw.lower().strip()] = a["canonical_id"]

        # Layer 3 — node/edge maps
        self.node_by_id = {n["node_id"]: n for n in self.nodes}
        self.node_by_short_id = {
            n["node_short_id"]: n for n in self.nodes if "node_short_id" in n
        }
        self.edge_by_id = {e["edge_id"]: e for e in self.edges}
        self.edge_by_short_id = {
            e["edge_short_id"]: e for e in self.edges if "edge_short_id" in e
        }

        # V6 indexes (KG2RAG-style expansion).
        # entity_neighbors: undirected 1-hop adjacency over edges_enriched.
        neighbors: Dict[str, set] = defaultdict(set)
        for e in self.edges:
            src = e.get("source")
            tgt = e.get("target")
            if src and tgt and src != tgt:
                neighbors[src].add(tgt)
                neighbors[tgt].add(src)
        self.entity_neighbors = dict(neighbors)

        # chunks_to_entities: reverse of entity_to_chunks via chunk_mentions.
        c2e: Dict[str, set] = defaultdict(set)
        for chunk_id, mentions in self.chunk_mentions.items():
            for m in mentions:
                eid = m.get("entity_id")
                if eid:
                    c2e[chunk_id].add(eid)
        self.chunks_to_entities = dict(c2e)

        # entity_degree: number of chunks each entity is mentioned in.
        self.entity_degree = {
            eid: len(cids) for eid, cids in self.entity_to_chunks.items()
        }

        # Layer 4 — community maps
        self.community_by_id = {c["community_id"]: c for c in self.communities}
        self.community_membership_by_node = defaultdict(list)
        for m in self.community_memberships:
            self.community_membership_by_node[m["node_id"]].append(m)
        self.report_by_community_id = {
            r["community_id"]: r for r in self.community_reports
        }

        # Layer 5 — query map (across all benchmarks/splits)
        for benchmark, splits in self.queries.items():
            for split, qs in splits.items():
                for q in qs:
                    qid = q.get("query_id")
                    if qid:
                        self.query_by_id[qid] = {**q, "_benchmark": benchmark, "_split": split}

    # ─── Public helpers ────────────────────────────────────────────────

    def chunks_for_entity(self, entity_id: str) -> List[dict]:
        """Return list of chunk dicts that mention `entity_id`."""
        cids = self.entity_to_chunks.get(entity_id, [])
        return [self.chunks_by_id[cid] for cid in cids if cid in self.chunks_by_id]

    def edges_for_node(self, node_id: str, role: str = "both") -> List[dict]:
        """Return edges where node_id is source/target.

        role: 'source', 'target', 'both'.
        """
        out = []
        for e in self.edges:
            if role in ("source", "both") and e["source"] == node_id:
                out.append(e)
            if role in ("target", "both") and e["target"] == node_id:
                out.append(e)
        return out

    def communities_for_node(self, node_id: str) -> List[dict]:
        """Return community records (across levels) containing this node."""
        memberships = self.community_membership_by_node.get(node_id, [])
        return [
            self.community_by_id[m["community_id"]]
            for m in memberships
            if m["community_id"] in self.community_by_id
        ]

    def reports_for_node(self, node_id: str) -> List[dict]:
        """Return community reports that contain this node."""
        return [
            self.report_by_community_id[m["community_id"]]
            for m in self.community_membership_by_node.get(node_id, [])
            if m["community_id"] in self.report_by_community_id
        ]

    def lookup_canonical(self, raw_name: str) -> Optional[str]:
        """Resolve a raw entity name to canonical_id via alias table."""
        return self.alias_to_canonical_id.get(raw_name.lower().strip())

    def get_query(self, query_id: str) -> Optional[dict]:
        """Resolve a query by ID across all benchmarks and splits."""
        return self.query_by_id.get(query_id)

    # ─── Validation ────────────────────────────────────────────────────

    def validate_checksums(self, raise_on_mismatch: bool = False) -> Dict[str, bool]:
        """Verify integrity of release artifacts. ~30s for current release."""
        rd = Path(self.release_dir)
        results = {}
        for rel_path, info in self.checksums.get("files", {}).items():
            full = rd / rel_path
            if not full.exists():
                results[rel_path] = False
                continue
            actual = _sha256_file(full)
            ok = actual == info["sha256"]
            results[rel_path] = ok
            if not ok and raise_on_mismatch:
                raise ValueError(f"Checksum mismatch: {rel_path}")
        return results

    # ─── Summary ───────────────────────────────────────────────────────

    def summary(self) -> str:
        lines = [
            f"LegalKGLoader v{self.version} from {self.release_dir}",
            f"  L1: {len(self.chunks):,} chunks, {len(self.raw_triples):,} raw triples",
            f"  L2: {len(self.clean_triples):,} clean triples, {len(self.aliases):,} aliases",
            f"  L3: {len(self.nodes):,} nodes, {len(self.edges):,} edges, "
            f"{len(self.entity_to_chunks):,} entity-to-chunks indexed",
            f"  L4: {len(self.communities):,} communities, "
            f"{len(self.community_reports):,} reports",
            f"  L5: " + ", ".join(
                f"{b}={sum(len(qs) for qs in splits.values())}"
                for b, splits in self.queries.items()
            ),
        ]
        return "\n".join(lines)


__all__ = ["LegalKGLoader"]
