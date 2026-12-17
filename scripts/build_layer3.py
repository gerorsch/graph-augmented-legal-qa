"""
Build Layer 3 (Enriched Legal KG) — Semana 3 do plano de publicação.

Quatro etapas (em ordem):

  1. graph    — projeção entity-only + chunk_mentions + edge weights (sem LLM, rápido)
  2. coverage — coverage stats + orphan classification (LLM lightweight)
  3. desc     — element descriptions (batched LLM, cache em disco)
  4. recovery — orphan recovery seletivo (LLM)

Outputs em data/releases/legal_kg_v1/layer3_enriched/:
    nodes_enriched.jsonl, edges_enriched.jsonl, evidence.jsonl,
    entity_to_chunks.jsonl, chunk_mentions.jsonl,
    coverage_report.md, orphan_chunks_report.json,
    recovered_entities.jsonl, enrichment_report.md,
    graph_exports/{entity_graph.graphml, entity_graph.json, entity_graph.parquet, graph_stats.json}

Uso:
    python scripts/build_layer3.py                  # roda tudo
    python scripts/build_layer3.py --only graph     # só Step 1
    python scripts/build_layer3.py --only coverage  # só Step 2 (LLM-light)
    python scripts/build_layer3.py --only desc      # só Step 3 (LLM, mais caro)
    python scripts/build_layer3.py --only recovery  # só Step 4 (LLM)
    python scripts/build_layer3.py --skip desc recovery  # roda 1 e 2 só
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

DATASET_VERSION = "legal_kg_v3"
RELEASE_DIR = config.PROJECT_ROOT / "data" / "releases" / DATASET_VERSION


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def write_jsonl(path: Path, items):
    with path.open("w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().strip().split("\n") if l]


def count_jsonl(path: Path) -> int:
    count = 0
    with path.open("rb") as fh:
        for _line in fh:
            count += 1
    return count


def resolve_project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else config.PROJECT_ROOT / p


# Pesos de relação (mesmos do graph_retriever.py para consistência)
RELATION_WEIGHTS = {
    "DEFINES":              1.00,
    "HAS_ELEMENT":          0.95,
    "APPLIES_WHEN":         0.90,
    "TRIGGERS_STANDARD":    0.90,
    "INTERPRETS":           0.90,
    "ESTABLISHED_BY":       0.85,
    "ESTABLISHES_STANDARD": 0.85,
    "APPLIED_IN":           0.80,
    "SURVIVES_STANDARD":    0.75,
    "FAILS_STANDARD":       0.75,
    "RELYING_ON":           0.70,
    "REFERENCES_STATUTE":   0.75,
    "HAS_RATIO":            0.85,
    "CITES":                0.70,
    "DECIDED_BY":           0.60,
    "HAS_EXCEPTION":        0.65,
    "IS_TYPE_OF":           0.70,
    "CONTRASTS_WITH":       0.55,
    "CONFLICTS_WITH":       0.50,
    "OVERRULED_BY":         0.50,
    "DISTINGUISHED_FROM":   0.50,
    "MODIFIED_BY":          0.60,
    "ABROGATED_BY":         0.50,
}
DEFAULT_RELATION_WEIGHT = 0.50


def _strip_chunk_prefix(s: str) -> str:
    return s[len("chunk:"):] if s.startswith("chunk:") else s


# ═══════════════════════════════════════════════════════════════════
# STEP 1: Entity-only graph + chunk_mentions
# ═══════════════════════════════════════════════════════════════════

def step1_graph(layer2: Path, layer3: Path):
    print("[Step 1] Building entity-only graph + chunk_mentions...")
    layer3.mkdir(parents=True, exist_ok=True)
    (layer3 / "graph_exports").mkdir(exist_ok=True)

    triples = load_jsonl(layer2 / "clean_triples.jsonl")
    aliases = load_jsonl(layer2 / "entity_aliases.jsonl")
    aliases_by_id = {a["canonical_id"]: a for a in aliases}

    # Separa triples DocChunk→entity (chunk_mentions) das entity↔entity (graph)
    chunk_mentions: dict[str, list] = defaultdict(list)
    entity_edges = []
    for t in triples:
        if t["subject_type"] == "DocChunk":
            chunk_id = _strip_chunk_prefix(t["subject"])
            for src_chunk in t.get("source_chunk_ids", [chunk_id]):
                cid = _strip_chunk_prefix(src_chunk) if src_chunk else chunk_id
                chunk_mentions[cid].append({
                    "entity_id": t["object_canonical"],
                    "relation": t["relation"],
                    "evidence": (t.get("evidences") or [""])[0][:240],
                })
        else:
            # Skip também triplas entity→DocChunk (tem alguma?)
            if t["object_type"] == "DocChunk":
                continue
            entity_edges.append(t)

    print(f"      entity-to-entity triples: {len(entity_edges)}")
    print(f"      chunk-to-entity triples (chunk_mentions): "
          f"{sum(len(v) for v in chunk_mentions.values())} across {len(chunk_mentions)} chunks")

    # ─── Constrói nós (somente entidades não-DocChunk, não-filtered) ───
    nodes_by_id: dict[str, dict] = {}
    short_id_counter = 0

    def _ensure_node(canonical_id: str):
        nonlocal short_id_counter
        if canonical_id in nodes_by_id:
            return nodes_by_id[canonical_id]
        spec = aliases_by_id.get(canonical_id)
        if not spec or spec["type"] == "DocChunk" or spec.get("filtered"):
            return None
        short_id_counter += 1
        node = {
            "node_id": canonical_id,
            "node_short_id": short_id_counter,
            "type": spec["type"],
            "name": spec["canonical_name"],
            "aliases": spec["aliases"],
            "alias_count": spec["alias_count"],
            "description": "",  # preenchido em Step 3
            "source_chunks": set(),
            "source_families": set(),
            "source_corpus_roles": set(),
            "source_jurisdictions": set(),
            "triple_eras": set(),
            "has_historical_evidence": False,
            "n_outgoing_edges": 0,
            "n_incoming_edges": 0,
        }
        nodes_by_id[canonical_id] = node
        return node

    # ─── Constrói arestas + agrega source_chunks dos nós ───
    edges = []
    edge_short_id = 0
    for t in entity_edges:
        s_node = _ensure_node(t["subject_canonical"])
        o_node = _ensure_node(t["object_canonical"])
        if s_node is None or o_node is None:
            continue  # entity filtered

        src_chunks = list(t.get("source_chunk_ids", []))
        # populate node source_chunks
        for cid in src_chunks:
            cid = _strip_chunk_prefix(cid) if cid else cid
            if cid:
                s_node["source_chunks"].add(cid)
                o_node["source_chunks"].add(cid)
        for node in (s_node, o_node):
            node["source_families"].update(t.get("source_families", []))
            node["source_corpus_roles"].update(t.get("source_corpus_roles", []))
            node["source_jurisdictions"].update(t.get("source_jurisdictions", []))
            node["triple_eras"].update(t.get("triple_eras", []))
            node["has_historical_evidence"] = (
                node["has_historical_evidence"] or bool(t.get("has_historical_evidence"))
            )
        s_node["n_outgoing_edges"] += 1
        o_node["n_incoming_edges"] += 1

        # weight_freq = number of duplicates (paper §3.1.3)
        freq = t.get("frequency", 1)
        n_chunks = t.get("n_distinct_chunks", len(src_chunks))
        # Layer 1 não trazia confidence per-triple consistentemente — assumir 1.0
        # Layer 4 trabalho futuro pode trazer avg_confidence agregada
        avg_conf = 1.0
        rel_w = RELATION_WEIGHTS.get(t["relation"], DEFAULT_RELATION_WEIGHT)
        weight_semantic = freq * rel_w * math.log1p(max(n_chunks, 1)) * avg_conf

        edge_short_id += 1
        edges.append({
            "edge_id": f"e_{edge_short_id:06d}",
            "edge_short_id": edge_short_id,
            "source": t["subject_canonical"],
            "target": t["object_canonical"],
            "relation": t["relation"],
            "description": "",  # preenchido em Step 3
            "computed_strength": min(10, max(1, round(rel_w * math.log1p(freq + n_chunks) * 3))),
            "weight_freq": freq,
            "weight_semantic": round(weight_semantic, 4),
            "frequency": freq,
            "n_distinct_chunks": n_chunks,
            "avg_confidence": avg_conf,
            "source_chunks": sorted({_strip_chunk_prefix(c) for c in src_chunks if c}),
            "source_families": t.get("source_families", []),
            "source_corpus_roles": t.get("source_corpus_roles", []),
            "source_jurisdictions": t.get("source_jurisdictions", []),
            "triple_eras": t.get("triple_eras", []),
            "has_historical_evidence": bool(t.get("has_historical_evidence")),
            "kg_version": DATASET_VERSION,
            "description_model": None,
        })

    # finalize node sets → lists, compute degree
    for n in nodes_by_id.values():
        n["source_chunks"] = sorted(n["source_chunks"])
        n["source_families"] = sorted(n["source_families"])
        n["source_corpus_roles"] = sorted(n["source_corpus_roles"])
        n["source_jurisdictions"] = sorted(n["source_jurisdictions"])
        n["triple_eras"] = sorted(n["triple_eras"])
        n["n_source_chunks"] = len(n["source_chunks"])
        n["degree"] = n["n_outgoing_edges"] + n["n_incoming_edges"]
        n["kg_version"] = DATASET_VERSION
        n["description_model"] = None

    nodes = sorted(nodes_by_id.values(), key=lambda n: n["node_short_id"])
    print(f"      nodes: {len(nodes)}")
    print(f"      edges: {len(edges)}")

    # ─── Outputs ───
    write_jsonl(layer3 / "nodes_enriched.jsonl", nodes)
    write_jsonl(layer3 / "edges_enriched.jsonl", edges)

    # chunk_mentions.jsonl
    chunk_mentions_out = sorted([
        {"chunk_id": cid, "n_mentions": len(mentions), "mentions": mentions}
        for cid, mentions in chunk_mentions.items()
    ], key=lambda x: x["chunk_id"])
    write_jsonl(layer3 / "chunk_mentions.jsonl", chunk_mentions_out)

    # entity_to_chunks.jsonl (índice invertido: entity → chunks que mencionam)
    entity_to_chunks: dict[str, set] = defaultdict(set)
    for cm in chunk_mentions_out:
        for m in cm["mentions"]:
            entity_to_chunks[m["entity_id"]].add(cm["chunk_id"])
    # Adicionar também os source_chunks das edges (entity→entity têm source_chunk_ids)
    for e in edges:
        for cid in e["source_chunks"]:
            entity_to_chunks[e["source"]].add(cid)
            entity_to_chunks[e["target"]].add(cid)
    e2c_out = sorted([
        {"entity_id": eid, "n_chunks": len(cids), "chunk_ids": sorted(cids)}
        for eid, cids in entity_to_chunks.items()
    ], key=lambda x: x["entity_id"])
    write_jsonl(layer3 / "entity_to_chunks.jsonl", e2c_out)

    # evidence.jsonl (combina evidências por aresta)
    evidence_out = []
    for e in edges:
        if e["source_chunks"]:
            # Apenas registra que existe — texto vai vir do triple original
            pass
    # Reconstroi a partir dos triples
    for t in entity_edges:
        for ev_text in t.get("evidences", []):
            evidence_out.append({
                "subject_canonical": t["subject_canonical"],
                "relation": t["relation"],
                "object_canonical": t["object_canonical"],
                "evidence_text": ev_text[:480],
                "source_chunk_ids": [_strip_chunk_prefix(c) for c in t.get("source_chunk_ids", []) if c],
                "source_families": t.get("source_families", []),
                "source_corpus_roles": t.get("source_corpus_roles", []),
                "source_jurisdictions": t.get("source_jurisdictions", []),
                "triple_eras": t.get("triple_eras", []),
                "has_historical_evidence": bool(t.get("has_historical_evidence")),
            })
    write_jsonl(layer3 / "evidence.jsonl", evidence_out)

    print(f"      chunk_mentions.jsonl: {len(chunk_mentions_out)} chunks")
    print(f"      entity_to_chunks.jsonl: {len(e2c_out)} entities")
    print(f"      evidence.jsonl: {len(evidence_out)} evidence rows")

    # ─── Graph exports ───
    _export_graph(nodes, edges, layer3 / "graph_exports")

    return {
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "n_chunk_mentions": len(chunk_mentions_out),
        "n_evidence_rows": len(evidence_out),
    }


def _export_graph(nodes: list, edges: list, out_dir: Path):
    print("      exporting graph (graphml, json, parquet)...")
    import networkx as nx

    G = nx.MultiDiGraph()
    for n in nodes:
        G.add_node(
            n["node_id"],
            short_id=n["node_short_id"],
            type=n["type"],
            name=n["name"],
            n_source_chunks=n["n_source_chunks"],
            degree=n["degree"],
        )
    for e in edges:
        G.add_edge(
            e["source"], e["target"],
            key=e["edge_id"],
            short_id=e["edge_short_id"],
            relation=e["relation"],
            weight=e["weight_freq"],
            weight_semantic=e["weight_semantic"],
        )

    # GraphML (pode falhar se atributos têm tipos não-suportados)
    try:
        nx.write_graphml(G, str(out_dir / "entity_graph.graphml"))
    except Exception as ex:
        print(f"      [warn] GraphML export failed: {ex}")

    # JSON (custom format, robust)
    g_json = {
        "directed": True,
        "multigraph": True,
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "nodes": [
            {"id": n["node_id"], "short_id": n["node_short_id"],
             "type": n["type"], "name": n["name"],
             "degree": n["degree"], "n_source_chunks": n["n_source_chunks"],
             "source_families": n.get("source_families", []),
             "source_corpus_roles": n.get("source_corpus_roles", []),
             "source_jurisdictions": n.get("source_jurisdictions", []),
             "triple_eras": n.get("triple_eras", []),
             "has_historical_evidence": n.get("has_historical_evidence", False)}
            for n in nodes
        ],
        "edges": [
            {"source": e["source"], "target": e["target"], "id": e["edge_id"],
             "short_id": e["edge_short_id"], "relation": e["relation"],
             "weight_freq": e["weight_freq"], "weight_semantic": e["weight_semantic"],
             "source_families": e.get("source_families", []),
             "source_corpus_roles": e.get("source_corpus_roles", []),
             "source_jurisdictions": e.get("source_jurisdictions", []),
             "triple_eras": e.get("triple_eras", []),
             "has_historical_evidence": e.get("has_historical_evidence", False)}
            for e in edges
        ],
    }
    write_json(out_dir / "entity_graph.json", g_json)

    # Parquet (PyG-friendly): nodes + edges as separate parquets
    try:
        import pandas as pd
        nodes_df = pd.DataFrame([
            {"node_id": n["node_id"], "short_id": n["node_short_id"],
             "type": n["type"], "name": n["name"], "degree": n["degree"]}
            for n in nodes
        ])
        edges_df = pd.DataFrame([
            {"source": e["source"], "target": e["target"],
             "edge_id": e["edge_id"], "short_id": e["edge_short_id"],
             "relation": e["relation"], "weight_freq": e["weight_freq"],
             "weight_semantic": e["weight_semantic"]}
            for e in edges
        ])
        nodes_df.to_parquet(out_dir / "entity_graph_nodes.parquet", index=False)
        edges_df.to_parquet(out_dir / "entity_graph_edges.parquet", index=False)
    except Exception as ex:
        print(f"      [warn] Parquet export failed: {ex}")

    # graph_stats.json
    type_dist = Counter(n["type"] for n in nodes)
    rel_dist = Counter(e["relation"] for e in edges)
    if nodes:
        degrees = [n["degree"] for n in nodes]
        avg_deg = sum(degrees) / len(degrees)
        max_deg = max(degrees)
    else:
        avg_deg = max_deg = 0
    stats = {
        "n_nodes": len(nodes),
        "n_edges": len(edges),
        "avg_degree": round(avg_deg, 2),
        "max_degree": max_deg,
        "type_distribution": dict(type_dist),
        "relation_distribution": dict(rel_dist),
        "weight_freq_stats": {
            "min": min((e["weight_freq"] for e in edges), default=0),
            "max": max((e["weight_freq"] for e in edges), default=0),
            "mean": round(sum(e["weight_freq"] for e in edges) / max(len(edges), 1), 2),
        },
    }
    write_json(out_dir / "graph_stats.json", stats)


# ═══════════════════════════════════════════════════════════════════
# STEP 2: Coverage analysis + orphan classification
# ═══════════════════════════════════════════════════════════════════

ORPHAN_CLASSIFY_PROMPT = """You are a legal AI assistant evaluating whether a text passage from a legal document contains substantive legal knowledge.

Classify the following passage into ONE of these three categories:

1. NOISE: documental noise — page numbers, headers, footers, table of contents, copyright notice, references list with no substantive content, navigation text, or boilerplate.
2. NO_ENTITY: useful prose but does NOT mention specific legal entities (cases, statutes, doctrines, principles). Generic introductions, transitions, or commentary.
3. LEGAL_KNOWLEDGE: substantive legal content involving cases, statutes, doctrines, or principles that should be in the knowledge graph.

Respond with ONLY the category label (NOISE, NO_ENTITY, or LEGAL_KNOWLEDGE) followed by a brief one-sentence reason.

Passage:
\"\"\"
{passage}
\"\"\"

Classification:"""


def stable_sample_key(chunk_id: str, random_seed: int) -> str:
    payload = f"{random_seed}:{chunk_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def step2_coverage(layer1: Path, layer2: Path, layer3: Path,
                   sample_size: int = 200, model: str = "gpt-4o-mini",
                   random_seed: int = 42):
    print("[Step 2] Coverage analysis + orphan classification...")
    chunks = load_jsonl(layer1 / "chunks.jsonl")
    triples = load_jsonl(layer2 / "clean_triples.jsonl")

    # Drop chunks de PDFs duplicados (consistência com Layer 2)
    manifest = json.loads((layer1.parent / "corpus_manifest.json").read_text())
    dup_docs = {
        (d.get("name") or d.get("file_name"))
        for d in manifest["documents"]
        if d.get("duplicate_of")
    }
    chunks = [c for c in chunks if c["doc_name"] not in dup_docs]

    # Triples covered chunks
    covered_chunk_ids = set()
    for t in triples:
        for cid in t.get("source_chunk_ids", []):
            if cid:
                covered_chunk_ids.add(_strip_chunk_prefix(cid))
    # subjects DocChunk
    for t in triples:
        if t.get("subject_type") == "DocChunk":
            covered_chunk_ids.add(_strip_chunk_prefix(t["subject"]))

    all_chunk_ids = {c["chunk_id"] for c in chunks}
    orphans = sorted(all_chunk_ids - covered_chunk_ids)
    print(f"      total chunks (post-PDF-dedup): {len(chunks)}")
    print(f"      covered (≥1 triple): {len(covered_chunk_ids & all_chunk_ids)}")
    print(f"      orphans: {len(orphans)} ({len(orphans)/len(chunks)*100:.1f}%)")

    # Coverage por documento
    by_doc = defaultdict(lambda: {"total": 0, "covered": 0})
    chunk_to_doc = {c["chunk_id"]: c["doc_name"] for c in chunks}
    for cid in all_chunk_ids:
        doc = chunk_to_doc[cid]
        by_doc[doc]["total"] += 1
        if cid in covered_chunk_ids:
            by_doc[doc]["covered"] += 1

    # ─── Sample orphans estratificado por documento ───
    chunks_by_id = {c["chunk_id"]: c for c in chunks}
    orphans_by_doc = defaultdict(list)
    for cid in orphans:
        orphans_by_doc[chunk_to_doc[cid]].append(cid)

    # Sample proporcional, mínimo 5 por doc
    sample_chunks: list = []
    for doc, cids in orphans_by_doc.items():
        target = max(5, int(sample_size * len(cids) / max(len(orphans), 1)))
        target = min(target, len(cids))
        # Determinístico e reprodutível, mas sem viés de ordem/chunk_id.
        cids_sample_order = sorted(cids, key=lambda cid: stable_sample_key(cid, random_seed))
        sample_chunks.extend(cids_sample_order[:target])
    print(f"      sample for classification: {len(sample_chunks)} chunks")

    # ─── LLM classification (em batch via API) ───
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv(config.PROJECT_ROOT / ".env")
    client = OpenAI()

    classifications = {}
    t0 = time.time()
    for i, cid in enumerate(sample_chunks, 1):
        text = chunks_by_id[cid]["text"][:600]  # trunca para custo
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": ORPHAN_CLASSIFY_PROMPT.format(passage=text)}],
                max_tokens=80,
                temperature=0,
            )
            answer = resp.choices[0].message.content.strip()
            # Extrai categoria do início
            cat = "UNKNOWN"
            for c in ("NOISE", "NO_ENTITY", "LEGAL_KNOWLEDGE"):
                if answer.upper().startswith(c):
                    cat = c
                    break
            classifications[cid] = {"category": cat, "reason": answer[:200]}
        except Exception as e:
            classifications[cid] = {"category": "ERROR", "reason": str(e)[:120]}
        if i % 20 == 0:
            print(f"        classified {i}/{len(sample_chunks)} ({time.time()-t0:.0f}s)")

    cat_counts = Counter(c["category"] for c in classifications.values())
    print(f"      classification: {dict(cat_counts)}")

    # ─── Outputs ───
    orphan_report = {
        "n_chunks_total_post_dedup": len(chunks),
        "n_covered": len(covered_chunk_ids & all_chunk_ids),
        "n_orphan": len(orphans),
        "sample_size": len(sample_chunks),
        "sample_method": "stratified_deterministic_hash_by_document",
        "random_seed": random_seed,
        "classification_model": model,
        "classification_distribution": dict(cat_counts),
        "by_document": {
            doc: {**stats, "coverage_pct": round(100 * stats["covered"] / max(stats["total"], 1), 1)}
            for doc, stats in sorted(by_doc.items())
        },
        "samples": [
            {"chunk_id": cid, "doc_name": chunk_to_doc[cid],
             **classifications[cid]}
            for cid in sample_chunks
        ],
    }
    write_json(layer3 / "orphan_chunks_report.json", orphan_report)

    # coverage_report.md
    rel_dist = Counter(t["relation"] for t in triples)
    type_dist = Counter()
    aliases = load_jsonl(layer2 / "entity_aliases.jsonl")
    for a in aliases:
        if not a.get("filtered"):
            type_dist[a["type"]] += 1

    cov_md = _build_coverage_md(
        n_chunks_total=len(chunks),
        n_covered=len(covered_chunk_ids & all_chunk_ids),
        orphans=orphans,
        cat_counts=cat_counts,
        by_doc=by_doc,
        rel_dist=rel_dist,
        type_dist=type_dist,
        sample_method="stratified_deterministic_hash_by_document",
        random_seed=random_seed,
    )
    (layer3 / "coverage_report.md").write_text(cov_md)
    print(f"      coverage_report.md + orphan_chunks_report.json")

    return {
        "n_orphans": len(orphans),
        "category_distribution": dict(cat_counts),
        "samples": classifications,
    }


def _build_coverage_md(n_chunks_total, n_covered, orphans, cat_counts,
                       by_doc, rel_dist, type_dist,
                       sample_method: str, random_seed: int) -> str:
    lines = [
        "# Coverage Report — Layer 3",
        "",
        f"Build: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Overall Coverage",
        "",
        f"- Total chunks (post PDF dedup): **{n_chunks_total:,}**",
        f"- Chunks covered by ≥1 triple: **{n_covered:,}** "
        f"({n_covered/n_chunks_total*100:.1f}%)",
        f"- Orphan chunks (0 triples): **{len(orphans):,}** "
        f"({len(orphans)/n_chunks_total*100:.1f}%)",
        "",
        "## Orphan Classification (LLM-judge sample)",
        "",
        "Stratified deterministic hash sample classified by `gpt-4o-mini` "
        "into three categories:",
        "",
        f"- Sample method: `{sample_method}`",
        f"- Random seed: `{random_seed}`",
        "",
        "| Category | n | Description |",
        "|---|---|---|",
        f"| `NOISE` | {cat_counts.get('NOISE', 0)} | "
        "Documental noise (headers, page numbers, copyright). No knowledge to recover. |",
        f"| `NO_ENTITY` | {cat_counts.get('NO_ENTITY', 0)} | "
        "Useful prose without identifiable legal entities. Hard to add to KG. |",
        f"| `LEGAL_KNOWLEDGE` | {cat_counts.get('LEGAL_KNOWLEDGE', 0)} | "
        "Substantive legal content. Candidates for orphan recovery (Step 4). |",
        "",
        "## Coverage by Document",
        "",
        "| Document | Total chunks | Covered | Coverage % |",
        "|---|---|---|---|",
    ]
    for doc, stats in sorted(by_doc.items()):
        pct = 100 * stats["covered"] / max(stats["total"], 1)
        lines.append(f"| `{doc}` | {stats['total']:,} | "
                     f"{stats['covered']:,} | {pct:.1f}% |")

    lines += [
        "",
        "## Distribution Statistics",
        "",
        "### Node Types (after Layer 2 normalization, excluding filtered)",
        "",
        "| Type | n |",
        "|---|---|",
    ]
    for typ, n in sorted(type_dist.items(), key=lambda x: -x[1]):
        lines.append(f"| {typ} | {n:,} |")

    lines += [
        "",
        "### Relation Types (canonical triples)",
        "",
        "| Relation | n |",
        "|---|---|",
    ]
    for rel, n in rel_dist.most_common():
        lines.append(f"| `{rel}` | {n:,} |")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════
# STEP 3: Element descriptions (LLM batched, cached)
# ═══════════════════════════════════════════════════════════════════

DESCRIPTION_PROMPT_NODE = """You are a legal AI assistant. For each of the following legal entities, write a concise 1-2 sentence description suitable for a knowledge graph. Base the description on the provided evidence excerpts. Do not invent facts.

Output format: one line per entity, EXACTLY in this format:
ENTITY_ID: description

Entities:
{entities_block}

Descriptions:"""


DESCRIPTION_PROMPT_EDGE = """You are a legal AI assistant. For each of the following legal relationships (edges in a knowledge graph), write a concise 1-2 sentence description explaining the relation, based on evidence. Do not invent facts.

Output format: one line per edge, EXACTLY in this format:
EDGE_ID: description

Edges:
{edges_block}

Descriptions:"""


def step3_descriptions(layer3: Path, batch_size: int = 10,
                        model: str = "gpt-4o-mini"):
    print("[Step 3] Element descriptions via LLM (batched)...")
    nodes = load_jsonl(layer3 / "nodes_enriched.jsonl")
    edges = load_jsonl(layer3 / "edges_enriched.jsonl")
    evidence_rows = load_jsonl(layer3 / "evidence.jsonl")

    # Mapa de evidência por entidade e por aresta
    ev_by_node: dict[str, list] = defaultdict(list)
    for row in evidence_rows:
        ev_by_node[row["subject_canonical"]].append(row["evidence_text"])
        ev_by_node[row["object_canonical"]].append(row["evidence_text"])
    # também usa source_chunks dos próprios edges (já populado)

    ev_by_edge: dict[str, list] = defaultdict(list)
    for row in evidence_rows:
        key = (row["subject_canonical"], row["relation"], row["object_canonical"])
        ev_by_edge[key].append(row["evidence_text"])

    cache_dir = config.PROCESSED_DIR / "layer3_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    nodes_cache_path = cache_dir / "node_descriptions.json"
    edges_cache_path = cache_dir / "edge_descriptions.json"

    nodes_cache = json.loads(nodes_cache_path.read_text()) if nodes_cache_path.exists() else {}
    edges_cache = json.loads(edges_cache_path.read_text()) if edges_cache_path.exists() else {}

    print(f"      cache: {len(nodes_cache)} node descriptions, "
          f"{len(edges_cache)} edge descriptions already")

    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv(config.PROJECT_ROOT / ".env")
    client = OpenAI()

    # ─── Node descriptions ───
    pending_nodes = [n for n in nodes if n["node_id"] not in nodes_cache]
    print(f"      pending node descriptions: {len(pending_nodes)}")
    t0 = time.time()
    for batch_idx in range(0, len(pending_nodes), batch_size):
        batch = pending_nodes[batch_idx:batch_idx + batch_size]
        # Prompt block
        block_lines = []
        for n in batch:
            ev_strs = ev_by_node.get(n["node_id"], [])[:5]  # max 5 evidences
            ev_joined = " | ".join(e for e in ev_strs if e) or "(no evidence available)"
            ev_joined = ev_joined[:600]  # token budget
            block_lines.append(
                f"- {n['node_id']} (type={n['type']}, name=\"{n['name']}\")\n"
                f"  Evidence: {ev_joined}"
            )
        block = "\n\n".join(block_lines)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user",
                           "content": DESCRIPTION_PROMPT_NODE.format(entities_block=block)}],
                max_tokens=batch_size * 80,
                temperature=0.2,
            )
            answer = resp.choices[0].message.content.strip()
            # Parse linhas formato "ENTITY_ID: description"
            for n in batch:
                desc = ""
                for line in answer.split("\n"):
                    if line.startswith(n["node_id"] + ":"):
                        desc = line[len(n["node_id"]) + 1:].strip()
                        break
                if not desc:
                    # fallback: use type+name as basic description
                    desc = f"A {n['type']} entity referring to '{n['name']}'."
                nodes_cache[n["node_id"]] = desc
        except Exception as e:
            print(f"      [warn] node batch failed: {e}")
            for n in batch:
                nodes_cache[n["node_id"]] = f"A {n['type']} entity referring to '{n['name']}'."

        # Persist cache periodicamente
        if (batch_idx // batch_size) % 20 == 0:
            nodes_cache_path.write_text(json.dumps(nodes_cache, ensure_ascii=False))
            elapsed = time.time() - t0
            done = batch_idx + len(batch)
            rate = done / max(elapsed, 1) * 60
            eta = (len(pending_nodes) - done) / max(rate / 60, 0.001)
            print(f"        nodes {done}/{len(pending_nodes)} "
                  f"({rate:.0f}/min, ETA {eta/60:.1f}min)")

    nodes_cache_path.write_text(json.dumps(nodes_cache, ensure_ascii=False))

    # ─── Edge descriptions ───
    pending_edges = [e for e in edges if e["edge_id"] not in edges_cache]
    print(f"      pending edge descriptions: {len(pending_edges)}")
    t0 = time.time()
    for batch_idx in range(0, len(pending_edges), batch_size):
        batch = pending_edges[batch_idx:batch_idx + batch_size]
        block_lines = []
        for e in batch:
            key = (e["source"], e["relation"], e["target"])
            ev_strs = ev_by_edge.get(key, [])[:3]
            ev_joined = " | ".join(s for s in ev_strs if s) or "(no evidence)"
            ev_joined = ev_joined[:600]
            block_lines.append(
                f"- {e['edge_id']}: {e['source']} --{e['relation']}--> {e['target']}\n"
                f"  Evidence: {ev_joined}"
            )
        block = "\n\n".join(block_lines)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user",
                           "content": DESCRIPTION_PROMPT_EDGE.format(edges_block=block)}],
                max_tokens=batch_size * 80,
                temperature=0.2,
            )
            answer = resp.choices[0].message.content.strip()
            for e in batch:
                desc = ""
                for line in answer.split("\n"):
                    if line.startswith(e["edge_id"] + ":"):
                        desc = line[len(e["edge_id"]) + 1:].strip()
                        break
                if not desc:
                    desc = f"{e['source']} {e['relation']} {e['target']}."
                edges_cache[e["edge_id"]] = desc
        except Exception as ex:
            print(f"      [warn] edge batch failed: {ex}")
            for e in batch:
                edges_cache[e["edge_id"]] = f"{e['source']} {e['relation']} {e['target']}."

        if (batch_idx // batch_size) % 20 == 0:
            edges_cache_path.write_text(json.dumps(edges_cache, ensure_ascii=False))
            elapsed = time.time() - t0
            done = batch_idx + len(batch)
            rate = done / max(elapsed, 1) * 60
            eta = (len(pending_edges) - done) / max(rate / 60, 0.001)
            print(f"        edges {done}/{len(pending_edges)} "
                  f"({rate:.0f}/min, ETA {eta/60:.1f}min)")

    edges_cache_path.write_text(json.dumps(edges_cache, ensure_ascii=False))

    # ─── Inject descriptions into nodes/edges and rewrite ───
    print("      injecting descriptions into nodes_enriched + edges_enriched...")
    for n in nodes:
        n["description"] = nodes_cache.get(n["node_id"], "")
        n["description_model"] = model
    for e in edges:
        e["description"] = edges_cache.get(e["edge_id"], "")
        e["description_model"] = model

    write_jsonl(layer3 / "nodes_enriched.jsonl", nodes)
    write_jsonl(layer3 / "edges_enriched.jsonl", edges)

    return {
        "n_node_descriptions": len(nodes_cache),
        "n_edge_descriptions": len(edges_cache),
        "model": model,
    }


# ═══════════════════════════════════════════════════════════════════
# STEP 4: Orphan recovery seletivo
# ═══════════════════════════════════════════════════════════════════

RECOVERY_PROMPT = """You are a legal AI assistant. The following passage was identified as containing legal knowledge but missed by the original extraction. Extract ONLY abstract doctrinal entities (LegalConcept, LegalPrinciple, LegalDoctrine, LegalRight, LegalTest) — do NOT extract Cases, Statutes, or Courts.

Output format: one entity per line, format:
TYPE: name

If no doctrinal entities are present, respond with: NONE

Passage:
\"\"\"
{passage}
\"\"\"

Doctrinal entities:"""


def step4_recovery(layer1: Path, layer3: Path, model: str = "gpt-4o-mini",
                    max_recoveries: int = 500):
    print("[Step 4] Orphan recovery (selective LLM extraction)...")
    orphan_report_path = layer3 / "orphan_chunks_report.json"
    if not orphan_report_path.exists():
        print("      [skip] orphan_chunks_report.json missing — run --only coverage first")
        return None

    report = json.loads(orphan_report_path.read_text())
    chunks = load_jsonl(layer1 / "chunks.jsonl")
    chunks_by_id = {c["chunk_id"]: c for c in chunks}

    # Filter only LEGAL_KNOWLEDGE samples
    candidates = [
        s for s in report["samples"]
        if s["category"] == "LEGAL_KNOWLEDGE"
    ][:max_recoveries]
    print(f"      candidates classified as LEGAL_KNOWLEDGE: {len(candidates)}")

    if not candidates:
        write_jsonl(layer3 / "recovered_entities.jsonl", [])
        return {"n_recovered": 0}

    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv(config.PROJECT_ROOT / ".env")
    client = OpenAI()

    recovered = []
    t0 = time.time()
    valid_types = {"LegalConcept", "LegalPrinciple", "LegalDoctrine", "LegalRight", "LegalTest"}
    for i, cand in enumerate(candidates, 1):
        cid = cand["chunk_id"]
        text = chunks_by_id[cid]["text"][:1200]
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": RECOVERY_PROMPT.format(passage=text)}],
                max_tokens=300,
                temperature=0,
            )
            answer = resp.choices[0].message.content.strip()
        except Exception as e:
            print(f"      [warn] recovery failed for {cid}: {e}")
            continue

        if answer.upper().startswith("NONE"):
            continue

        for line in answer.split("\n"):
            line = line.strip()
            if not line or ":" not in line:
                continue
            type_part, _, name_part = line.partition(":")
            type_part = type_part.strip()
            name_part = name_part.strip().rstrip(".,;:")
            if type_part not in valid_types:
                continue
            if len(name_part) < 3:
                continue
            recovered.append({
                "chunk_id": cid,
                "doc_name": cand["doc_name"],
                "entity_type": type_part,
                "entity_name": name_part.lower(),
                "extraction_model": model,
                "kg_version": DATASET_VERSION,
            })
        if i % 20 == 0:
            print(f"        recovered from {i}/{len(candidates)} chunks "
                  f"({time.time()-t0:.0f}s, {len(recovered)} entities so far)")

    write_jsonl(layer3 / "recovered_entities.jsonl", recovered)
    print(f"      {len(recovered)} doctrinal entities recovered from "
          f"{len(set(r['chunk_id'] for r in recovered))} chunks")
    return {"n_recovered": len(recovered),
            "n_chunks_recovered_from": len({r["chunk_id"] for r in recovered})}


# ═══════════════════════════════════════════════════════════════════
# Enrichment report
# ═══════════════════════════════════════════════════════════════════

def write_enrichment_report(layer3: Path, results: dict):
    def _fmt(v):
        return f"{v:,}" if isinstance(v, (int, float)) else str(v)

    lines = [
        "# Enrichment Report — Layer 3",
        "",
        f"Build: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Step 1 — Entity-only graph",
        "",
    ]
    g = results.get("graph") or {}
    if not g and (layer3 / "graph_exports" / "graph_stats.json").exists():
        graph_stats = json.loads((layer3 / "graph_exports" / "graph_stats.json").read_text())
        g = {
            "n_nodes": graph_stats.get("n_nodes"),
            "n_edges": graph_stats.get("n_edges"),
            "n_chunk_mentions": count_jsonl(layer3 / "chunk_mentions.jsonl")
            if (layer3 / "chunk_mentions.jsonl").exists() else "?",
            "n_evidence_rows": count_jsonl(layer3 / "evidence.jsonl")
            if (layer3 / "evidence.jsonl").exists() else "?",
        }
    if g:
        lines.append(f"- Nodes: **{_fmt(g.get('n_nodes', '?'))}**")
        lines.append(f"- Edges: **{_fmt(g.get('n_edges', '?'))}**")
        lines.append(f"- Chunk mentions (CITES/REFERENCES_STATUTE preserved): "
                     f"**{_fmt(g.get('n_chunk_mentions', '?'))}** chunks")
        lines.append(f"- Evidence rows: **{_fmt(g.get('n_evidence_rows', '?'))}**")
    else:
        lines.append("_(skipped or not run)_")

    lines += [
        "",
        "Exports: `entity_graph.graphml`, `entity_graph.json`, "
        "`entity_graph_nodes.parquet`, `entity_graph_edges.parquet`, `graph_stats.json`.",
        "",
        "## Step 2 — Coverage + Orphan classification",
        "",
    ]
    cov = results.get("coverage") or {}
    if cov:
        lines.append(f"- Orphan chunks: **{_fmt(cov.get('n_orphans', '?'))}**")
        for cat, n in cov.get("category_distribution", {}).items():
            lines.append(f"- `{cat}`: {n}")
    else:
        lines.append("_(skipped or not run)_")

    lines += [
        "",
        "## Step 3 — Element descriptions (LLM)",
        "",
    ]
    desc = results.get("descriptions") or {}
    if desc:
        lines.append(f"- Node descriptions: **{_fmt(desc.get('n_node_descriptions', '?'))}**")
        lines.append(f"- Edge descriptions: **{_fmt(desc.get('n_edge_descriptions', '?'))}**")
        lines.append(f"- Model: `{desc.get('model', 'gpt-4o-mini')}`")
    else:
        lines.append("_(skipped or not run)_")

    lines += [
        "",
        "## Step 4 — Orphan recovery",
        "",
    ]
    rec = results.get("recovery") or {}
    if rec:
        lines.append(f"- Doctrinal entities recovered: **{_fmt(rec.get('n_recovered', '?'))}**")
        lines.append(f"- From chunks: **{_fmt(rec.get('n_chunks_recovered_from', '?'))}**")
    else:
        lines.append("_(skipped or not run)_")

    (layer3 / "enrichment_report.md").write_text("\n".join(lines))


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    global DATASET_VERSION

    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", default=None)
    parser.add_argument("--dataset-version", default=DATASET_VERSION)
    parser.add_argument("--only", choices=["graph", "coverage", "desc", "recovery"],
                        help="Run only this step")
    parser.add_argument("--skip", nargs="+", default=[],
                        choices=["graph", "coverage", "desc", "recovery"])
    parser.add_argument("--coverage-sample", type=int, default=200,
                        help="Sample size for orphan classification (LLM)")
    parser.add_argument("--random-seed", type=int, default=42,
                        help="Seed for deterministic hash sampling")
    parser.add_argument("--max-recoveries", type=int, default=500,
                        help="Cap on chunks for orphan recovery")
    parser.add_argument("--model", default="gpt-4o-mini")
    args = parser.parse_args()

    DATASET_VERSION = args.dataset_version
    release = resolve_project_path(args.release_dir) if args.release_dir else (
        config.PROJECT_ROOT / "data" / "releases" / DATASET_VERSION
    )
    layer1 = release / "layer1_raw"
    layer2 = release / "layer2_clean"
    layer3 = release / "layer3_enriched"
    layer3.mkdir(parents=True, exist_ok=True)

    steps_to_run = ["graph", "coverage", "desc", "recovery"]
    if args.only:
        steps_to_run = [args.only]
    else:
        steps_to_run = [s for s in steps_to_run if s not in args.skip]

    results = {}
    if "graph" in steps_to_run:
        results["graph"] = step1_graph(layer2, layer3)
    if "coverage" in steps_to_run:
        results["coverage"] = step2_coverage(layer1, layer2, layer3,
                                              sample_size=args.coverage_sample,
                                              model=args.model,
                                              random_seed=args.random_seed)
    if "desc" in steps_to_run:
        results["descriptions"] = step3_descriptions(layer3, model=args.model)
    if "recovery" in steps_to_run:
        results["recovery"] = step4_recovery(layer1, layer3, model=args.model,
                                              max_recoveries=args.max_recoveries)

    write_enrichment_report(layer3, results)
    print(f"\nLayer 3 build complete: {layer3}")


if __name__ == "__main__":
    main()
