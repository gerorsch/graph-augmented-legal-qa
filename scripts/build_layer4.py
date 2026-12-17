"""
Build Layer 4 (GraphRAG Index) — Semanas 5-6 do plano de publicação.

Três etapas:
  1. leiden    — Leiden hierárquico via graspologic (sem LLM, rápido)
  2. summaries — Community summaries com schema §E.2 do paper (LLM, caro)
  3. validate  — Validação automática de grounding rules (sem LLM)

Outputs em data/releases/legal_kg_v1/layer4_graphrag/:
    leiden_communities.jsonl
    community_memberships.jsonl
    community_edges.jsonl
    community_reports.jsonl
    community_report_prompt.md
    community_report_validation.md
    leiden_config.json

Uso:
    python scripts/build_layer4.py                  # tudo
    python scripts/build_layer4.py --only leiden    # só Step 1
    python scripts/build_layer4.py --only summaries # Step 2 (LLM, requires Step 1)
    python scripts/build_layer4.py --only validate  # Step 3 (requires Step 2)
"""
from __future__ import annotations

import argparse
import json
import os
import re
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


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().strip().split("\n") if l]


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


# ═══════════════════════════════════════════════════════════════════
# STEP 1: Leiden hierarchical
# ═══════════════════════════════════════════════════════════════════

def step1_leiden(layer3: Path, layer4: Path,
                  max_cluster_size: int = 100,
                  resolution: float = 1.0,
                  random_seed: int = 42):
    """
    Leiden hierárquico sobre o grafo entity-only do Layer 3.
    Usa weight_freq como peso (paper §3.1.3).
    Detecta níveis recursivamente até max_cluster_size.
    """
    print("[Step 1] Leiden hierarchical community detection...")
    layer4.mkdir(parents=True, exist_ok=True)

    nodes = load_jsonl(layer3 / "nodes_enriched.jsonl")
    edges = load_jsonl(layer3 / "edges_enriched.jsonl")

    # ─── Construir grafo NÃO-direcionado (Leiden) ───
    # Agregar edges paralelas/anti-paralelas entre mesmo par (subject↔object)
    import networkx as nx
    G = nx.Graph()
    for n in nodes:
        G.add_node(n["node_id"], type=n["type"], name=n["name"])
    for e in edges:
        # se já existe edge (independente de direção), soma weight_freq
        u, v = sorted([e["source"], e["target"]])
        if G.has_edge(u, v):
            G[u][v]["weight"] += e["weight_freq"]
        else:
            G.add_edge(u, v, weight=e["weight_freq"])

    print(f"      undirected graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # ─── Run hierarchical Leiden ───
    from graspologic.partition import hierarchical_leiden
    print(f"      running hierarchical_leiden (max_cluster_size={max_cluster_size}, "
          f"resolution={resolution}, seed={random_seed})...")
    t0 = time.time()
    clusters = hierarchical_leiden(
        G,
        max_cluster_size=max_cluster_size,
        resolution=resolution,
        random_seed=random_seed,
        weight_attribute="weight",
        is_weighted=True,
        check_directed=False,
    )
    print(f"      Leiden done in {time.time()-t0:.1f}s, "
          f"{len(clusters)} membership rows")

    # graspologic retorna lista de objetos com node, cluster, level, parent_cluster, is_final_cluster
    # Estrutura para inferir hierarquia:
    #   - level 0 = root partition
    #   - level N = sub-divisões recursivas
    # ─── Agrupar por (level, cluster) ───
    level_cluster_to_nodes: dict[tuple[int, int], list] = defaultdict(list)
    node_path: dict[str, list] = defaultdict(list)  # node_id → [(level, cluster), ...]
    parent_map: dict[tuple[int, int], tuple] = {}  # (level, cluster) → (level-1, parent_cluster)
    for c in clusters:
        node_id = c.node
        lvl = c.level
        cid = c.cluster
        level_cluster_to_nodes[(lvl, cid)].append(node_id)
        node_path[node_id].append((lvl, cid))
        if c.parent_cluster is not None:
            parent_map[(lvl, cid)] = (lvl - 1, c.parent_cluster)

    levels = sorted(set(lvl for lvl, _ in level_cluster_to_nodes))
    print(f"      hierarchy levels: {levels} "
          f"({sum(1 for k in level_cluster_to_nodes) } communities total)")

    # ─── Build community records ───
    edge_lookup = defaultdict(list)
    for e in edges:
        edge_lookup[e["source"]].append(e)
        edge_lookup[e["target"]].append(e)

    nodes_by_id = {n["node_id"]: n for n in nodes}

    leiden_communities = []
    community_memberships = []
    community_edges_records = []

    for (lvl, cid), node_ids in sorted(level_cluster_to_nodes.items()):
        community_id = f"L{lvl}_{cid:04d}"
        node_set = set(node_ids)
        # Edges fully inside community (both endpoints in)
        comm_edges_inside = []
        for nid in node_ids:
            for e in edge_lookup.get(nid, []):
                if e["source"] in node_set and e["target"] in node_set:
                    comm_edges_inside.append(e["edge_id"])
        comm_edges_inside = sorted(set(comm_edges_inside))

        parent = parent_map.get((lvl, cid))
        parent_id = f"L{parent[0]}_{parent[1]:04d}" if parent else None

        # Source chunks aggregated from member nodes (top-100)
        source_chunks: set = set()
        for nid in node_ids:
            for cid_chunk in nodes_by_id.get(nid, {}).get("source_chunks", []):
                source_chunks.add(cid_chunk)

        leiden_communities.append({
            "community_id": community_id,
            "level": lvl,
            "parent_community": parent_id,
            "n_nodes": len(node_ids),
            "n_edges_internal": len(comm_edges_inside),
            "node_ids": sorted(node_ids),
            "edge_ids": comm_edges_inside,
            "source_chunks": sorted(source_chunks)[:200],  # cap
        })

        for nid in node_ids:
            community_memberships.append({
                "community_id": community_id,
                "level": lvl,
                "node_id": nid,
                "node_short_id": nodes_by_id.get(nid, {}).get("node_short_id"),
            })

        for eid in comm_edges_inside:
            community_edges_records.append({
                "community_id": community_id,
                "level": lvl,
                "edge_id": eid,
            })

    # ─── Save outputs ───
    write_jsonl(layer4 / "leiden_communities.jsonl", leiden_communities)
    write_jsonl(layer4 / "community_memberships.jsonl", community_memberships)
    write_jsonl(layer4 / "community_edges.jsonl", community_edges_records)
    write_json(layer4 / "leiden_config.json", {
        "library": "graspologic",
        "function": "hierarchical_leiden",
        "max_cluster_size": max_cluster_size,
        "resolution": resolution,
        "random_seed": random_seed,
        "weight_attribute": "weight_freq",
        "n_input_nodes": G.number_of_nodes(),
        "n_input_edges": G.number_of_edges(),
        "levels_detected": levels,
        "n_communities_total": len(leiden_communities),
        "n_communities_per_level": {
            str(lvl): sum(1 for c in leiden_communities if c["level"] == lvl)
            for lvl in levels
        },
    })

    # ─── Stats ───
    by_level = defaultdict(list)
    for c in leiden_communities:
        by_level[c["level"]].append(c)
    print(f"      communities by level:")
    for lvl in sorted(by_level):
        comms = by_level[lvl]
        sizes = [c["n_nodes"] for c in comms]
        print(f"        L{lvl}: {len(comms)} communities, "
              f"sizes min/median/max = {min(sizes)}/{sorted(sizes)[len(sizes)//2]}/{max(sizes)}")

    return {
        "n_communities_total": len(leiden_communities),
        "levels": levels,
        "by_level": {lvl: sum(1 for c in leiden_communities if c["level"] == lvl)
                     for lvl in levels},
    }


# ═══════════════════════════════════════════════════════════════════
# STEP 2: Community summaries (schema §E.2 do paper)
# ═══════════════════════════════════════════════════════════════════

# Adaptado de §E.2 do paper para domínio jurídico, mantendo grounding rules
COMMUNITY_REPORT_PROMPT = """---Role---

You are an AI assistant that helps a human analyst perform information discovery in a legal knowledge graph. The graph contains entities (cases, statutes, doctrines, principles, tests, etc.) and relationships extracted from legal textbooks.

---Goal---

Write a comprehensive report of a community of legal entities, given a list of entities and relationships in the community. The report will help legal researchers understand the community's central concepts, doctrinal connections, and references. The content of the report includes an overview of the community's key entities, their relationships, doctrinal salience, and noteworthy findings.

---Report Structure---

Output a single JSON object with the following keys:

- "title": short specific name representing the community's central legal theme. Include 1-2 representative entity names if possible.
- "summary": executive summary (3-4 sentences) of the community's overall structure: how its entities relate, what doctrinal area they cover, and significant patterns.
- "rating": a float 0-10 representing **legal/doctrinal salience** — how central this community is to legal reasoning in the corpus (higher = more foundational/widely-cited).
- "rating_explanation": single sentence explaining the rating.
- "findings": array of 5-10 key insights about the community. Each finding has:
  - "summary": single sentence summary of the insight.
  - "explanation": multi-sentence explanation grounded in the data with references in the format: [Data: Entities (id1, id2, ...); Relationships (rel_id1, ...); Chunks (chunk_id1, ...)]

---Grounding Rules---

- Every claim must reference supporting data using [Data: Entities (...); Relationships (...); Chunks (...)] format.
- Use the numeric short_ids for Entities and Relationships, and chunk_id strings for Chunks.
- Do not list more than 5 ids per reference. Use "+more" if there are more.
- Do not invent facts. If supporting evidence is missing, do not include the claim.
- Adapt the rating to **doctrinal/legal salience** in the corpus, not real-world impact.

---Example output---

{{"title": "Strict Scrutiny and Equal Protection", "summary": "This community focuses on the strict scrutiny standard ...", "rating": 8.0, "rating_explanation": "High doctrinal salience: foundational standard of constitutional review.", "findings": [{{"summary": "Strict scrutiny is triggered by suspect classifications.", "explanation": "Race-based classifications categorically trigger strict scrutiny under Equal Protection [Data: Entities (7, 12); Relationships (42, 53); Chunks (a6f2745c11eb)]"}}]}}

---Real Data---

{community_block}

---Output---
"""


def _format_community_block(community: dict, nodes_by_id: dict, edges_by_id: dict,
                              token_budget: int = 6000) -> str:
    """
    Formata o bloco de input pra o LLM, respeitando token budget.

    Prioriza nodes/edges por degree (proxy de prominência, paper §3.1.5 leaf-level).
    Para higher-level: substituiria element summaries por sub-community summaries
    (não implementado no v1 — todos os levels usam element summaries).
    """
    cid = community["community_id"]
    node_ids = community["node_ids"]
    edge_ids = community["edge_ids"]

    # Sort nodes by degree desc
    member_nodes = [nodes_by_id[nid] for nid in node_ids if nid in nodes_by_id]
    member_nodes.sort(key=lambda n: -n["degree"])

    # Sort edges by degree of endpoints
    member_edges = [edges_by_id[eid] for eid in edge_ids if eid in edges_by_id]
    member_edges.sort(key=lambda e:
                      -(nodes_by_id.get(e["source"], {}).get("degree", 0) +
                        nodes_by_id.get(e["target"], {}).get("degree", 0)))

    lines = [f"Community: {cid} (level {community['level']}, "
             f"{community['n_nodes']} entities, {community['n_edges_internal']} relationships)"]
    lines.append("")
    lines.append("Entities (id | type | name | description):")
    char_budget = token_budget * 4  # rough chars-per-token
    used = 0
    n_included = 0
    for n in member_nodes:
        line = (f"  {n['node_short_id']} | {n['type']} | {n['name']} | "
                f"{n['description'][:200] if n['description'] else '(no description)'}")
        if used + len(line) > char_budget * 0.6:  # 60% budget para entities
            lines.append(f"  ... (+{len(member_nodes) - n_included} more entities)")
            break
        lines.append(line)
        used += len(line)
        n_included += 1

    lines.append("")
    lines.append("Relationships (id | source_id --relation--> target_id | description):")
    e_included = 0
    for e in member_edges:
        s_node = nodes_by_id.get(e["source"], {})
        t_node = nodes_by_id.get(e["target"], {})
        s_id = s_node.get("node_short_id", "?")
        t_id = t_node.get("node_short_id", "?")
        line = (f"  {e['edge_short_id']} | {s_id} --{e['relation']}--> {t_id} | "
                f"{e['description'][:200] if e['description'] else '(no description)'}")
        if used + len(line) > char_budget:
            lines.append(f"  ... (+{len(member_edges) - e_included} more relationships)")
            break
        lines.append(line)
        used += len(line)
        e_included += 1

    return "\n".join(lines)


def step2_summaries(layer3: Path, layer4: Path, model: str = "gpt-4o-mini",
                     max_communities: int = None, token_budget: int = 6000,
                     min_community_size: int = 3):
    """Generate community reports following paper §E.2 schema.

    Communities with `n_nodes < min_community_size` are skipped (they do not
    yield substantive summaries — typically isolated pairs). They remain in
    leiden_communities.jsonl for completeness but get no LLM-generated report.
    """
    print("[Step 2] Community summaries (paper §E.2 schema)...")

    nodes = load_jsonl(layer3 / "nodes_enriched.jsonl")
    edges = load_jsonl(layer3 / "edges_enriched.jsonl")
    nodes_by_id = {n["node_id"]: n for n in nodes}
    edges_by_id = {e["edge_id"]: e for e in edges}

    all_communities = load_jsonl(layer4 / "leiden_communities.jsonl")
    communities = [c for c in all_communities if c["n_nodes"] >= min_community_size]
    print(f"      communities (n_nodes >= {min_community_size}): "
          f"{len(communities)} of {len(all_communities)} total")
    if max_communities:
        communities = communities[:max_communities]
        print(f"      capped at: {len(communities)}")

    # Persist prompt template
    (layer4 / "community_report_prompt.md").write_text(
        "# Community Report Generation Prompt\n\n"
        "Adapted from Edge et al., 2024 (GraphRAG paper §E.2) for legal domain.\n\n"
        "Key adaptations:\n"
        "- `rating` redefined as **doctrinal/legal salience** (vs. impact severity in original).\n"
        "- Grounding format: `[Data: Entities (short_ids); Relationships (short_ids); Chunks (chunk_ids)]`.\n"
        "- Findings constrained to 5-10 per community.\n\n"
        "## Prompt template\n\n"
        "```\n" + COMMUNITY_REPORT_PROMPT + "\n```\n"
    )

    # Cache em disco
    cache_dir = config.PROCESSED_DIR / "layer4_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "community_reports.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    print(f"      cache: {len(cache)} reports")

    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv(config.PROJECT_ROOT / ".env")
    client = OpenAI(timeout=60.0, max_retries=2)

    pending = [c for c in communities if c["community_id"] not in cache]
    print(f"      pending: {len(pending)} communities")

    def _summarize_one(comm):
        """Gera o report de UMA comunidade. Thread-safe: só lê estruturas
        compartilhadas e retorna o dict (a escrita no cache é feita no main thread)."""
        block = _format_community_block(comm, nodes_by_id, edges_by_id,
                                          token_budget=token_budget)
        prompt = COMMUNITY_REPORT_PROMPT.format(community_block=block)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2000,
                temperature=0.2,
                response_format={"type": "json_object"},
            )
            answer = resp.choices[0].message.content.strip()
            try:
                report = json.loads(answer)
            except json.JSONDecodeError:
                m = re.search(r"\{.*\}", answer, re.DOTALL)
                report = json.loads(m.group()) if m else {}
            return {
                "community_id": comm["community_id"],
                "level": comm["level"],
                **report,
                "node_ids": comm["node_ids"],
                "edge_ids": comm["edge_ids"],
                "source_chunks": comm["source_chunks"],
                "n_findings": len(report.get("findings", [])),
                "kg_version": DATASET_VERSION,
                "generation_model": model,
                "generation_prompt": "community_report_prompt_v1",
            }
        except Exception as e:
            print(f"      [warn] community {comm['community_id']} failed: {str(e)[:120]}", flush=True)
            return {
                "community_id": comm["community_id"],
                "level": comm["level"],
                "title": "(generation failed)",
                "summary": "",
                "rating": 0.0,
                "findings": [],
                "node_ids": comm["node_ids"],
                "edge_ids": comm["edge_ids"],
                "source_chunks": comm["source_chunks"],
                "kg_version": DATASET_VERSION,
                "generation_model": model,
                "error": str(e)[:200],
            }

    # Paraleliza as chamadas (I/O-bound). max_retries=2 no client cobre transitórios.
    from concurrent.futures import ThreadPoolExecutor, as_completed
    t0 = time.time()
    max_workers = int(os.getenv("LAYER4_SUMMARY_WORKERS", "8"))
    print(f"      summarizing with {max_workers} workers...", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_summarize_one, comm): comm for comm in pending}
        for fut in as_completed(futures):
            rec = fut.result()
            cache[rec["community_id"]] = rec
            done += 1
            if done % 20 == 0:
                cache_path.write_text(json.dumps(cache, ensure_ascii=False))
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1) * 60
                eta = (len(pending) - done) / max(rate / 60, 0.001)
                print(f"        {done}/{len(pending)} ({rate:.0f}/min, ETA {eta/60:.1f}min)", flush=True)

    cache_path.write_text(json.dumps(cache, ensure_ascii=False))

    # ─── Output community_reports.jsonl (sorted by community_id) ───
    reports = [cache[c["community_id"]] for c in communities if c["community_id"] in cache]
    reports.sort(key=lambda r: r["community_id"])
    write_jsonl(layer4 / "community_reports.jsonl", reports)
    print(f"      wrote {len(reports)} community reports")

    # Stats
    n_failed = sum(1 for r in reports if r.get("title") == "(generation failed)")
    n_findings_total = sum(len(r.get("findings", [])) for r in reports)
    print(f"      {n_failed} failed, {len(reports)-n_failed} succeeded, "
          f"{n_findings_total} total findings")

    return {
        "n_reports": len(reports),
        "n_failed": n_failed,
        "n_findings_total": n_findings_total,
    }


# ═══════════════════════════════════════════════════════════════════
# STEP 3: Validation
# ═══════════════════════════════════════════════════════════════════

GROUNDING_RE = re.compile(
    r"\[Data:\s*"
    r"(?:Entities\s*\(([^)]*)\))?\s*;?\s*"
    r"(?:Relationships\s*\(([^)]*)\))?\s*;?\s*"
    r"(?:Chunks\s*\(([^)]*)\))?\s*"
    r"\]",
    re.IGNORECASE,
)


def step3_validate(layer3: Path, layer4: Path):
    """Validates that every finding has grounding and IDs exist."""
    print("[Step 3] Validating community reports...")

    nodes = load_jsonl(layer3 / "nodes_enriched.jsonl")
    edges = load_jsonl(layer3 / "edges_enriched.jsonl")
    chunks_meta = load_jsonl(layer3.parent / "layer1_raw" / "chunks_meta.jsonl")
    valid_node_short = {n["node_short_id"] for n in nodes}
    valid_edge_short = {e["edge_short_id"] for e in edges}
    valid_chunk_ids = {c["chunk_id"] for c in chunks_meta}

    reports = load_jsonl(layer4 / "community_reports.jsonl")

    n_findings = 0
    n_findings_with_grounding = 0
    n_findings_full_valid = 0
    invalid_refs: list = []
    findings_no_grounding: list = []

    for report in reports:
        for f in report.get("findings", []):
            n_findings += 1
            text = f.get("explanation", "") + " " + f.get("summary", "")
            matches = GROUNDING_RE.findall(text)
            if not matches:
                findings_no_grounding.append({
                    "community_id": report["community_id"],
                    "finding_summary": f.get("summary", "")[:120],
                })
                continue
            n_findings_with_grounding += 1
            # Validar IDs
            all_valid = True
            for ent_str, rel_str, chunk_str in matches:
                for x in re.findall(r"\d+", ent_str or ""):
                    if int(x) not in valid_node_short:
                        invalid_refs.append({
                            "community_id": report["community_id"],
                            "type": "entity",
                            "id": x,
                        })
                        all_valid = False
                for x in re.findall(r"\d+", rel_str or ""):
                    if int(x) not in valid_edge_short:
                        invalid_refs.append({
                            "community_id": report["community_id"],
                            "type": "relationship",
                            "id": x,
                        })
                        all_valid = False
                for x in re.findall(r"[a-f0-9]{8,16}", chunk_str or ""):
                    if x not in valid_chunk_ids:
                        invalid_refs.append({
                            "community_id": report["community_id"],
                            "type": "chunk",
                            "id": x,
                        })
                        all_valid = False
            if all_valid:
                n_findings_full_valid += 1

    # ─── Validation report markdown ───
    pct_grounded = 100 * n_findings_with_grounding / max(n_findings, 1)
    pct_valid = 100 * n_findings_full_valid / max(n_findings, 1)
    md = f"""# Community Report Validation

Build: {datetime.now(timezone.utc).isoformat()}

## Summary

- **Reports validated**: {len(reports):,}
- **Total findings**: {n_findings:,}
- **Findings with grounding**: {n_findings_with_grounding:,} ({pct_grounded:.1f}%)
- **Findings with all valid IDs**: {n_findings_full_valid:,} ({pct_valid:.1f}%)
- **Findings missing grounding**: {len(findings_no_grounding):,}
- **Invalid ID references**: {len(invalid_refs):,}

## Pass criteria (per plan §4.3)

> 100% of findings must have references to entities, edges, or chunks of Layer 3.

Status: **{'PASS' if pct_grounded == 100 else 'FAIL — see findings without grounding'}**

## Sample of findings without grounding (first 20)

"""
    for f in findings_no_grounding[:20]:
        md += f"- `{f['community_id']}`: {f['finding_summary']}\n"

    md += f"""
## Invalid reference summary

Total: {len(invalid_refs)}
"""
    by_type = Counter(r["type"] for r in invalid_refs)
    for t, n in by_type.most_common():
        md += f"- `{t}`: {n}\n"

    (layer4 / "community_report_validation.md").write_text(md)
    print(f"      {pct_grounded:.0f}% grounded, {pct_valid:.0f}% fully valid")
    print(f"      report: {layer4}/community_report_validation.md")

    return {
        "n_findings": n_findings,
        "n_grounded": n_findings_with_grounding,
        "pct_grounded": pct_grounded,
        "pct_valid_ids": pct_valid,
    }


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    global DATASET_VERSION, RELEASE_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", default=None)
    parser.add_argument("--dataset-version", default=DATASET_VERSION)
    parser.add_argument("--only", choices=["leiden", "summaries", "validate"])
    parser.add_argument("--skip", nargs="+", default=[],
                        choices=["leiden", "summaries", "validate"])
    parser.add_argument("--leiden-max-cluster", type=int, default=100)
    parser.add_argument("--leiden-resolution", type=float, default=1.0)
    parser.add_argument("--leiden-seed", type=int, default=42)
    parser.add_argument("--summaries-max", type=int, default=None,
                        help="Cap on community summaries (for cost control)")
    parser.add_argument("--summaries-min-size", type=int, default=3,
                        help="Skip communities with fewer than N nodes (default 3)")
    parser.add_argument("--summaries-token-budget", type=int, default=6000)
    parser.add_argument("--model", default="gpt-4o-mini")
    args = parser.parse_args()

    DATASET_VERSION = args.dataset_version
    RELEASE_DIR = config.PROJECT_ROOT / "data" / "releases" / DATASET_VERSION
    release = Path(args.release_dir) if args.release_dir else RELEASE_DIR
    layer3 = release / "layer3_enriched"
    layer4 = release / "layer4_graphrag"
    layer4.mkdir(parents=True, exist_ok=True)

    steps = ["leiden", "summaries", "validate"]
    if args.only:
        steps = [args.only]
    else:
        steps = [s for s in steps if s not in args.skip]

    if "leiden" in steps:
        step1_leiden(layer3, layer4,
                      max_cluster_size=args.leiden_max_cluster,
                      resolution=args.leiden_resolution,
                      random_seed=args.leiden_seed)
    if "summaries" in steps:
        step2_summaries(layer3, layer4, model=args.model,
                         max_communities=args.summaries_max,
                         token_budget=args.summaries_token_budget,
                         min_community_size=args.summaries_min_size)
    if "validate" in steps:
        step3_validate(layer3, layer4)

    print(f"\nLayer 4 build complete: {layer4}")


if __name__ == "__main__":
    main()
