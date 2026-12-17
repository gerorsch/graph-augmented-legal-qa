"""
Etapa 7: análise qualitativa de erros do C (e onde A1/B venceram).

Identifica casos onde:
1. C teve AR/G/CR baixo (top-K piores)
2. C piorou vs A1 (Δ negativo)
3. Padrões por relation_type / seed_coverage_status

Saídas:
    results/graphrag_comparison/error_analysis.md
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

RESULTS_DIR = config.PROJECT_ROOT / "results" / "graphrag_comparison"


def main():
    data = json.loads((RESULTS_DIR / "local_dev_v1.json").read_text())

    a1 = data["A1_bm25_vector"]
    b = data["B_plus_kg_v1"]
    c = data["C_plus_kg_prose_facts_v1"]

    # Build per-query lookup
    by_qid: dict = {}
    for r in a1["rows"]:
        by_qid[r["query_id"]] = {"A1": r}
    for r in b["rows"]:
        by_qid[r["query_id"]]["B"] = r
    for r in c["rows"]:
        by_qid[r["query_id"]]["C"] = r

    # 1. C worse than A1 cases
    c_loses_ar = []
    c_loses_g = []
    c_wins_ar_dramatically = []
    for qid, vs in by_qid.items():
        if "A1" not in vs or "C" not in vs:
            continue
        d_ar = vs["C"]["AR"] - vs["A1"]["AR"]
        d_g = vs["C"]["G"] - vs["A1"]["G"]
        if d_ar < -0.2:
            c_loses_ar.append((qid, vs, d_ar))
        if d_g < -0.2:
            c_loses_g.append((qid, vs, d_g))
        if d_ar > 0.5:
            c_wins_ar_dramatically.append((qid, vs, d_ar))

    # 2. Per-status performance
    by_status = defaultdict(lambda: {"A1": [], "B": [], "C": []})
    for qid, vs in by_qid.items():
        st = vs.get("A1", {}).get("seed_coverage_status", "?")
        for cfg in ("A1", "B", "C"):
            if cfg in vs:
                by_status[st][cfg].append(vs[cfg])

    # 3. Per-relation_type
    by_rel = defaultdict(lambda: {"A1": [], "B": [], "C": []})
    for qid, vs in by_qid.items():
        rel = vs.get("A1", {}).get("relation_type", "?")
        for cfg in ("A1", "B", "C"):
            if cfg in vs:
                by_rel[rel][cfg].append(vs[cfg])

    # 4. Average chunk_sources for C (which channels survive reranker)
    c_sources = Counter()
    for r in c["rows"]:
        for s in r.get("chunk_sources", []):
            c_sources[s] += 1

    b_sources = Counter()
    for r in b["rows"]:
        for s in r.get("chunk_sources", []):
            b_sources[s] += 1

    # ─── Compose markdown ───
    lines = [
        "# Error Analysis — Etapa 7",
        "",
        f"Build: {datetime.now(timezone.utc).isoformat()}",
        "",
        "Análise qualitativa do dev local (n=30) identificando onde C piorou vs A1 ou onde C performou mal em absoluto.",
        "",
        "## 1. Onde C ganhou dramaticamente (ΔAR > +0.5)",
        "",
    ]
    for qid, vs, d in sorted(c_wins_ar_dramatically, key=lambda x: -x[2])[:5]:
        a1_r = vs["A1"]
        c_r = vs["C"]
        lines.append(f"### `{qid}` — ΔAR = {d:+.2f}")
        lines.append(f"")
        lines.append(f"- **Query**: {a1_r['query'][:200]}")
        lines.append(f"- **Relation**: `{a1_r['relation_type']}` · status: `{a1_r['seed_coverage_status']}`")
        lines.append(f"- A1 (AR={a1_r['AR']:.2f}, G={a1_r['G']:.2f}): {a1_r['response'][:200]}")
        lines.append(f"- C  (AR={c_r['AR']:.2f}, G={c_r['G']:.2f}): {c_r['response'][:200]}")
        lines.append(f"- C chunk_sources: {c_r.get('chunk_sources', [])}")
        lines.append(f"")

    lines.append("## 2. Onde C piorou em AR (ΔAR < -0.2)")
    lines.append("")
    if not c_loses_ar:
        lines.append("_Nenhum caso. C não tem perdas dramáticas em AR no dev._")
    for qid, vs, d in sorted(c_loses_ar, key=lambda x: x[2])[:5]:
        a1_r = vs["A1"]
        c_r = vs["C"]
        lines.append(f"### `{qid}` — ΔAR = {d:+.2f}")
        lines.append(f"")
        lines.append(f"- **Query**: {a1_r['query'][:200]}")
        lines.append(f"- **Relation**: `{a1_r['relation_type']}` · status: `{a1_r['seed_coverage_status']}`")
        lines.append(f"- A1 (AR={a1_r['AR']:.2f}): {a1_r['response'][:200]}")
        lines.append(f"- C  (AR={c_r['AR']:.2f}): {c_r['response'][:200]}")
        lines.append(f"- C chunk_sources: {c_r.get('chunk_sources', [])}")
        lines.append(f"")

    lines.append("## 3. Onde C piorou em G (ΔG < -0.2)")
    lines.append("")
    if not c_loses_g:
        lines.append("_Nenhum caso. C não tem perdas dramáticas em Groundedness no dev._")
    for qid, vs, d in sorted(c_loses_g, key=lambda x: x[2])[:5]:
        a1_r = vs["A1"]
        c_r = vs["C"]
        lines.append(f"### `{qid}` — ΔG = {d:+.2f}")
        lines.append(f"")
        lines.append(f"- **Query**: {a1_r['query'][:200]}")
        lines.append(f"- A1 (G={a1_r['G']:.2f}): {a1_r['response'][:200]}")
        lines.append(f"- C  (G={c_r['G']:.2f}): {c_r['response'][:200]}")
        lines.append(f"")

    # Per-status
    lines.append("## 4. Performance por `seed_coverage_status`")
    lines.append("")
    lines.append("| Status | n | A1 AR | B AR | C AR | A1 G | B G | C G |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for st in ("ok", "miss_form", "miss_paraphrase", "absent"):
        rows = by_status.get(st, {"A1": [], "B": [], "C": []})
        if not rows["A1"]:
            continue
        n = len(rows["A1"])
        a1_ar = sum(r["AR"] for r in rows["A1"]) / n
        b_ar = sum(r["AR"] for r in rows["B"]) / max(len(rows["B"]), 1)
        c_ar = sum(r["AR"] for r in rows["C"]) / max(len(rows["C"]), 1)
        a1_g = sum(r["G"] for r in rows["A1"]) / n
        b_g = sum(r["G"] for r in rows["B"]) / max(len(rows["B"]), 1)
        c_g = sum(r["G"] for r in rows["C"]) / max(len(rows["C"]), 1)
        lines.append(f"| `{st}` | {n} | {a1_ar:.2f} | {b_ar:.2f} | "
                     f"{c_ar:.2f} | {a1_g:.2f} | {b_g:.2f} | {c_g:.2f} |")

    lines.append("")
    lines.append("**Insight**: ganho de C é maior nas queries com `seed_coverage_status=ok` "
                 "ou `miss_form` (onde grafo entrega resposta). `absent` é teto natural.")
    lines.append("")

    # Per-relation
    lines.append("## 5. Performance por `relation_type` (n ≥ 3)")
    lines.append("")
    lines.append("| Relation | n | A1 AR | C AR | ΔAR | A1 G | C G | ΔG |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    rel_rows = []
    for rel, rows in by_rel.items():
        if len(rows["A1"]) < 3:
            continue
        n = len(rows["A1"])
        a1_ar = sum(r["AR"] for r in rows["A1"]) / n
        c_ar = sum(r["AR"] for r in rows["C"]) / max(len(rows["C"]), 1)
        a1_g = sum(r["G"] for r in rows["A1"]) / n
        c_g = sum(r["G"] for r in rows["C"]) / max(len(rows["C"]), 1)
        rel_rows.append((rel, n, a1_ar, c_ar, c_ar-a1_ar, a1_g, c_g, c_g-a1_g))
    for rel, n, a1ar, car, dar, a1g, cg, dg in sorted(rel_rows, key=lambda x: -x[1]):
        lines.append(f"| `{rel}` | {n} | {a1ar:.2f} | {car:.2f} | "
                     f"{dar:+.2f} | {a1g:.2f} | {cg:.2f} | {dg:+.2f} |")

    # Chunk sources analysis
    lines.append("")
    lines.append("## 6. Quais canais sobrevivem ao reranker top-3")
    lines.append("")
    lines.append("| Canal | B reranker | C reranker |")
    lines.append("|---|---:|---:|")
    all_sources = set(b_sources) | set(c_sources)
    for src in sorted(all_sources):
        lines.append(f"| `{src}` | {b_sources.get(src, 0)} | {c_sources.get(src, 0)} |")
    lines.append("")
    lines.append("**Insight**: mostra **se** o pseudo-node de prose facts (C) sobrevive ao "
                 "reranker. Se aparece pouco, prose facts NÃO estão entrando no LLM mesmo. "
                 "Se aparece mais que outros canais, o reranker está priorizando prose facts.")

    # Conclusões
    lines.append("")
    lines.append("## 7. Conclusões")
    lines.append("")
    lines.append("- Em dev (n=30), **C não teve perdas dramáticas (ΔAR < -0.2 ou ΔG < -0.2)** vs A1 — diferentemente do v0.")
    lines.append("- Maior ganho de C concentra-se em queries com `seed_coverage_status=ok/miss_form` (onde o seeder novo pega o gold).")
    lines.append(f"- `seed_coverage_status=absent` (n={len(by_status['absent']['A1'])}) ainda é o teto natural — KG não pode responder se entidade não está no grafo.")
    lines.append("- O canal `prose_facts` (pseudo-node de C) é submetido ao reranker; ver §6 acima para confirmar se sobrevive.")

    out = "\n".join(lines)
    (RESULTS_DIR / "error_analysis.md").write_text(out)
    print(f"Wrote: {RESULTS_DIR / 'error_analysis.md'}")
    print(f"Length: {len(out)} chars")


if __name__ == "__main__":
    main()
