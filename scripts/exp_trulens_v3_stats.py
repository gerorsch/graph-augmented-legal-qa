"""
Statistical analysis of the v3 A/B/C TruLens generation results.

Reads `data/processed/trulens_v3_full.json` (per-config rows with
query_id/AR/CR/G/relation_type) and computes, for each generation metric
(AR, CR, G):

  - per-config mean + bootstrap 95% CI (on the paired set)
  - paired comparisons B-A, C-A, C-B: mean diff + paired-bootstrap 95% CI,
    Wilcoxon signed-rank p, sign test, Cliff's delta
  - Holm-Bonferroni correction across all comparisons

Plus a per-relation generation breakdown (relations with n >= MIN_REL).

Reuses the validated stat helpers from `exp_etapa8_statistical_analysis`.

Usage:
    python scripts/exp_trulens_v3_stats.py
    python scripts/exp_trulens_v3_stats.py --input data/processed/trulens_v3_full.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from scripts.exp_etapa8_statistical_analysis import (
    bootstrap_ci,
    cliffs_delta,
    holm_bonferroni,
    paired_bootstrap_diff,
    sign_test,
    wilcoxon_signed_rank,
)

METRICS = ("AR", "CR", "G")
CONFIGS = ("A_bm25_vector", "B_plus_graph", "C_plus_graph_facts")
SHORT = {"A_bm25_vector": "A", "B_plus_graph": "B", "C_plus_graph_facts": "C"}
COMPARISONS = (  # (label, baseline_cfg, treatment_cfg)
    ("B-A", "A_bm25_vector", "B_plus_graph"),
    ("C-A", "A_bm25_vector", "C_plus_graph_facts"),
    ("C-B", "B_plus_graph", "C_plus_graph_facts"),
)
MIN_REL = 10


def _index(rows: list) -> dict:
    """query_id -> row (last wins)."""
    return {r["query_id"]: r for r in rows if "query_id" in r}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(config.PROCESSED_DIR / "trulens_v3_full.json"))
    ap.add_argument("--out-dir", default=str(config.PROJECT_ROOT / "results" /
                                            "graphrag_comparison" / "v3_trulens"))
    args = ap.parse_args()

    data = json.loads(Path(args.input).read_text())
    idx = {c: _index(data[c]["rows"]) for c in CONFIGS}

    # headline per-config averages on each config's own full set
    headline = {c: {m: statistics.fmean([r[m] for r in data[c]["rows"]]) for m in METRICS}
                for c in CONFIGS}
    full_n = {c: len(data[c]["rows"]) for c in CONFIGS}

    # paired set = query_ids judged in ALL three configs
    paired_ids = sorted(set(idx["A_bm25_vector"]) & set(idx["B_plus_graph"]) &
                        set(idx["C_plus_graph_facts"]))
    n_paired = len(paired_ids)

    # vectors aligned on paired_ids
    vec = {c: {m: [idx[c][q][m] for q in paired_ids] for m in METRICS} for c in CONFIGS}
    rel_of = {q: idx["C_plus_graph_facts"][q].get("relation_type", "") for q in paired_ids}

    report = {
        "input": args.input,
        "n_paired": n_paired,
        "full_n_per_config": full_n,
        "headline_means": headline,
        "paired_means": {}, "comparisons": {}, "per_relation": {},
    }

    # ---- per-config paired means + CI ----
    for c in CONFIGS:
        report["paired_means"][c] = {}
        for m in METRICS:
            lo, hi = bootstrap_ci(vec[c][m])
            report["paired_means"][c][m] = {
                "mean": statistics.fmean(vec[c][m]), "ci95": [lo, hi]}

    # ---- paired comparisons ----
    pvals, pmap = [], []
    for label, base, treat in COMPARISONS:
        report["comparisons"][label] = {}
        for m in METRICS:
            a, b = vec[base][m], vec[treat][m]
            md, lo, hi = paired_bootstrap_diff(a, b)
            _, p_w = wilcoxon_signed_rank(a, b)
            npos, nneg, p_s = sign_test(a, b)
            delta = cliffs_delta(a, b)
            report["comparisons"][label][m] = {
                "mean_diff": md, "ci95": [lo, hi], "wilcoxon_p": p_w,
                "sign_pos": npos, "sign_neg": nneg, "sign_p": p_s,
                "cliffs_delta": delta,
            }
            pvals.append(p_w if p_w == p_w else 1.0)  # NaN -> 1.0
            pmap.append((label, m))
    sig = holm_bonferroni(pvals)
    for (label, m), s in zip(pmap, sig):
        report["comparisons"][label][m]["holm_significant"] = bool(s)

    # ---- per-relation breakdown (paired set) ----
    by_rel = defaultdict(list)
    for q in paired_ids:
        by_rel[rel_of[q]].append(q)
    for rel, qs in sorted(by_rel.items()):
        if len(qs) < MIN_REL:
            continue
        entry = {"n": len(qs)}
        for c in CONFIGS:
            entry[SHORT[c]] = {m: statistics.fmean([idx[c][q][m] for q in qs]) for m in METRICS}
        entry["C_minus_B"] = {m: entry["C"][m] - entry["B"][m] for m in METRICS}
        report["per_relation"][rel] = entry

    # ---- write + print ----
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trulens_v3_stats.json").write_text(json.dumps(report, indent=2))

    def pm(c, m): return report["paired_means"][c][m]["mean"]
    lines = []
    lines.append(f"# v3 A/B/C TruLens statistical analysis\n")
    lines.append(f"Paired set: **{n_paired}** queries judged in all three configs "
                 f"(full n: A={full_n['A_bm25_vector']}, B={full_n['B_plus_graph']}, "
                 f"C={full_n['C_plus_graph_facts']}).\n")
    lines.append("## Headline means (each config's full set)\n")
    lines.append("| config | AR | CR | G |\n|---|--:|--:|--:|")
    for c in CONFIGS:
        h = headline[c]
        lines.append(f"| {SHORT[c]} | {h['AR']:.3f} | {h['CR']:.3f} | {h['G']:.3f} |")
    lines.append("\n## Paired comparisons (Holm-Bonferroni across 9 tests)\n")
    lines.append("| comparison | metric | Δ mean | 95% CI | Wilcoxon p | Cliff's δ | sig |\n"
                 "|---|---|--:|---|--:|--:|:--:|")
    for label, _, _ in COMPARISONS:
        for m in METRICS:
            cc = report["comparisons"][label][m]
            star = "**yes**" if cc["holm_significant"] else "no"
            lines.append(f"| {label} | {m} | {cc['mean_diff']:+.3f} | "
                         f"[{cc['ci95'][0]:+.3f}, {cc['ci95'][1]:+.3f}] | "
                         f"{cc['wilcoxon_p']:.4f} | {cc['cliffs_delta']:+.3f} | {star} |")
    md = "\n".join(lines) + "\n"
    (out_dir / "trulens_v3_stats.md").write_text(md)
    print(md)
    print(f"[written] {out_dir/'trulens_v3_stats.json'}")
    print(f"[written] {out_dir/'trulens_v3_stats.md'}")

    # paper §5 fill values
    print("\n=== docs/19 §5 fill values (config C, full set) ===")
    print(f"AR_C={headline['C_plus_graph_facts']['AR']:.3f}  "
          f"CR_C={headline['C_plus_graph_facts']['CR']:.3f}  "
          f"G_C={headline['C_plus_graph_facts']['G']:.3f}")


if __name__ == "__main__":
    main()
