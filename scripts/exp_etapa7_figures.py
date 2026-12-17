"""
Etapa 7: gerar figures de tese.

Figura 3: Local results A1 vs B vs C — AR/CR/G barplot
Figura 4: Groundedness v0 vs v1 — virada de chave (C ΔG)
Figura 5: Global pairwise win-rate (D vs A1) por critério
Figura 6: Cost-quality tradeoff (AR vs cost/query)
Figura 7: Performance por seed_coverage_status (decomposição local)

Saídas:
    results/graphrag_comparison/figures/
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np

import config

RESULTS_DIR = config.PROJECT_ROOT / "results" / "graphrag_comparison" / "v3_final"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.style.use("default")
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ─── Figure 3: Local results A1 vs B vs C ────────────────────────────

def fig3_local_results(split: str = "test"):
    data = json.loads((RESULTS_DIR / f"local_{split}_v1.json").read_text())
    configs = ["A1_bm25_vector", "B_plus_kg_v1", "C_plus_kg_prose_facts_v1"]
    labels = ["A1\n(BM25+Vector)", "B\n(+ KG channel)", "C\n(+ KG prose facts)"]
    n = data[configs[0]]["n"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(configs))
    width = 0.25
    metrics = ["AR", "CR", "G"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for i, m in enumerate(metrics):
        vals = [data[c]["avg"][m] for c in configs]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=m, color=colors[i])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Score [0,1]")
    ax.set_title(f"Figure 3 — Local benchmark {split} (n={n}): AR / CR / G")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.set_ylim(0, 0.85)
    ax.axhline(y=data["A1_bm25_vector"]["avg"]["G"], color="gray",
               linestyle=":", alpha=0.5, linewidth=0.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"fig3_local_results_{split}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  fig3_local_results_{split}.png")


# ─── Figure 4: Groundedness v0 vs v1 ─────────────────────────────────

def fig4_groundedness_swing():
    """ΔG (C - A) em v0 vs v1 — a virada de chave."""
    # v0 numbers (from docs/05_trulens_evaluation_v0.md, eval_50)
    v0 = {
        "A": 0.751, "B": 0.737, "C": 0.688,
    }
    # v1 from local_test (n=170) — usar test pra n grande
    v1_data = json.loads((RESULTS_DIR / "local_test_v1.json").read_text())
    v1 = {
        "A": v1_data["A1_bm25_vector"]["avg"]["G"],
        "B": v1_data["B_plus_kg_v1"]["avg"]["G"],
        "C": v1_data["C_plus_kg_prose_facts_v1"]["avg"]["G"],
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, (label, vals) in zip(axes, [("v0 (synthetic facts, n=50)", v0), ("v1 (prose facts, n=170)", v1)]):
        cfgs = ["A", "B", "C"]
        ys = [vals[c] for c in cfgs]
        bars = ax.bar(cfgs, ys, color=["#888888", "#1f77b4", "#2ca02c"])
        for bar, v in zip(bars, ys):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9)

        # ΔG vs A as text annotation
        delta_b = vals["B"] - vals["A"]
        delta_c = vals["C"] - vals["A"]
        ax.text(0.5, 0.95,
                f"Δ(B−A)={delta_b:+.3f}\nΔ(C−A)={delta_c:+.3f}",
                transform=ax.transAxes, fontsize=10, va="top", ha="center",
                bbox=dict(facecolor="white", edgecolor="lightgray", boxstyle="round"))

        ax.set_ylabel("Groundedness")
        ax.set_ylim(0.6, 0.78)
        ax.set_title(label)
        ax.axhline(y=vals["A"], color="gray", linestyle=":", alpha=0.5, linewidth=0.5)

    delta_v0 = v0["C"] - v0["A"]
    delta_v1 = v1["C"] - v1["A"]
    fig.suptitle(f"Figure 4 — Groundedness swing: v0 → v1 "
                 f"(C ΔG: {delta_v0:+.3f} → {delta_v1:+.3f})", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_groundedness_swing.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  fig4_groundedness_swing.png")


# ─── Figure 5: Global pairwise win-rate ──────────────────────────────

def fig5_pairwise_global(split: str = "test"):
    """3-panel figure comparing fixed (v1), randomized (v2), and length-controlled (v2)."""
    crits = ["comprehensiveness", "diversity", "empowerment", "directness"]

    scenarios = [
        ("v1 fixed order", RESULTS_DIR.parent / "archive_v1_dirty" / f"pairwise_{split}_v1.json"),
        ("v2 randomized order", RESULTS_DIR / f"pairwise_{split}_v1_randomized.json"),
        ("v2 randomized + length-controlled (1500ch)",
         RESULTS_DIR / f"pairwise_{split}_v1_randomized_lc1500.json"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, (label, path) in zip(axes, scenarios):
        if not path.exists():
            ax.text(0.5, 0.5, f"(no data)\n{path.name}", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_title(label, fontsize=10)
            continue
        pw = json.loads(path.read_text())
        pair = pw["A1_global__vs__D_global"]
        s = pair["summary"]

        x = np.arange(len(crits))
        win_a = [s[c].get("win_rate_a", s[c].get("win_rate_1", 0)) * 100 for c in crits]
        win_d = [s[c].get("win_rate_b", s[c].get("win_rate_2", 0)) * 100 for c in crits]
        ties = [100 - a - b for a, b in zip(win_a, win_d)]

        ax.bar(x, win_a, 0.6, label="A1 wins", color="#888888")
        ax.bar(x, win_d, 0.6, bottom=win_a, label="D wins", color="#2ca02c")
        ax.bar(x, ties, 0.6, bottom=[a + b for a, b in zip(win_a, win_d)],
               label="Ties", color="#dddddd")
        for i, c in enumerate(crits):
            ax.text(i, win_a[i] + win_d[i] / 2, f"{win_d[i]:.0f}%",
                    ha="center", va="center", fontsize=10, color="white",
                    fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([c[:5] + "." for c in crits], rotation=0, fontsize=9)
        ax.set_ylim(0, 110)
        ax.set_title(label, fontsize=10)
        if ax is axes[0]:
            ax.set_ylabel("Win rate (%)")
            ax.legend(loc="upper left", framealpha=0.9, fontsize=8)

    fig.suptitle(f"Figure 5 — Pairwise A1 vs D ({split}, n=100, 5 reps): "
                 f"effect of order randomization + length control", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"fig5_pairwise_global_{split}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  fig5_pairwise_global_{split}.png (3-panel sensitivity)")


# ─── Figure 6: Cost-quality tradeoff ─────────────────────────────────

def fig6_cost_quality(split: str = "test"):
    local = json.loads((RESULTS_DIR / f"local_{split}_v1.json").read_text())
    glob = json.loads((RESULTS_DIR / f"global_{split}_v1.json").read_text())

    # Cost per query (USD)
    # Local A1/B/C: judge gpt-4o ~$0.005/q (3 judge calls × ~3 chunks × few tokens)
    # D global: $0.18 / 25 = $0.0072
    points = []
    for cfg, label, marker, color in [
        ("A1_bm25_vector", "A1", "o", "#888888"),
        ("B_plus_kg_v1", "B", "s", "#1f77b4"),
        ("C_plus_kg_prose_facts_v1", "C", "^", "#2ca02c"),
    ]:
        if cfg not in local:
            continue
        ar = local[cfg]["avg"]["AR"]
        # Approximate cost per query: 3 judge calls × ~$0.0015 each (gpt-4o-mini)
        # Add LLM gen cost: minimal for FT model (local), ~0
        cost = 0.0045  # rough estimate from logs
        points.append((label, ar, cost, marker, color))

    # D global: pairwise win rate (translate to "AR-equivalent" via avg comprehensiveness)
    if "D_global" in glob:
        pw = json.loads((RESULTS_DIR / f"pairwise_{split}_v1_randomized.json").read_text())
        # D's "quality" score: avg win-rate across 4 criteria
        s = pw["A1_global__vs__D_global"]["summary"]
        d_quality = sum(s[c]["win_rate_2"] for c in s) / len(s)  # avg
        d_n = len(glob["D_global"]["rows"])
        d_total_in = sum(r["tokens_input"] for r in glob["D_global"]["rows"])
        d_total_out = sum(r["tokens_output"] for r in glob["D_global"]["rows"])
        d_cost = (d_total_in * 0.15 + d_total_out * 0.60) / 1_000_000 / d_n
        points.append(("D (global)", d_quality, d_cost, "*", "#d62728"))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, q, c, marker, color in points:
        ax.scatter(c * 1000, q, s=200, marker=marker, color=color,
                   edgecolors="black", linewidth=1.2, label=label, zorder=3)
        ax.annotate(label, (c * 1000, q), xytext=(8, -2),
                    textcoords="offset points", fontsize=10)

    ax.set_xlabel("Cost per query (USD × 1000)")
    ax.set_ylabel("Quality score\n(local: AR; global: avg pairwise win-rate)")
    ax.set_title(f"Figure 6 — Cost vs Quality tradeoff (split={split})\n"
                 "A1/B/C: local AR; D: global avg pairwise win-rate vs A1")
    ax.set_xlim(0, max(c * 1000 for _, _, c, _, _ in points) * 1.4)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"fig6_cost_quality_{split}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  fig6_cost_quality_{split}.png")


# ─── Figure 7: Per-status breakdown ──────────────────────────────────

def fig7_status_breakdown(split: str = "test"):
    data = json.loads((RESULTS_DIR / f"local_{split}_v1.json").read_text())

    # Aggregate
    by_status: dict = defaultdict(lambda: {"A1": [], "B": [], "C": []})
    for cfg_key, cfg_label in [
        ("A1_bm25_vector", "A1"), ("B_plus_kg_v1", "B"),
        ("C_plus_kg_prose_facts_v1", "C"),
    ]:
        for r in data[cfg_key]["rows"]:
            by_status[r["seed_coverage_status"]][cfg_label].append(r["AR"])

    statuses = ["ok", "miss_form", "miss_paraphrase", "absent"]
    cfgs = ["A1", "B", "C"]
    colors = ["#888888", "#1f77b4", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(statuses))
    width = 0.27
    ns = [len(by_status[s]["A1"]) for s in statuses]

    for i, cfg in enumerate(cfgs):
        means = [
            sum(by_status[s][cfg]) / max(len(by_status[s][cfg]), 1)
            for s in statuses
        ]
        bars = ax.bar(x + (i - 1) * width, means, width, label=cfg, color=colors[i])
        for bar, v in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}\nn={n}" for s, n in zip(statuses, ns)])
    ax.set_ylabel("Answer Relevance (AR)")
    ax.set_ylim(0, 1.0)
    n_total = sum(ns)
    ax.set_title(f"Figure 7 — AR by seed_coverage_status (local {split}, n={n_total})")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"fig7_status_breakdown_{split}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  fig7_status_breakdown_{split}.png")


def main():
    global RESULTS_DIR, FIG_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=str(RESULTS_DIR))
    parser.add_argument("--output-dir", default=None,
                        help="Defaults to <input-dir>/figures.")
    args = parser.parse_args()

    RESULTS_DIR = Path(args.input_dir)
    FIG_DIR = Path(args.output_dir) if args.output_dir else RESULTS_DIR / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Generating figures from {RESULTS_DIR} → {FIG_DIR}")
    try:
        fig3_local_results(split="test")
    except FileNotFoundError as e:
        print(f"  [skip fig3 test] {e}")
    try:
        fig3_local_results(split="dev")
    except FileNotFoundError as e:
        print(f"  [skip fig3 dev] {e}")
    try:
        fig4_groundedness_swing()
    except FileNotFoundError as e:
        print(f"  [skip fig4] {e}")
    try:
        fig5_pairwise_global(split="test")
    except FileNotFoundError as e:
        print(f"  [skip fig5 test] {e}")
    try:
        fig5_pairwise_global(split="dev")
    except FileNotFoundError as e:
        print(f"  [skip fig5 dev] {e}")
    try:
        fig6_cost_quality(split="test")
    except (FileNotFoundError, KeyError) as e:
        print(f"  [skip fig6] {e}")
    try:
        fig7_status_breakdown(split="test")
    except FileNotFoundError as e:
        print(f"  [skip fig7 test] {e}")
    try:
        fig7_status_breakdown(split="dev")
    except FileNotFoundError as e:
        print(f"  [skip fig7 dev] {e}")
    print(f"All figures: {FIG_DIR}")


if __name__ == "__main__":
    main()
