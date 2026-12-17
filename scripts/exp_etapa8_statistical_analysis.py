"""
Etapa 8 — Análise estatística formal das comparações A1/B/C em local + multi-hop.

Para cada métrica (AR, CR, G), calcula:
  - média + desvio padrão
  - IC95% (bootstrap percentile)
  - diferença pareada B-A1, C-A1, C-B
  - Wilcoxon signed-rank test (não-paramétrico, pareado)
  - paired bootstrap mean diff
  - sign test
  - effect size (Cliff's delta para não-paramétrico)
  - correção Holm-Bonferroni para múltiplas comparações por benchmark

Decomposições obrigatórias:
  - todas as queries
  - status != absent
  - por seed_coverage_status
  - por relation_type (n ≥ 10)

Saídas:
  results/graphrag_comparison/v2_clean/statistical_analysis_{benchmark}_{split}.{json,md}

Uso:
  python scripts/exp_etapa8_statistical_analysis.py \\
      --input-dir results/graphrag_comparison/v2_clean \\
      --benchmark local --split test
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config


# ─── Statistical helpers (no scipy dependency) ────────────────────────

def bootstrap_ci(values: List[float], n_resamples: int = 5000,
                  alpha: float = 0.05, seed: int = 42) -> Tuple[float, float]:
    """Bootstrap percentile CI for mean."""
    if len(values) < 2:
        return float("nan"), float("nan")
    import random
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(n_resamples * alpha / 2)]
    hi = means[int(n_resamples * (1 - alpha / 2))]
    return lo, hi


def paired_bootstrap_diff(a: List[float], b: List[float],
                           n_resamples: int = 5000, alpha: float = 0.05,
                           seed: int = 42) -> Tuple[float, float, float]:
    """Bootstrap CI for paired mean(b) - mean(a)."""
    assert len(a) == len(b)
    import random
    rng = random.Random(seed)
    n = len(a)
    diffs_orig = [b[i] - a[i] for i in range(n)]
    mean_diff = sum(diffs_orig) / n
    boot_diffs = []
    for _ in range(n_resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        diff = sum(diffs_orig[i] for i in idxs) / n
        boot_diffs.append(diff)
    boot_diffs.sort()
    lo = boot_diffs[int(n_resamples * alpha / 2)]
    hi = boot_diffs[int(n_resamples * (1 - alpha / 2))]
    return mean_diff, lo, hi


def wilcoxon_signed_rank(a: List[float], b: List[float]) -> Tuple[float, float]:
    """Wilcoxon signed-rank test, pareado.

    Returns (statistic W, p-value approximation via normal approx).
    """
    assert len(a) == len(b)
    diffs = [b[i] - a[i] for i in range(len(a)) if b[i] != a[i]]
    n = len(diffs)
    if n < 6:
        return float("nan"), float("nan")
    abs_diffs = sorted([(abs(d), d) for d in diffs])
    # average ranks for ties
    ranks: List[Tuple[float, float]] = []  # (rank, signed_diff)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs_diffs[j + 1][0] == abs_diffs[i][0]:
            j += 1
        avg_rank = (i + j) / 2 + 1  # 1-indexed
        for k in range(i, j + 1):
            ranks.append((avg_rank, abs_diffs[k][1]))
        i = j + 1
    W_plus = sum(r for r, d in ranks if d > 0)
    W_minus = sum(r for r, d in ranks if d < 0)
    W = min(W_plus, W_minus)
    # Normal approx: μ = n(n+1)/4, σ² = n(n+1)(2n+1)/24
    mu = n * (n + 1) / 4
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24)
    if sigma == 0:
        return float(W), float("nan")
    z = (W - mu) / sigma
    # Two-tailed p-value via standard normal
    from math import erf
    p = 2 * (1 - 0.5 * (1 + erf(abs(z) / math.sqrt(2))))
    return float(W), float(p)


def sign_test(a: List[float], b: List[float]) -> Tuple[int, int, float]:
    """Sign test (paired). Two-tailed p-value under H0: P(b > a) = 0.5.

    Ties (b == a) are excluded from the test by convention.

    Returns:
        (n_pos, n_neg, p) where:
            n_pos = number of pairs with b > a
            n_neg = number of pairs with b < a
            p     = two-tailed p-value (binomial, n_pos+n_neg trials, p=0.5)
    """
    n_pos = sum(1 for ai, bi in zip(a, b) if bi > ai)
    n_neg = sum(1 for ai, bi in zip(a, b) if bi < ai)
    n = n_pos + n_neg
    if n == 0:
        return 0, 0, float("nan")
    # Binomial test: H0 p=0.5, two-tailed
    from math import comb
    k = max(n_pos, n_neg)
    p_one_sided = sum(comb(n, x) for x in range(k, n + 1)) / (2 ** n)
    p = min(1.0, 2 * p_one_sided)
    return n_pos, n_neg, p


def cliffs_delta(a: List[float], b: List[float]) -> float:
    """Cliff's delta — non-parametric effect size."""
    n = len(a)
    n_gt = sum(1 for ai in a for bi in b if bi > ai)
    n_lt = sum(1 for ai in a for bi in b if bi < ai)
    return (n_gt - n_lt) / (n * len(b))


def holm_bonferroni(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """Returns list of `is_significant` for Holm-Bonferroni at alpha."""
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    m = len(p_values)
    is_sig = [False] * m
    for rank, (idx, p) in enumerate(indexed):
        threshold = alpha / (m - rank)
        if p <= threshold:
            is_sig[idx] = True
        else:
            break
    return is_sig


def annotate_holm(results_dict: dict, key_subset: List[str], flag_name: str,
                   alpha: float = 0.05) -> None:
    """Apply Holm-Bonferroni to a NAMED subset of comparisons.

    B4 fix: the original code applied Holm to ALL (config × metric) overall
    comparisons (e.g. 12 tests for 4 configs × 3 metrics), which over-
    corrects relative to a small pre-registered hypothesis family. This
    helper lets us report Holm twice — once over a pre-registered subset
    and once over the broader exploratory family — with explicit flag
    names so reviewers can see both views.
    """
    p_values = []
    sig_keys = []
    for k in key_subset:
        v = results_dict.get(k)
        if (isinstance(v, dict)
                and "wilcoxon_p" in v
                and not math.isnan(v["wilcoxon_p"])):
            p_values.append(v["wilcoxon_p"])
            sig_keys.append(k)
    if not p_values:
        return
    flags = holm_bonferroni(p_values, alpha=alpha)
    for k, flag in zip(sig_keys, flags):
        results_dict[k][flag_name] = flag


# ─── Main analysis ────────────────────────────────────────────────────

def analyze_subset(rows_a: List[dict], rows_b: List[dict],
                    label_a: str, label_b: str,
                    metric: str = "AR") -> dict:
    """Analyze paired comparison A vs B on a metric."""
    # Match by query_id
    a_by_id = {r["query_id"]: r for r in rows_a}
    b_by_id = {r["query_id"]: r for r in rows_b}
    common_ids = sorted(set(a_by_id) & set(b_by_id))
    if len(common_ids) < 6:
        return {"error": f"insufficient pairs (n={len(common_ids)})"}

    a_vals = [a_by_id[qid][metric] for qid in common_ids]
    b_vals = [b_by_id[qid][metric] for qid in common_ids]
    n = len(common_ids)

    mean_a = sum(a_vals) / n
    mean_b = sum(b_vals) / n
    std_a = statistics.stdev(a_vals) if n > 1 else 0
    std_b = statistics.stdev(b_vals) if n > 1 else 0

    a_lo, a_hi = bootstrap_ci(a_vals)
    b_lo, b_hi = bootstrap_ci(b_vals)
    diff_mean, diff_lo, diff_hi = paired_bootstrap_diff(a_vals, b_vals)

    W, p_wilcoxon = wilcoxon_signed_rank(a_vals, b_vals)
    n_pos, n_neg, p_sign = sign_test(a_vals, b_vals)
    delta = cliffs_delta(a_vals, b_vals)

    return {
        "n": n,
        "label_a": label_a, "label_b": label_b,
        "mean_a": mean_a, "mean_b": mean_b,
        "stdev_a": std_a, "stdev_b": std_b,
        "ci95_a": [a_lo, a_hi],
        "ci95_b": [b_lo, b_hi],
        "paired_diff_mean": diff_mean,
        "paired_diff_ci95": [diff_lo, diff_hi],
        "wilcoxon_W": W, "wilcoxon_p": p_wilcoxon,
        "sign_test_n_pos": n_pos, "sign_test_n_neg": n_neg, "sign_test_p": p_sign,
        "cliffs_delta": delta,
    }


def run_full_analysis(input_path: Path, benchmark: str, split: str, out_dir: Path):
    print(f"Loading {input_path}…")
    data = json.loads(input_path.read_text())
    cfg_keys = [k for k, v in data.items()
                if isinstance(v, dict) and "rows" in v]
    if "A1_bm25_vector" not in cfg_keys:
        print(f"  No A1 baseline in {input_path}, skipping.")
        return

    a1_rows = data["A1_bm25_vector"]["rows"]

    # Multi-hop benchmark also has chunk-id-based recall metrics, which
    # are judge-independent and (unlike AR/CR/G) reflect the gold-path
    # ground truth. We aggregate them alongside the judge metrics so the
    # stats output is complete.
    if benchmark == "multihop" and a1_rows and "path_recall" in a1_rows[0]:
        metrics = ["AR", "CR", "G", "path_recall", "entity_recall", "relation_recall"]
    else:
        metrics = ["AR", "CR", "G"]
    pairs = [(c, "A1_bm25_vector") for c in cfg_keys if c != "A1_bm25_vector"]

    # ─── 1. Análise overall (all queries) ────────────────────────────
    overall = {}
    for cfg_b in [c for c in cfg_keys if c != "A1_bm25_vector"]:
        b_rows = data[cfg_b]["rows"]
        for metric in metrics:
            key = f"{cfg_b}__vs__A1__{metric}"
            overall[key] = analyze_subset(a1_rows, b_rows,
                                          "A1_bm25_vector", cfg_b, metric)

    # B4 fix: Apply Holm-Bonferroni TWICE so that reviewers see both views:
    #   (a) `holm_bonferroni_sig_005`           — exploratory all-pairs Holm
    #         (over every (config × metric) pair in this benchmark — over-
    #         corrects vs a small pre-registered hypothesis family).
    #   (b) `holm_pre_registered_sig_005`        — Holm restricted to the
    #         pre-registered hypotheses listed in v5_design.md (3 metrics
    #         per config of interest, run once per benchmark). Defaults to
    #         the v5 hypothesis set: V5_chunk_enriched_prose_facts and
    #         V5_lite_chunk_enriched vs A1, each on AR/CR/G.
    annotate_holm(
        overall, list(overall.keys()),
        "holm_bonferroni_sig_005", alpha=0.05,
    )

    pre_registered_configs = [
        "V5_chunk_enriched_prose_facts",
        "V5_lite_chunk_enriched",
        "C_plus_kg_prose_facts_v1",
    ]
    pre_reg_keys = [
        f"{cfg_b}__vs__A1__{metric}"
        for cfg_b in pre_registered_configs
        for metric in metrics
        if f"{cfg_b}__vs__A1__{metric}" in overall
    ]
    annotate_holm(
        overall, pre_reg_keys,
        "holm_pre_registered_sig_005", alpha=0.05,
    )

    # ─── 2. Decomposição por seed_coverage_status ────────────────────
    by_status: dict = defaultdict(dict)
    statuses = ["ok", "miss_form", "miss_paraphrase", "absent"]
    for status in statuses:
        a1_subset = [r for r in a1_rows if r.get("seed_coverage_status") == status]
        if len(a1_subset) < 6:
            continue
        for cfg_b in [c for c in cfg_keys if c != "A1_bm25_vector"]:
            b_subset = [r for r in data[cfg_b]["rows"]
                        if r.get("seed_coverage_status") == status]
            for metric in metrics:
                key = f"{cfg_b}__vs__A1__{metric}"
                by_status[status][key] = analyze_subset(
                    a1_subset, b_subset, "A1_bm25_vector", cfg_b, metric)

    # ─── 3. Decomposição por relation_type (n ≥ 10) ──────────────────
    by_rel: dict = defaultdict(dict)
    rel_counts = defaultdict(int)
    for r in a1_rows:
        rel_counts[r.get("relation_type", "?")] += 1
    eligible_rels = [r for r, n in rel_counts.items() if n >= 10]
    for rel in eligible_rels:
        a1_subset = [r for r in a1_rows if r.get("relation_type") == rel]
        for cfg_b in [c for c in cfg_keys if c != "A1_bm25_vector"]:
            b_subset = [r for r in data[cfg_b]["rows"]
                        if r.get("relation_type") == rel]
            for metric in metrics:
                key = f"{cfg_b}__vs__A1__{metric}"
                by_rel[rel][key] = analyze_subset(
                    a1_subset, b_subset, "A1_bm25_vector", cfg_b, metric)

    # ─── 4. Subconjunto status != absent ─────────────────────────────
    a1_no_absent = [r for r in a1_rows if r.get("seed_coverage_status") != "absent"]
    no_absent: dict = {}
    for cfg_b in [c for c in cfg_keys if c != "A1_bm25_vector"]:
        b_no_absent = [r for r in data[cfg_b]["rows"]
                       if r.get("seed_coverage_status") != "absent"]
        for metric in metrics:
            key = f"{cfg_b}__vs__A1__{metric}"
            no_absent[key] = analyze_subset(
                a1_no_absent, b_no_absent, "A1_bm25_vector", cfg_b, metric)

    # ─── Save JSON ────────────────────────────────────────────────────
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"statistical_analysis_{benchmark}_{split}.json"
    out_json.write_text(json.dumps({
        "benchmark": benchmark, "split": split,
        "overall": overall,
        "no_absent": no_absent,
        "by_seed_coverage_status": dict(by_status),
        "by_relation_type": dict(by_rel),
    }, indent=2, ensure_ascii=False))
    print(f"  Saved: {out_json}")

    # ─── Save Markdown summary ────────────────────────────────────────
    md = _format_md(benchmark, split, overall, no_absent, by_status, by_rel)
    out_md = out_dir / f"statistical_analysis_{benchmark}_{split}.md"
    out_md.write_text(md)
    print(f"  Saved: {out_md}")


def _format_md(benchmark, split, overall, no_absent, by_status, by_rel) -> str:
    lines = [
        f"# Statistical Analysis — {benchmark} {split}",
        "",
        "Tests: Wilcoxon signed-rank (paired, two-tailed), paired bootstrap mean diff (95% CI, 5000 resamples), sign test, Cliff's delta.",
        "",
        "**Holm correction is reported in two columns** to distinguish the "
        "exploratory all-pairs family from the pre-registered hypothesis "
        "set (B4 fix):",
        "- `Holm (all)`: applied to every (config × metric) overall pair.",
        "- `Holm (pre-reg)`: applied to the pre-registered family only "
        "(C, V5_full, V5_lite vs A1 on AR/CR/G — see v5_design.md).",
        "",
        "## 1. Overall (all queries)",
        "",
        "| Comparison | Metric | n | mean_A | mean_B | Δ paired | CI95 Δ | Wilcoxon p | Sign p | Cliff's δ | Holm (all) | Holm (pre-reg) |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---:|:---:|:---:|",
    ]
    for k, v in sorted(overall.items()):
        if not isinstance(v, dict) or "error" in v:
            continue
        cmp_name = k.replace("__vs__A1__", " vs A1 — ").replace("_v1", "")
        sig_all = "✓" if v.get("holm_bonferroni_sig_005") else ""
        sig_pre = "✓" if v.get("holm_pre_registered_sig_005") else "—" \
            if "holm_pre_registered_sig_005" not in v else ""
        if "holm_pre_registered_sig_005" in v:
            sig_pre = "✓" if v["holm_pre_registered_sig_005"] else ""
        else:
            sig_pre = "—"  # not in the pre-registered family
        lines.append(
            f"| {cmp_name} | — | {v['n']} | {v['mean_a']:.3f} | {v['mean_b']:.3f} | "
            f"{v['paired_diff_mean']:+.3f} | "
            f"[{v['paired_diff_ci95'][0]:+.3f}, {v['paired_diff_ci95'][1]:+.3f}] | "
            f"{v['wilcoxon_p']:.4f} | {v['sign_test_p']:.4f} | "
            f"{v['cliffs_delta']:+.3f} | {sig_all} | {sig_pre} |"
        )
    lines.append("")

    lines.append("## 2. Subset: status != absent (where KG can theoretically help)")
    lines.append("")
    lines.append("| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |")
    lines.append("|---|---:|---:|---|---:|")
    for k, v in sorted(no_absent.items()):
        if not isinstance(v, dict) or "error" in v:
            continue
        cmp_name = k.replace("__vs__A1__", " vs A1 — ").replace("_v1", "")
        lines.append(
            f"| {cmp_name} | {v['n']} | {v['paired_diff_mean']:+.3f} | "
            f"[{v['paired_diff_ci95'][0]:+.3f}, {v['paired_diff_ci95'][1]:+.3f}] | "
            f"{v['wilcoxon_p']:.4f} |"
        )
    lines.append("")

    lines.append("## 3. By seed_coverage_status")
    lines.append("")
    for status in ["ok", "miss_form", "miss_paraphrase", "absent"]:
        if status not in by_status:
            continue
        lines.append(f"### `{status}`")
        lines.append("")
        lines.append("| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |")
        lines.append("|---|---:|---:|---|---:|")
        for k, v in sorted(by_status[status].items()):
            if not isinstance(v, dict) or "error" in v:
                continue
            cmp_name = k.replace("__vs__A1__", " vs A1 — ").replace("_v1", "")
            lines.append(
                f"| {cmp_name} | {v['n']} | {v['paired_diff_mean']:+.3f} | "
                f"[{v['paired_diff_ci95'][0]:+.3f}, {v['paired_diff_ci95'][1]:+.3f}] | "
                f"{v['wilcoxon_p']:.4f} |"
            )
        lines.append("")

    lines.append("## 4. By relation_type (n ≥ 10)")
    lines.append("")
    for rel in sorted(by_rel):
        lines.append(f"### `{rel}`")
        lines.append("")
        lines.append("| Comparison | n | Δ paired | CI95 Δ | Wilcoxon p |")
        lines.append("|---|---:|---:|---|---:|")
        for k, v in sorted(by_rel[rel].items()):
            if not isinstance(v, dict) or "error" in v:
                continue
            cmp_name = k.replace("__vs__A1__", " vs A1 — ").replace("_v1", "")
            lines.append(
                f"| {cmp_name} | {v['n']} | {v['paired_diff_mean']:+.3f} | "
                f"[{v['paired_diff_ci95'][0]:+.3f}, {v['paired_diff_ci95'][1]:+.3f}] | "
                f"{v['wilcoxon_p']:.4f} |"
            )
        lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append("- Cliff's δ interpretation: |δ| < 0.147 negligible, < 0.33 small, < 0.474 medium, ≥ 0.474 large.")
    lines.append("- Holm-Bonferroni applied across all (pair × metric) tests in section 1.")
    lines.append("- Bootstrap CIs use 5000 resamples, percentile method, seed=42.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir",
                        default=str(config.PROJECT_ROOT / "results" / "graphrag_comparison" / "v2_clean"))
    parser.add_argument("--benchmark", choices=["local", "multihop"], default="local")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if args.benchmark == "local":
        path = input_dir / f"local_{args.split}_v1.json"
    else:
        path = input_dir / f"multihop_{args.split}_v1.json"

    if not path.exists():
        print(f"ERROR: {path} not found.")
        return

    out_dir = input_dir
    run_full_analysis(path, args.benchmark, args.split, out_dir)


if __name__ == "__main__":
    main()
