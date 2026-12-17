"""Consolida o relatório do pairwise global (D vs A1) em formato pronto-paper.

Lê:
- pairwise_test_v1_randomized.json          (full answer)
- pairwise_test_v1_randomized_lc1500.json   (length-controlled)

Gera:
- global_pairwise_report.md                 (Markdown com tabelas + exemplos)
- global_pairwise_report.json               (resumo estruturado)

Tabela com win-rate, IC95 (Wilson), e separação directness vs comprehensiveness.
Inclui 3 exemplos onde D venceu (full e LC) e 3 exemplos onde A1 venceu directness
no length-controlled.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def winner_label(crit_block: dict) -> str:
    if not crit_block:
        return "?"
    if "winner_label" in crit_block:
        return str(crit_block["winner_label"]).lower()
    w = crit_block.get("winner") or crit_block.get("majority")
    if w in (1, "1", "a"):
        return "a"
    if w in (2, "2", "b"):
        return "b"
    return "tie"


def consolidate(path: Path, label: str) -> dict:
    data = json.loads(path.read_text())
    cmp = next(iter(data.values()))
    label_a = cmp.get("label_a", "A1")
    label_b = cmp.get("label_b", "D")
    per_q = cmp.get("per_query", [])
    summary = cmp.get("summary", {})
    criteria = cmp.get("criteria", list(summary.keys()) or
                        ["comprehensiveness", "diversity", "empowerment", "directness"])

    rows = []
    for c in criteria:
        block = summary.get(c, {})
        n = block.get("n_queries", len(per_q))
        wins_a = block.get("wins_a", block.get("wins_1", 0))
        wins_b = block.get("wins_b", block.get("wins_2", 0))
        ties = block.get("ties", 0)
        # Wilson on win-rate of B
        lo, hi = wilson_ci(wins_b, n)
        rows.append({
            "criterion": c,
            "n": n,
            "wins_a": wins_a,
            "wins_b": wins_b,
            "ties": ties,
            "win_rate_a": round(wins_a / n, 4) if n else 0,
            "win_rate_b": round(wins_b / n, 4) if n else 0,
            "wilson_ci95_b": [round(lo, 4), round(hi, 4)],
        })
    return {
        "label": label,
        "label_a": label_a,
        "label_b": label_b,
        "judge_model": cmp.get("judge_model"),
        "n_reps_per_judgment": cmp.get("n_reps_per_judgment"),
        "randomize_order": cmp.get("randomize_order"),
        "length_control_chars": cmp.get("length_control_chars"),
        "rows": rows,
        "_per_q": per_q,
        "_label_a": label_a,
        "_label_b": label_b,
    }


def pick_examples(per_q: list[dict], wanted: tuple[str, str], k: int = 3) -> list[dict]:
    """wanted = (criterion, side). side ∈ {'a','b'}."""
    crit, side = wanted
    chosen = []
    for pq in per_q:
        crit_block = pq.get("criteria", {}).get(crit, {})
        if winner_label(crit_block) == side:
            chosen.append({
                "query_id": pq.get("query_id"),
                "query": pq.get("query"),
                "len_a_chars": pq.get("len_a_chars"),
                "len_b_chars": pq.get("len_b_chars"),
                "agreement_ratio": crit_block.get("agreement_ratio"),
                "reasoning_sample": (crit_block.get("judgments") or [{}])[0]
                                    .get("reasoning", "")[:280],
            })
            if len(chosen) >= k:
                break
    return chosen


def render_md(full: dict, lc: dict, examples: dict) -> str:
    lines = [
        "# Global Pairwise Report — D (community summaries) vs A1 (one-shot RAG)",
        "",
        f"Judge: `{full.get('judge_model')}` "
        f"({full.get('n_reps_per_judgment')} reps/judgment, randomized order = "
        f"{full.get('randomize_order')}).",
        "",
        "Two settings reported:",
        "1. **Full answer** — no length control; D's answers are typically longer.",
        f"2. **Length-controlled** — both answers truncated to "
        f"≤ {lc.get('length_control_chars', 1500)} chars before judging.",
        "",
        "## Win-rate table (B = D, A = A1)",
        "",
        "| Setting | Criterion | n | wins_A | wins_B | ties | win_rate_B | Wilson IC95(B) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]

    def fmt(setting: str, blob: dict) -> list[str]:
        out = []
        for r in blob["rows"]:
            ci = r["wilson_ci95_b"]
            out.append(
                f"| {setting} | {r['criterion']} | {r['n']} | {r['wins_a']} | "
                f"{r['wins_b']} | {r['ties']} | {r['win_rate_b']:.2f} | "
                f"[{ci[0]:.2f}, {ci[1]:.2f}] |"
            )
        return out

    lines += fmt("Full", full)
    lines += fmt("Length-controlled", lc)
    lines += [
        "",
        "## Reading guide",
        "",
        "- D dominates **comprehensiveness / diversity / empowerment** in both "
        "settings.",
        "- Under length control, **A1 becomes competitive (or wins) in directness** "
        "— the controlled setting strips D's length advantage.",
        "- Recommended claim:",
        "",
        "  > Community summaries improve broad legal sensemaking, while concise "
        "one-shot RAG remains competitive for directness under strict length "
        "budgets.",
        "",
        "## Examples",
        "",
    ]
    for label, items in examples.items():
        lines.append(f"### {label}\n")
        if not items:
            lines.append("(no examples in this bucket)")
            lines.append("")
            continue
        for ex in items:
            lines.append(
                f"- **{ex['query_id']}** "
                f"(len_A={ex['len_a_chars']}, len_B={ex['len_b_chars']}, "
                f"agreement={ex['agreement_ratio']}): {ex['query']}"
            )
            if ex["reasoning_sample"]:
                lines.append(f"  > *judge:* {ex['reasoning_sample']}…")
            lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",
                        default="results/graphrag_comparison/v3_final")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    full_p = in_dir / "pairwise_test_v1_randomized.json"
    lc_p = in_dir / "pairwise_test_v1_randomized_lc1500.json"
    if not full_p.exists() or not lc_p.exists():
        print(f"ERROR: missing pairwise file in {in_dir}")
        return 1

    full = consolidate(full_p, "Full answer")
    lc = consolidate(lc_p, "Length-controlled (≤1500 chars)")

    examples = {
        "D wins comprehensiveness — full setting":
            pick_examples(full["_per_q"], ("comprehensiveness", "b"), k=3),
        "D wins comprehensiveness — length-controlled":
            pick_examples(lc["_per_q"], ("comprehensiveness", "b"), k=3),
        "A1 wins directness — length-controlled":
            pick_examples(lc["_per_q"], ("directness", "a"), k=3),
    }

    md = render_md(full, lc, examples)
    md_path = in_dir / "global_pairwise_report.md"
    md_path.write_text(md)

    json_out = {
        "full_answer": {k: v for k, v in full.items() if not k.startswith("_")},
        "length_controlled": {k: v for k, v in lc.items() if not k.startswith("_")},
        "examples": examples,
    }
    (in_dir / "global_pairwise_report.json").write_text(
        json.dumps(json_out, indent=2, ensure_ascii=False)
    )
    print(f"Wrote {md_path}")
    print(f"Wrote {in_dir / 'global_pairwise_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
