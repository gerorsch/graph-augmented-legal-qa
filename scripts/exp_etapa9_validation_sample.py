"""Constrói uma amostra estratificada `validation_sample.jsonl` para revalidação
com judge forte (GPT-4 / Claude / humano).

Estratificação (mínimo, ajustável):
- 30 local queries
- 10 multi-hop queries
- 20 global queries

Estratos por:
- seed_coverage_status (miss_form, miss_paraphrase, absent, ok)
- ganho/perda de C vs A1 em (AR, CR, G)
- relation_type (top-N)
- vitória de D vs A1 no length-controlled e vitória de A1 em directness (global)

Saídas:
- validation_sample.jsonl   (uma linha por item)
- validation_sample.md      (relatório legível com a amostra explicada)

A amostra é determinística para uma seed; os campos `expected` ficam vazios
para serem preenchidos pelo avaliador (humano ou strong judge).

Uso:
    python scripts/exp_etapa9_validation_sample.py \\
        --input-dir results/graphrag_comparison/v3_final \\
        --output validation_sample.jsonl \\
        --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


def load_rows(path: Path, system_keys: Iterable[str]) -> dict[str, list[dict]]:
    data = json.loads(path.read_text())
    out = {}
    for k in system_keys:
        if k in data and isinstance(data[k], dict) and "rows" in data[k]:
            out[k] = data[k]["rows"]
    return out


def stratify_local(rows_by_sys: dict[str, list[dict]], n: int,
                    rng: random.Random) -> list[dict]:
    """Estratifica linhas locais entre A1 e C, balanceando por seed_coverage_status,
    ganhos/perdas de C-A1 nas três métricas, e relation_type."""
    a1_rows = rows_by_sys.get("A1_bm25_vector", [])
    c_rows = rows_by_sys.get("C_plus_kg_prose_facts_v1", [])
    if not a1_rows or not c_rows:
        return []

    by_qid_a1 = {r["query_id"]: r for r in a1_rows}
    by_qid_c = {r["query_id"]: r for r in c_rows}
    common = sorted(set(by_qid_a1) & set(by_qid_c))

    # Bucketize por seed_coverage_status × delta (C - A1) na métrica composta CR+G
    buckets: dict[tuple, list[str]] = defaultdict(list)
    for qid in common:
        a, c = by_qid_a1[qid], by_qid_c[qid]
        scs = a.get("seed_coverage_status", "?")
        d_ar = c.get("AR", 0) - a.get("AR", 0)
        d_cr = c.get("CR", 0) - a.get("CR", 0)
        d_g = c.get("G", 0) - a.get("G", 0)
        composite = d_cr + d_g  # foco principal
        if composite > 0.05:
            tag = "C_wins_CRG"
        elif composite < -0.05:
            tag = "A1_wins_CRG"
        else:
            tag = "tie_CRG"
        rel = a.get("relation_type", "?")
        buckets[(scs, tag, rel)].append(qid)

    chosen: list[str] = []
    keys = list(buckets.keys())
    rng.shuffle(keys)
    # round-robin sampling até preencher n
    while len(chosen) < n and keys:
        empty = []
        for key in keys:
            if buckets[key]:
                qid = buckets[key].pop()
                chosen.append(qid)
                if len(chosen) >= n:
                    break
            else:
                empty.append(key)
        for k in empty:
            keys.remove(k)

    items = []
    for qid in chosen:
        a, c = by_qid_a1[qid], by_qid_c[qid]
        items.append({
            "benchmark": "local",
            "query_id": qid,
            "query": a["query"],
            "seed_coverage_status": a.get("seed_coverage_status"),
            "relation_type": a.get("relation_type"),
            "systems": {
                "A1_bm25_vector": {
                    "response": a["response"],
                    "AR_v2": a.get("AR"),
                    "CR_v2": a.get("CR"),
                    "G_v2": a.get("G"),
                },
                "C_plus_kg_prose_facts_v1": {
                    "response": c["response"],
                    "AR_v2": c.get("AR"),
                    "CR_v2": c.get("CR"),
                    "G_v2": c.get("G"),
                },
            },
            "delta_C_minus_A1": {
                "AR": round(c.get("AR", 0) - a.get("AR", 0), 4),
                "CR": round(c.get("CR", 0) - a.get("CR", 0), 4),
                "G": round(c.get("G", 0) - a.get("G", 0), 4),
            },
            # campos a serem preenchidos pelo avaliador
            "expected": {
                "preference": None,        # "A1", "C", "tie"
                "correctness": None,       # 1..5
                "groundedness": None,      # 1..5
                "hallucination": None,     # bool
                "reasoning": None,
            },
        })
    return items


def stratify_multihop(rows_by_sys: dict[str, list[dict]], n: int,
                       rng: random.Random) -> list[dict]:
    a1 = rows_by_sys.get("A1_bm25_vector", [])
    c = rows_by_sys.get("C_plus_kg_prose_facts_v1", [])
    if not a1 or not c:
        return []
    by_a1 = {r["query_id"]: r for r in a1}
    by_c = {r["query_id"]: r for r in c}
    common = sorted(set(by_a1) & set(by_c))
    rng.shuffle(common)
    items = []
    for qid in common[:n]:
        ra, rc = by_a1[qid], by_c[qid]
        items.append({
            "benchmark": "multihop",
            "query_id": qid,
            "query": ra["query"],
            "relation_type": ra.get("relation_type"),
            "systems": {
                "A1_bm25_vector": {
                    "response": ra["response"],
                    "AR_v2": ra.get("AR"),
                    "CR_v2": ra.get("CR"),
                    "G_v2": ra.get("G"),
                },
                "C_plus_kg_prose_facts_v1": {
                    "response": rc["response"],
                    "AR_v2": rc.get("AR"),
                    "CR_v2": rc.get("CR"),
                    "G_v2": rc.get("G"),
                },
            },
            "delta_C_minus_A1": {
                "AR": round(rc.get("AR", 0) - ra.get("AR", 0), 4),
                "CR": round(rc.get("CR", 0) - ra.get("CR", 0), 4),
                "G": round(rc.get("G", 0) - ra.get("G", 0), 4),
            },
            "expected": {
                "preference": None,
                "correctness": None,
                "groundedness": None,
                "hallucination": None,
                "reasoning": None,
            },
        })
    return items


def stratify_global(global_path: Path, pairwise_lc_path: Path, n: int,
                     rng: random.Random) -> list[dict]:
    if not pairwise_lc_path.exists():
        return []
    pairs = json.loads(pairwise_lc_path.read_text())
    cmp = next(iter(pairs.values()))
    per_q = cmp.get("per_query", [])

    # bucket por (vitória D em comprehensiveness?) × (vitória A1 em directness?)
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    label_a, label_b = cmp.get("label_a"), cmp.get("label_b")

    def winner_label(crit_block: dict) -> str:
        """Extrai vencedor robusto a vários esquemas (winner_label, winner, majority)."""
        if not crit_block:
            return "?"
        if "winner_label" in crit_block:
            return str(crit_block["winner_label"]).lower()
        w = crit_block.get("winner") or crit_block.get("majority")
        if w in (1, "1", "a"):
            return "a"
        if w in (2, "2", "b"):
            return "b"
        # fallback: counts
        wins_a = crit_block.get("wins_a", 0)
        wins_b = crit_block.get("wins_b", 0)
        if wins_a > wins_b:
            return "a"
        if wins_b > wins_a:
            return "b"
        return "tie"

    for pq in per_q:
        crit = pq.get("criteria", {})
        comp_w = winner_label(crit.get("comprehensiveness", {}))
        direc_w = winner_label(crit.get("directness", {}))
        # label_b is D (D_global) — D wins comprehensiveness when comp_w == "b"
        # label_a is A1 — A1 wins directness when direc_w == "a"
        comp_d_wins = (comp_w == "b")
        direc_a1_wins = (direc_w == "a")
        buckets[(comp_d_wins, direc_a1_wins)].append(pq)

    chosen: list[dict] = []
    keys = list(buckets.keys())
    rng.shuffle(keys)
    while len(chosen) < n and keys:
        empty = []
        for key in keys:
            if buckets[key]:
                rng.shuffle(buckets[key])
                chosen.append(buckets[key].pop())
                if len(chosen) >= n:
                    break
            else:
                empty.append(key)
        for k in empty:
            keys.remove(k)

    # cross-reference responses from global_test_v1
    global_data = json.loads(global_path.read_text()) if global_path.exists() else {}
    global_rows: dict[str, dict[str, dict]] = {}
    for sys_key, sys_v in global_data.items():
        if isinstance(sys_v, dict) and "rows" in sys_v:
            global_rows[sys_key] = {r["query_id"]: r for r in sys_v["rows"]}

    items = []
    for pq in chosen:
        qid = pq.get("query_id")
        a_resp = global_rows.get("A1_global", {}).get(qid, {}).get("response")
        d_resp = global_rows.get("D_global", {}).get(qid, {}).get("response")
        items.append({
            "benchmark": "global",
            "query_id": qid,
            "query": pq.get("query"),
            "len_a_chars": pq.get("len_a_chars"),
            "len_b_chars": pq.get("len_b_chars"),
            "label_a": label_a,
            "label_b": label_b,
            "criteria_v2": pq.get("criteria"),
            "systems": {
                "A1_global": {"response": a_resp},
                "D_global": {"response": d_resp},
            },
            "expected": {
                "preference_comprehensiveness": None,
                "preference_directness": None,
                "preference_diversity": None,
                "preference_empowerment": None,
                "agreement_with_v2_judge": None,
                "reasoning": None,
            },
        })
    return items


def write_md_report(items: list[dict], path: Path) -> None:
    lines = [
        "# Validation Sample — strong judge / human review",
        "",
        f"Total items: {len(items)}.",
        "",
    ]
    by_bench = Counter(i["benchmark"] for i in items)
    for bench, n in by_bench.items():
        lines.append(f"- {bench}: {n}")
    lines.append("")
    lines.append("Each item ships with `systems[*].response` and `expected.*` "
                 "fields to be filled by the validator. The `delta_C_minus_A1` "
                 "or `criteria_v2` fields show what the cheap judge (gpt-4o-mini) "
                 "reported, so divergence can be measured.")
    lines.append("")
    lines.append("## Stratification breakdown")
    lines.append("")
    bench_breakdown: dict[str, Counter] = defaultdict(Counter)
    for it in items:
        b = it["benchmark"]
        if b == "local":
            scs = it.get("seed_coverage_status", "?")
            rel = it.get("relation_type", "?")
            bench_breakdown[b][f"{scs}/{rel}"] += 1
        elif b == "multihop":
            rel = it.get("relation_type", "?")
            bench_breakdown[b][rel] += 1
        elif b == "global":
            crit = it.get("criteria_v2", {}) or {}
            comp_block = crit.get("comprehensiveness", {})
            direc_block = crit.get("directness", {})
            comp_d = (str(comp_block.get("winner_label", "")).lower() == "b")
            direc_a = (str(direc_block.get("winner_label", "")).lower() == "a")
            bench_breakdown[b][f"comp_D_wins={comp_d}/direct_A1_wins={direc_a}"] += 1
    for bench, counts in bench_breakdown.items():
        lines.append(f"\n### {bench}\n")
        for k, c in counts.most_common():
            lines.append(f"- {k}: {c}")
    path.write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",
                        default="results/graphrag_comparison/v3_final")
    parser.add_argument("--output", default="validation_sample.jsonl")
    parser.add_argument("--md-output", default="validation_sample.md")
    parser.add_argument("--n-local", type=int, default=30)
    parser.add_argument("--n-multihop", type=int, default=10)
    parser.add_argument("--n-global", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    rng = random.Random(args.seed)

    items: list[dict] = []
    local_rows = load_rows(
        in_dir / "local_test_v1.json",
        ["A1_bm25_vector", "B_plus_kg_v1", "C_plus_kg_prose_facts_v1"],
    )
    items.extend(stratify_local(local_rows, args.n_local, rng))

    multi_rows = load_rows(
        in_dir / "multihop_test_v1.json",
        ["A1_bm25_vector", "B_plus_kg_v1", "C_plus_kg_prose_facts_v1"],
    )
    items.extend(stratify_multihop(multi_rows, args.n_multihop, rng))

    items.extend(stratify_global(
        in_dir / "global_test_v1.json",
        in_dir / "pairwise_test_v1_randomized_lc1500.json",
        args.n_global, rng,
    ))

    out = in_dir / args.output
    with open(out, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    write_md_report(items, in_dir / args.md_output)
    print(f"Wrote {len(items)} items to {out}")
    print(f"Wrote MD report to {in_dir / args.md_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
