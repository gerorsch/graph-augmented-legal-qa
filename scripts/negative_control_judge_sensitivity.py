"""Run negative controls over saved v2 local benchmark outputs.

The goal is to test whether AR/CR/G judges distinguish real examples from
deliberately mismatched query/response/context combinations.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.evaluation.lqrag_judge import LQRAGJudge


METRICS = ("AR", "CR", "G")


def resolve_project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else config.PROJECT_ROOT / p


def safe_model_name(model: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in model.lower()).strip("_")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def pick_random_partner(rows: list[dict[str, Any]], idx: int, rng: random.Random) -> int:
    if len(rows) <= 1:
        return idx
    choices = [i for i in range(len(rows)) if i != idx]
    return rng.choice(choices)


def pick_hard_partner(rows: list[dict[str, Any]], idx: int, rng: random.Random) -> int:
    row = rows[idx]
    candidates = [
        i for i, other in enumerate(rows)
        if i != idx and other.get("relation_type") == row.get("relation_type")
    ]
    if not candidates:
        candidates = [
            i for i, other in enumerate(rows)
            if i != idx and other.get("source_doc") == row.get("source_doc")
        ]
    if not candidates:
        return pick_random_partner(rows, idx, rng)
    return rng.choice(candidates)


def context_text(row: dict[str, Any]) -> list[str]:
    return [c.get("text", "") for c in row.get("context_chunks", [])]


def score_control(
    *,
    control: str,
    row: dict[str, Any],
    partner: dict[str, Any],
    judge: LQRAGJudge,
) -> dict[str, Any]:
    query = row.get("query", "")

    if control == "response_shuffle":
        response = partner.get("response", "")
        chunks = context_text(row)
        metric_names = ("AR",)
    elif control == "context_shuffle":
        response = row.get("response", "")
        chunks = context_text(partner)
        metric_names = ("CR", "G")
    elif control == "both_shuffle":
        response = partner.get("response", "")
        chunks = context_text(partner)
        metric_names = ("AR", "CR", "G")
    elif control == "hard_response_shuffle":
        response = partner.get("response", "")
        chunks = context_text(row)
        metric_names = ("AR",)
    else:
        raise ValueError(f"Unknown control: {control}")

    scores: dict[str, float | None] = {"AR": None, "CR": None, "G": None}
    t0 = time.time()
    if "AR" in metric_names:
        scores["AR"], _ = judge.answer_relevance(query, response)
    if "CR" in metric_names:
        scores["CR"], _ = judge.context_relevance_chunks(query, chunks)
    if "G" in metric_names:
        scores["G"], _ = judge.groundedness(response, chunks)
    elapsed = time.time() - t0

    out: dict[str, Any] = {
        "query_id": row.get("query_id"),
        "partner_query_id": partner.get("query_id"),
        "control": control,
        "query": query,
        "partner_query": partner.get("query", ""),
        "relation_type": row.get("relation_type"),
        "partner_relation_type": partner.get("relation_type"),
        "source_doc": row.get("source_doc"),
        "partner_source_doc": partner.get("source_doc"),
        "n_context_chunks": len(chunks),
        "judge_time_s": elapsed,
    }
    for metric in METRICS:
        original = row.get(metric)
        control_score = scores[metric]
        out[f"{metric}_original"] = original
        out[metric] = control_score
        out[f"d{metric}"] = (
            control_score - float(original)
            if control_score is not None and original is not None
            else None
        )
    return out


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {"n": len(rows)}
    for metric in METRICS:
        scored = [r for r in rows if r.get(metric) is not None]
        vals = [float(r[metric]) for r in scored]
        orig = [float(r[f"{metric}_original"]) for r in scored]
        deltas = [float(r[f"d{metric}"]) for r in scored if r.get(f"d{metric}") is not None]
        summary[metric] = mean(vals)
        summary[f"{metric}_original"] = mean(orig)
        summary[f"d{metric}"] = mean(deltas)
        summary[f"{metric}_fpr_ge_0.8"] = (
            sum(v >= 0.8 for v in vals) / len(vals) if vals else None
        )
        summary[f"{metric}_fpr_ge_0.9"] = (
            sum(v >= 0.9 for v in vals) / len(vals) if vals else None
        )
    return summary


def aggregate_by_control(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["control"]].append(row)
    return {control: aggregate(group) for control, group in sorted(groups.items())}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="results/graphrag_comparison/dataset_v2_phase1/local_dev_a1_b.json",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--judge-model", default="gpt-4o")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["A1_bm25_vector", "B_plus_kg"],
    )
    parser.add_argument(
        "--controls",
        nargs="+",
        choices=[
            "response_shuffle",
            "context_shuffle",
            "both_shuffle",
            "hard_response_shuffle",
        ],
        default=["response_shuffle", "context_shuffle", "both_shuffle"],
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = resolve_project_path(args.input)
    output_path = (
        resolve_project_path(args.output)
        if args.output
        else input_path.with_name(
            f"{input_path.stem}_negative_controls_{safe_model_name(args.judge_model)}"
            f"_sample{args.limit}.json"
        )
    )
    data = json.loads(input_path.read_text())
    judge = LQRAGJudge(model=args.judge_model)
    rng = random.Random(args.seed)

    result: dict[str, Any] = {
        "config": {
            "input": str(input_path),
            "output": str(output_path),
            "judge_model": args.judge_model,
            "limit": args.limit,
            "seed": args.seed,
            "variants": args.variants,
            "controls": args.controls,
            "notes": {
                "response_shuffle": "query_i + response_j; scores AR only",
                "context_shuffle": "query_i + response_i + context_j; scores CR/G",
                "both_shuffle": "query_i + response_j + context_j; scores AR/CR/G",
                "hard_response_shuffle": "query_i + same-relation/source response_j; scores AR only",
            },
        },
        "variants": {},
    }

    for variant in args.variants:
        source_rows = data.get("variants", {}).get(variant, {}).get("rows", [])
        sample = source_rows[: args.limit]
        rows: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []
        print(f"\n[{variant}] {len(sample)} rows, controls={','.join(args.controls)}")

        for control in args.controls:
            print(f"[{variant}] control={control}", flush=True)
            for idx, row in enumerate(sample):
                try:
                    partner_idx = (
                        pick_hard_partner(sample, idx, rng)
                        if control == "hard_response_shuffle"
                        else pick_random_partner(sample, idx, rng)
                    )
                    scored = score_control(
                        control=control,
                        row=row,
                        partner=sample[partner_idx],
                        judge=judge,
                    )
                    rows.append(scored)
                    control_rows = [r for r in rows if r["control"] == control]
                    avg = aggregate(control_rows)
                    bits = []
                    for metric in METRICS:
                        fpr = avg.get(f"{metric}_fpr_ge_0.8")
                        if fpr is not None:
                            bits.append(
                                f"{metric}={avg[metric]:.3f} "
                                f"d{metric}={avg[f'd{metric}']:+.3f} "
                                f"FPR@.8={fpr:.2f}"
                            )
                    print(
                        f"[{variant}] {control} {len(control_rows)}/{len(sample)} "
                        + " | ".join(bits),
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append({
                        "control": control,
                        "query_id": row.get("query_id"),
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                    print(
                        f"[{variant}] {control} {idx + 1}/{len(sample)} FAIL "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )

                result["variants"][variant] = {
                    "n_source_rows": len(sample),
                    "n_control_rows": len(rows),
                    "n_failures": len(failures),
                    "summary_by_control": aggregate_by_control(rows),
                    "rows": rows,
                    "failures": failures,
                }
                write_json(output_path, result)

    print("\nSummary")
    for variant, payload in result["variants"].items():
        print(f"\n{variant}")
        for control, avg in payload["summary_by_control"].items():
            parts = [f"{control:22s}"]
            for metric in METRICS:
                fpr = avg.get(f"{metric}_fpr_ge_0.8")
                if fpr is not None:
                    parts.append(
                        f"{metric} {avg[f'{metric}_original']:.3f}->{avg[metric]:.3f} "
                        f"({avg[f'd{metric}']:+.3f}, FPR@.8={fpr:.2f})"
                    )
            print("  " + "  ".join(parts))
    print(f"\n[done] {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
