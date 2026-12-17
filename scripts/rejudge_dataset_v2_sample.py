"""Rejudge an existing v2 A1/B benchmark sample with a different LLM judge.

This keeps retrieval contexts and generated answers fixed, isolating the effect
of changing the AR/CR/G judge model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.evaluation.lqrag_judge import LQRAGJudge


def resolve_project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else config.PROJECT_ROOT / p


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [row[key] for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else 0.0


def aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "AR": mean(rows, "AR"),
        "CR": mean(rows, "CR"),
        "G": mean(rows, "G"),
        "AR_original": mean(rows, "AR_original"),
        "CR_original": mean(rows, "CR_original"),
        "G_original": mean(rows, "G_original"),
        "dAR": mean(rows, "dAR"),
        "dCR": mean(rows, "dCR"),
        "dG": mean(rows, "dG"),
    }


def rejudge_row(row: dict[str, Any], judge: LQRAGJudge) -> dict[str, Any]:
    chunks_text = [c.get("text", "") for c in row.get("context_chunks", [])]
    response = row.get("response", "")
    query = row.get("query", "")

    t0 = time.time()
    ar, _ = judge.answer_relevance(query, response)
    cr, _ = judge.context_relevance_chunks(query, chunks_text)
    grounded, _ = judge.groundedness(response, chunks_text)
    elapsed = time.time() - t0

    return {
        "query_id": row.get("query_id"),
        "variant_source": row.get("variant_source"),
        "query": query,
        "relation_type": row.get("relation_type"),
        "source_doc": row.get("source_doc"),
        "response": response,
        "n_chunks": len(chunks_text),
        "original_judge_model": row.get("judge_model"),
        "new_judge_model": judge.model,
        "AR_original": row.get("AR"),
        "CR_original": row.get("CR"),
        "G_original": row.get("G"),
        "AR": ar,
        "CR": cr,
        "G": grounded,
        "dAR": ar - float(row.get("AR", 0.0)),
        "dCR": cr - float(row.get("CR", 0.0)),
        "dG": grounded - float(row.get("G", 0.0)),
        "judge_time_s": elapsed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="results/graphrag_comparison/dataset_v2_phase1/local_dev_a1_b.json",
    )
    parser.add_argument(
        "--output",
        default=(
            "results/graphrag_comparison/dataset_v2_phase1/"
            "local_dev_a1_b_rejudge_gpt4o_sample20.json"
        ),
    )
    parser.add_argument("--judge-model", default="gpt-4o")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["A1_bm25_vector", "B_plus_kg"],
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = resolve_project_path(args.input)
    output_path = resolve_project_path(args.output)

    data = json.loads(input_path.read_text())
    judge = LQRAGJudge(model=args.judge_model)

    result: dict[str, Any] = {
        "config": {
            "input": str(input_path),
            "output": str(output_path),
            "judge_model": args.judge_model,
            "limit": args.limit,
            "variants": args.variants,
        },
        "variants": {},
    }

    for variant in args.variants:
        rows = data.get("variants", {}).get(variant, {}).get("rows", [])
        sample = rows[: args.limit]
        judged_rows = []
        failures = []
        print(f"\n[{variant}] rejudging {len(sample)} rows with {args.judge_model}")
        for idx, row in enumerate(sample, 1):
            try:
                row = {**row, "variant_source": variant}
                judged = rejudge_row(row, judge)
                judged_rows.append(judged)
                avg = aggregate(judged_rows)
                print(
                    f"[{variant}] {idx}/{len(sample)} "
                    f"AR={avg['AR']:.3f} CR={avg['CR']:.3f} G={avg['G']:.3f} "
                    f"dAR={avg['dAR']:+.3f} dCR={avg['dCR']:+.3f} dG={avg['dG']:+.3f}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                failures.append({
                    "query_id": row.get("query_id"),
                    "error": f"{type(exc).__name__}: {exc}",
                })
                print(
                    f"[{variant}] {idx}/{len(sample)} FAIL "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )

            result["variants"][variant] = {
                "n": len(sample),
                "n_ok": len(judged_rows),
                "n_failures": len(failures),
                "avg": aggregate(judged_rows),
                "rows": judged_rows,
                "failures": failures,
            }
            write_json(output_path, result)

    print("\nSummary")
    for variant, payload in result["variants"].items():
        avg = payload["avg"]
        print(
            f"{variant:18s} n={payload['n_ok']:2d} "
            f"AR {avg['AR_original']:.3f}->{avg['AR']:.3f} ({avg['dAR']:+.3f})  "
            f"CR {avg['CR_original']:.3f}->{avg['CR']:.3f} ({avg['dCR']:+.3f})  "
            f"G {avg['G_original']:.3f}->{avg['G']:.3f} ({avg['dG']:+.3f})"
        )
    print(f"\n[done] {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
