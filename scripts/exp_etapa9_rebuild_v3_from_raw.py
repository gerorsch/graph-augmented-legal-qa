"""Reconstrói `results/graphrag_comparison/v3_final/*.json` a partir dos dados v2.

Estratégia (zero LLM cost):
1. Lê cada arquivo de v2_clean (que preservou `raw_response` por linha).
2. Aplica o `clean_response` atualizado (cortes Fase 1) sobre `raw_response`.
3. Gera `response`, `was_cleaned_v3`, `judge_stale_v3` (True quando o texto mudou
   entre v2 e v3 — então AR/G precisam de re-judge para refletir o texto limpo).
4. CR (Context Relevance) é função apenas de `query × chunks`, então é estável
   entre versões e mantemos os scores existentes.
5. Recalcula `avg`, `per_relation`, `per_seed_coverage_status` — para AR/G,
   linhas com `judge_stale_v3=True` ficam marcadas; o agregado v3 reflete os
   scores v2 herdados (transparente: somente o re-judge das linhas afetadas
   atualiza esses números).

Uso:
    python scripts/exp_etapa9_rebuild_v3_from_raw.py \
        --input-dir results/graphrag_comparison/v2_clean \
        --output-dir results/graphrag_comparison/v3_final
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.response_cleaner import clean_response


SRC_FILES = [
    "local_test_v1.json",
    "local_dev_v1.json",
    "multihop_test_v1.json",
    "multihop_dev_v1.json",
    "global_test_v1.json",
]


def rebuild_row(row: dict) -> tuple[dict, bool]:
    raw = row.get("raw_response") or row.get("response") or ""
    cleaned, was_cleaned_v3 = clean_response(raw)
    prev_response = row.get("response", "")
    text_changed = cleaned != prev_response
    new_row = dict(row)
    new_row["response"] = cleaned
    new_row["raw_response"] = raw
    new_row["n_chars_cleaned"] = len(cleaned)
    new_row["was_cleaned_v3"] = was_cleaned_v3
    new_row["judge_stale_v3"] = text_changed
    new_row["was_cleaned"] = bool(was_cleaned_v3)  # legacy alias
    return new_row, text_changed


def aggregate_avg(rows: list[dict], keys=("AR", "CR", "G")) -> dict:
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        out[k] = round(sum(vals) / len(vals), 6) if vals else 0.0
    return out


def aggregate_grouped(rows: list[dict], group_field: str,
                       keys=("AR", "CR", "G")) -> dict:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[str(r.get(group_field, "?"))].append(r)
    out = {}
    for g, rs in buckets.items():
        agg = aggregate_avg(rs, keys=keys)
        agg["n"] = len(rs)
        out[g] = agg
    return out


def rebuild_system(name: str, sys_obj: dict) -> dict:
    rows = sys_obj.get("rows") or []
    new_rows = []
    n_text_changed = 0
    for row in rows:
        new_row, changed = rebuild_row(row)
        if changed:
            n_text_changed += 1
        new_rows.append(new_row)

    new_sys = dict(sys_obj)
    new_sys["rows"] = new_rows
    new_sys["avg"] = aggregate_avg(new_rows)
    if any("relation_type" in r for r in new_rows):
        new_sys["per_relation"] = aggregate_grouped(new_rows, "relation_type")
    if any("seed_coverage_status" in r for r in new_rows):
        new_sys["per_seed_coverage_status"] = aggregate_grouped(
            new_rows, "seed_coverage_status"
        )
    new_sys["v3_rebuild"] = {
        "n_rows": len(new_rows),
        "n_text_changed": n_text_changed,
        "n_judge_stale": n_text_changed,
        "note": (
            "AR/G aggregates inherit v2 scores; rows with judge_stale_v3=True "
            "must be re-judged on the cleaned response. CR is unchanged "
            "(depends only on query×chunks)."
        ),
    }
    return new_sys


def rebuild_file(src: Path, dst: Path) -> dict:
    with open(src) as f:
        data = json.load(f)

    out_data = {}
    summary = {"file": dst.name, "systems": {}}
    for k, v in data.items():
        if isinstance(v, dict) and "rows" in v:
            new_sys = rebuild_system(k, v)
            out_data[k] = new_sys
            summary["systems"][k] = {
                "n_rows": new_sys["v3_rebuild"]["n_rows"],
                "n_text_changed": new_sys["v3_rebuild"]["n_text_changed"],
                "avg_v3_inherited": new_sys["avg"],
            }
        else:
            out_data[k] = v

    out_data["_v3_meta"] = {
        "source": f"v2_clean/{src.name}",
        "rebuild": "raw_response → clean_response (v3 rules) — offline, no LLM call.",
        "note": (
            "AR/G aggregates inherit v2 scores until re-judge is run on rows "
            "where judge_stale_v3=True. CR is unchanged (depends only on "
            "query×chunks)."
        ),
    }

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w") as f:
        json.dump(out_data, f, indent=2, ensure_ascii=False)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="results/graphrag_comparison/v2_clean")
    parser.add_argument("--output-dir", default="results/graphrag_comparison/v3_final")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    summaries = []
    for fn in SRC_FILES:
        src = in_dir / fn
        if not src.exists():
            print(f"[skip] {src} not found")
            continue
        dst = out_dir / fn
        s = rebuild_file(src, dst)
        summaries.append(s)
        total_changed = sum(v["n_text_changed"] for v in s["systems"].values())
        total_rows = sum(v["n_rows"] for v in s["systems"].values())
        print(f"[ok] {dst.name}: {total_rows} rows, {total_changed} text changes "
              f"(judge_stale_v3=True)")

    meta = {"files": summaries}
    with open(out_dir / "_rebuild_summary.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nWrote {out_dir / '_rebuild_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
