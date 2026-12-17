"""Re-roda AR e G (TruLens / GPT-4o) somente nas linhas marcadas como
`judge_stale_v3=True` em `results/graphrag_comparison/v3_final/*.json`.

Justificativa: a Fase 1 atualizou o cleaner para remover ~10 padrões adicionais
de prompt/retrieval leakage. As linhas onde o texto da resposta mudou entre v2
e v3 têm AR/G v2 enviesados pelo leakage — re-judge é necessário **só nessas**.

CR (Context Relevance) **não** muda: depende apenas de `query × chunks`,
ambos preservados de v2.

Custo estimado (somando todos os arquivos): ~170 linhas afetadas × 2 calls
(AR+G) = ~340 calls @ ~$0.001-0.005 cada → ordem de magnitude ~$1-2 USD.

Pré-requisitos:
- env var `OPENAI_API_KEY` configurada
- pacote `trulens.providers.openai` instalado (já presente no requirements)

Uso (dry-run conta linhas e custo, não chama API):
    python scripts/exp_etapa9_rejudge_stale_v3.py --dry-run

Uso real (faz API calls):
    python scripts/exp_etapa9_rejudge_stale_v3.py \
        --files local_test_v1.json multihop_test_v1.json global_test_v1.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

DEFAULT_FILES = [
    "local_test_v1.json",
    "local_dev_v1.json",
    "multihop_test_v1.json",
    "multihop_dev_v1.json",
    "global_test_v1.json",
]


def aggregate_avg(rows: list[dict], keys=("AR", "CR", "G")) -> dict:
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        out[k] = round(sum(vals) / len(vals), 6) if vals else 0.0
    return out


def aggregate_grouped(rows: list[dict], group_field: str,
                       keys=("AR", "CR", "G")) -> dict:
    from collections import defaultdict
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[str(r.get(group_field, "?"))].append(r)
    out = {}
    for g, rs in buckets.items():
        agg = aggregate_avg(rs, keys=keys)
        agg["n"] = len(rs)
        out[g] = agg
    return out


def reload_chunks(row: dict) -> list[str]:
    """Returns chunk *text*, or [] if only metadata labels are persisted.

    The Etapa 6 scripts persisted `chunk_sources` (str labels) and `n_chunks`
    (count) but not the actual chunk text — so G cannot be re-judged without
    re-running retrieval. Caller must check return is non-empty before calling
    judge.groundedness().
    """
    chunks = row.get("chunks") or row.get("context_chunks") or []
    if isinstance(chunks, list) and chunks and isinstance(chunks[0], dict):
        chunks = [c.get("text", "") for c in chunks]
    # Filter out empty / non-string entries
    return [c for c in chunks if isinstance(c, str) and c.strip()]


def count_stale(path: Path) -> tuple[int, int]:
    data = json.loads(path.read_text())
    n_rows = 0
    n_stale = 0
    for k, v in data.items():
        if not (isinstance(v, dict) and "rows" in v):
            continue
        for r in v["rows"]:
            n_rows += 1
            if r.get("judge_stale_v3"):
                n_stale += 1
    return n_rows, n_stale


def rejudge_file(path: Path, judge) -> dict:
    data = json.loads(path.read_text())
    summary = {"file": path.name, "systems": {}}
    n_g_skipped_global = 0
    for sys_key, sys_v in data.items():
        if not (isinstance(sys_v, dict) and "rows" in sys_v):
            continue
        n_rejudged = 0
        n_g_skipped = 0
        for row in sys_v["rows"]:
            if not row.get("judge_stale_v3"):
                continue
            chunks = reload_chunks(row)
            new_ar, _ = judge.answer_relevance(row["query"], row["response"])
            row["AR_v2"] = row.get("AR")
            row["AR"] = new_ar
            if chunks:
                new_g, _ = judge.groundedness(row["response"], chunks)
                row["G_v2"] = row.get("G")
                row["G"] = new_g
            else:
                # G cannot be refreshed — chunk text not persisted at run time
                row["G_stale_v3_no_chunks"] = True
                n_g_skipped += 1
            row["judge_stale_v3"] = False
            row["judge_rejudged_v3"] = True
            n_rejudged += 1
        sys_v["avg"] = aggregate_avg(sys_v["rows"])
        if any("relation_type" in r for r in sys_v["rows"]):
            sys_v["per_relation"] = aggregate_grouped(sys_v["rows"], "relation_type")
        if any("seed_coverage_status" in r for r in sys_v["rows"]):
            sys_v["per_seed_coverage_status"] = aggregate_grouped(
                sys_v["rows"], "seed_coverage_status"
            )
        summary["systems"][sys_key] = {
            "n_rejudged": n_rejudged,
            "n_g_skipped_no_chunks": n_g_skipped,
            "avg_v3": sys_v["avg"],
        }
        n_g_skipped_global += n_g_skipped
    meta = data.setdefault("_v3_meta", {})
    meta["rejudge_completed"] = True
    meta["rejudge_n_g_skipped_no_chunks"] = n_g_skipped_global
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",
                        default="results/graphrag_comparison/v3_final")
    parser.add_argument("--files", nargs="*", default=DEFAULT_FILES)
    parser.add_argument("--dry-run", action="store_true",
                        help="Apenas conta linhas afetadas, sem chamar API.")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)

    total_stale = 0
    for fn in args.files:
        path = in_dir / fn
        if not path.exists():
            print(f"[skip] {path}")
            continue
        n_rows, n_stale = count_stale(path)
        total_stale += n_stale
        print(f"  {fn}: {n_rows} rows, {n_stale} stale → ~{n_stale * 2} judge calls")

    print(f"\nTOTAL stale rows across files: {total_stale} "
          f"(~{total_stale * 2} judge calls)")

    if args.dry_run:
        print("\n[dry-run] Skipping API calls.")
        return 0

    if not os.environ.get("OPENAI_API_KEY"):
        print("\nERROR: OPENAI_API_KEY not set; refusing to call API.")
        return 1

    from src.evaluation.lqrag_judge import LQRAGJudge

    print("\nInstantiating judge (TruLens OpenAI provider)…")
    judge = LQRAGJudge()

    summaries = []
    for fn in args.files:
        path = in_dir / fn
        if not path.exists():
            continue
        t0 = time.time()
        s = rejudge_file(path, judge)
        elapsed = time.time() - t0
        n_rejudged = sum(v["n_rejudged"] for v in s["systems"].values())
        print(f"[ok] {fn}: rejudged {n_rejudged} rows in {elapsed:.0f}s")
        summaries.append(s)

    out = in_dir / "_rejudge_summary.json"
    out.write_text(json.dumps({"runs": summaries}, indent=2))
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
