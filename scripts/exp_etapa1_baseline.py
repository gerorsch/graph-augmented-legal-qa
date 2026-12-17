"""
Etapa 1 da comparação LQ-RAG vs GraphRAG: revalidar baseline A1.

Subset dos resultados existentes de `data/processed/trulens_abc_200.json`
para os splits dev/test do Layer 5. Não re-roda inferência se A's 200 já
estão completas.

Saídas:
    results/graphrag_comparison/a1_baseline_dev.json
    results/graphrag_comparison/a1_baseline_test.json
    results/graphrag_comparison/baseline_summary.md
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

DATASET_VERSION = "legal_kg_v1"
RELEASE_DIR = config.PROJECT_ROOT / "data" / "releases" / DATASET_VERSION
RESULTS_DIR = config.PROJECT_ROOT / "results" / "graphrag_comparison"


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().strip().split("\n") if l]


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Carrega split de queries
    splits = {
        "dev": load_jsonl(RELEASE_DIR / "layer5_benchmarks/splits/local/dev_queries.jsonl"),
        "test": load_jsonl(RELEASE_DIR / "layer5_benchmarks/splits/local/test_queries.jsonl"),
    }
    split_query_ids = {k: {q["query_id"] for q in v} for k, v in splits.items()}
    print(f"Splits: dev={len(splits['dev'])}, test={len(splits['test'])}")

    # Carrega eval_200 (A's 200 queries completas)
    eval_data = json.loads((config.PROCESSED_DIR / "trulens_abc_200.json").read_text())
    a_rows = eval_data["A_bm25_vector"]["rows"]
    print(f"A1 rows in trulens_abc_200: {len(a_rows)}")

    # Subset para cada split
    for split_name, query_ids in split_query_ids.items():
        rows = [r for r in a_rows if r["query_id"] in query_ids]
        if not rows:
            print(f"[warn] {split_name}: 0 matching rows")
            continue

        ar = [r["AR"] for r in rows]
        cr = [r["CR"] for r in rows]
        g = [r["G"] for r in rows]

        # per relation_type
        per_rel: dict = defaultdict(lambda: {"n": 0, "AR": [], "CR": [], "G": []})
        for r in rows:
            rel = r.get("relation_type", "unknown")
            per_rel[rel]["n"] += 1
            per_rel[rel]["AR"].append(r["AR"])
            per_rel[rel]["CR"].append(r["CR"])
            per_rel[rel]["G"].append(r["G"])

        # per seed_coverage_status
        # join with split metadata
        split_lookup = {q["query_id"]: q for q in splits[split_name]}
        per_seed: dict = defaultdict(lambda: {"n": 0, "AR": [], "CR": [], "G": []})
        for r in rows:
            qid = r["query_id"]
            status = split_lookup.get(qid, {}).get("seed_coverage_status", "unknown")
            per_seed[status]["n"] += 1
            per_seed[status]["AR"].append(r["AR"])
            per_seed[status]["CR"].append(r["CR"])
            per_seed[status]["G"].append(r["G"])

        out = {
            "kg_version": DATASET_VERSION,
            "config": "A1_bm25_vector",
            "split": split_name,
            "build_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "n_queries_split": len(query_ids),
            "n_evaluated": len(rows),
            "n_failures": 0,
            "avg": {
                "AR": statistics.mean(ar),
                "CR": statistics.mean(cr),
                "G": statistics.mean(g),
            },
            "stdev": {
                "AR": statistics.stdev(ar) if len(ar) > 1 else 0,
                "CR": statistics.stdev(cr) if len(cr) > 1 else 0,
                "G": statistics.stdev(g) if len(g) > 1 else 0,
            },
            "per_relation_type": {
                k: {
                    "n": v["n"],
                    "AR": statistics.mean(v["AR"]) if v["AR"] else None,
                    "CR": statistics.mean(v["CR"]) if v["CR"] else None,
                    "G": statistics.mean(v["G"]) if v["G"] else None,
                }
                for k, v in per_rel.items()
            },
            "per_seed_coverage_status": {
                k: {
                    "n": v["n"],
                    "AR": statistics.mean(v["AR"]) if v["AR"] else None,
                    "CR": statistics.mean(v["CR"]) if v["CR"] else None,
                    "G": statistics.mean(v["G"]) if v["G"] else None,
                }
                for k, v in per_seed.items()
            },
            "rows": rows,
            "source": "subset of data/processed/trulens_abc_200.json A_bm25_vector",
        }
        out_path = RESULTS_DIR / f"a1_baseline_{split_name}.json"
        out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"  {split_name}: n={len(rows)}, AR={out['avg']['AR']:.3f}, "
              f"CR={out['avg']['CR']:.3f}, G={out['avg']['G']:.3f}")
        print(f"    saved: {out_path}")

    # Build baseline_summary.md
    dev_data = json.loads((RESULTS_DIR / "a1_baseline_dev.json").read_text())
    test_data = json.loads((RESULTS_DIR / "a1_baseline_test.json").read_text())

    summary = f"""# A1 LQ-RAG Baseline — Etapa 1 Summary

Build: {datetime.now(timezone.utc).isoformat()}

Reproduction of LQ-RAG (Wahidur et al., 2025) on `legal_kg_v1` local benchmark splits.

## Pipeline

| Component | Value |
|---|---|
| Embedding | `wahid028/GIST-Law-Embed` (FT, 1024d) |
| LLM | `wahid028/llama-3-merged-linear` (HFM, 4-bit on RTX 2060 12GB) |
| Reranker | `BAAI/bge-reranker-large`, top-3 |
| Synthesizer | `compact` |
| Prompt | LQ-RAG `custom_prompt` |
| top_k per channel | 15 |
| Channels | BM25 + Vector (no graph) |
| Loop iterativo | **A1 = one-shot** (loop disabled) |
| Judge | TruLens `gpt-4o` (CoT) |

## Aggregate Results

| Split | n | AR | CR | G |
|---|---:|---:|---:|---:|
| **dev**  | {dev_data['n_evaluated']}  | {dev_data['avg']['AR']:.3f}  | {dev_data['avg']['CR']:.3f}  | {dev_data['avg']['G']:.3f}  |
| **test** | {test_data['n_evaluated']} | {test_data['avg']['AR']:.3f} | {test_data['avg']['CR']:.3f} | {test_data['avg']['G']:.3f} |

stdev:

| Split | σ(AR) | σ(CR) | σ(G) |
|---|---:|---:|---:|
| dev  | {dev_data['stdev']['AR']:.3f}  | {dev_data['stdev']['CR']:.3f}  | {dev_data['stdev']['G']:.3f}  |
| test | {test_data['stdev']['AR']:.3f} | {test_data['stdev']['CR']:.3f} | {test_data['stdev']['G']:.3f} |

## Per-Relation Breakdown (test split, n ≥ 5)

| Relation | n | AR | CR | G |
|---|---:|---:|---:|---:|
"""
    for rel, stats in sorted(test_data["per_relation_type"].items(),
                              key=lambda x: -x[1]["n"]):
        if stats["n"] >= 5:
            ar_str = f"{stats['AR']:.3f}" if stats['AR'] is not None else "-"
            cr_str = f"{stats['CR']:.3f}" if stats['CR'] is not None else "-"
            g_str = f"{stats['G']:.3f}" if stats['G'] is not None else "-"
            summary += f"| `{rel}` | {stats['n']} | {ar_str} | {cr_str} | {g_str} |\n"

    summary += "\n## Decomposition by `seed_coverage_status` (test split)\n\n"
    summary += "| Status | n | AR | CR | G |\n|---|---:|---:|---:|---:|\n"
    for status, stats in sorted(test_data["per_seed_coverage_status"].items(),
                                  key=lambda x: -x[1]["n"]):
        ar_str = f"{stats['AR']:.3f}" if stats['AR'] is not None else "-"
        cr_str = f"{stats['CR']:.3f}" if stats['CR'] is not None else "-"
        g_str = f"{stats['G']:.3f}" if stats['G'] is not None else "-"
        summary += f"| `{status}` | {stats['n']} | {ar_str} | {cr_str} | {g_str} |\n"

    summary += f"""
## Decisão A2

Análise complementar pela §Etapa 1 do plano. Opções:

- **(a) replicar com CrewAI**: fiel ao paper, exige instalar CrewAI, configurar agentes, +2-3 dias setup.
- **(b) loop manual simplificado**: LLM regen sem agente, condicionado por threshold AR/CR/G < 0.5; ~1 dia.
- **(c) declarar fora de escopo**: registrar como gap em Discussion da tese.

**Recomendação operacional**: opção (c) — A1 já é suficiente para isolar Δ retrieval entre A/B/C/D/E. A2 vira "trabalho futuro" pra comparação direta com paper LQ-RAG, evitando atrasar Etapa 2-7.

## Source

- Subset of `data/processed/trulens_abc_200.json` (200 queries originally evaluated, all OK).
- Splits from `data/releases/legal_kg_v1/layer5_benchmarks/splits/local/{{dev,test}}_queries.jsonl`.

## Next steps

- Etapa 2: build `src/dataset/legal_kg_loader.py` to consume `legal_kg_v1` read-only.
- Etapa 3: implement seed resolver + prose fact context.
- B and C eval: re-run with quota; resume support recommended.
"""

    (RESULTS_DIR / "baseline_summary.md").write_text(summary)
    print(f"\n{RESULTS_DIR / 'baseline_summary.md'}")


if __name__ == "__main__":
    main()
