"""
Etapa 3a: rodar EntitySeedResolver em todas as 200 local queries e comparar
com o `seed_coverage_status` original (gerado pelo build_layer5.py).

Mede:
- accuracy do novo resolver (recovery por status)
- ganho contra o resolver v0 (graph_retriever._find_seeds)

Saídas:
    results/graphrag_comparison/seed_diagnostics.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.dataset import LegalKGLoader
from src.rag.entity_seed_resolver import EntitySeedResolver

RESULTS_DIR = config.PROJECT_ROOT / "results" / "graphrag_comparison"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    loader = LegalKGLoader()
    resolver = EntitySeedResolver(loader)
    print(f"Resolver catalog: {len(resolver._sorted_names)} unique names")

    # Run on all local queries (test + dev)
    all_local = (loader.queries["local"]["test"]
                 + loader.queries["local"]["dev"])
    print(f"\nEvaluating {len(all_local)} local queries...")

    rows = []
    confusion_v0_vs_new = defaultdict(int)
    new_status_dist = Counter()
    v0_status_dist = Counter()
    by_v0_status = defaultdict(lambda: defaultdict(int))

    for q in all_local:
        gold_id = f"{q['gold_answer_type']}:{q['gold_answer_entity'].lower().strip()}"
        # Try canonical via aliases
        canonical_via_alias = loader.lookup_canonical(q['gold_answer_entity'])
        gold_canonical = canonical_via_alias or gold_id

        seeds, diag = resolver.find_seeds(q["query"], gold_entity_id=gold_canonical)
        new_status = diag.seed_coverage_status
        v0_status = q.get("seed_coverage_status", "unknown")

        rows.append({
            "query_id": q["query_id"],
            "query": q["query"],
            "gold_entity_id_inferred": gold_canonical,
            "v0_status": v0_status,
            "new_status": new_status,
            "n_seeds_found": len(seeds),
            "seeds": seeds,
            "gold_in_seeds": diag.gold_in_seeds,
            "matched_spans": diag.matched_spans,
        })

        new_status_dist[new_status] += 1
        v0_status_dist[v0_status] += 1
        by_v0_status[v0_status][new_status] += 1
        confusion_v0_vs_new[(v0_status, new_status)] += 1

    # Resumo: mudou de v0 para new?
    n_recovered = 0
    n_lost = 0
    for (v0, new), count in confusion_v0_vs_new.items():
        if v0 != "ok" and new == "ok":
            n_recovered += count
        if v0 == "ok" and new != "ok":
            n_lost += count

    out = {
        "build_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_queries": len(all_local),
        "v0_status_distribution": dict(v0_status_dist),
        "new_status_distribution": dict(new_status_dist),
        "n_recovered_from_v0_to_new": n_recovered,
        "n_lost_from_v0_to_new": n_lost,
        "confusion_v0_vs_new": {
            f"{v0}__{new}": count
            for (v0, new), count in confusion_v0_vs_new.items()
        },
        "by_v0_status": {
            v0: dict(counts) for v0, counts in by_v0_status.items()
        },
        "rows": rows,
    }

    out_path = RESULTS_DIR / "seed_diagnostics.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))

    # Print summary
    print(f"\n=== Status distribution ===")
    print(f"v0  → {dict(v0_status_dist)}")
    print(f"new → {dict(new_status_dist)}")
    print(f"\nRecovered (v0 != ok, new = ok): {n_recovered}")
    print(f"Lost      (v0 = ok, new != ok): {n_lost}")
    print(f"\n=== Confusion matrix (rows=v0, cols=new) ===")
    statuses = ["ok", "miss_form", "miss_paraphrase", "absent", "unknown"]
    print(f"{'v0\\\\new':<20} " + " ".join(f"{s:>15}" for s in statuses))
    for v0 in statuses:
        row = f"{v0:<20} " + " ".join(
            f"{by_v0_status[v0].get(new, 0):>15}" for new in statuses
        )
        print(row)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
