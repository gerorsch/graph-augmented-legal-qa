"""
Etapa 5: calibrar QueryRouter no dev split + congelar regras + reportar
matriz de confusão no test split.

Saídas:
    results/graphrag_comparison/router_dev_calibration.json
    results/graphrag_comparison/router_test_confusion_matrix.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.dataset import LegalKGLoader
from src.rag.query_router import QueryRouter

RESULTS_DIR = config.PROJECT_ROOT / "results" / "graphrag_comparison"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    loader = LegalKGLoader()
    router = QueryRouter()

    # --- DEV calibration ---
    dev = router.calibrate(loader, split="dev")
    dev["build_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    (RESULTS_DIR / "router_dev_calibration.json").write_text(
        json.dumps(dev, indent=2, ensure_ascii=False)
    )

    print(f"=== Dev calibration ===")
    print(f"  n_total: {dev['n_total']}")
    print(f"  accuracy_macro: {dev['accuracy_macro']:.3f}")
    print(f"  per-class accuracy:")
    for cls, stats in dev["per_class"].items():
        print(f"    {cls:<12}: {stats['accuracy']:.3f} ({stats['correct']}/{stats['n']})")
    print(f"  confusion (dev):")
    for k, v in sorted(dev["confusion_matrix"].items()):
        print(f"    {k}: {v}")

    print(f"\n  Misclassifications ({len(dev['misclassifications'])} total):")
    for m in dev["misclassifications"][:5]:
        print(f"    [{m['true']}→{m['pred']}] {m['query'][:100]}")

    # --- TEST evaluation (regras congeladas) ---
    test = router.calibrate(loader, split="test")
    test["build_timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    test["frozen_after_dev"] = True
    (RESULTS_DIR / "router_test_confusion_matrix.json").write_text(
        json.dumps(test, indent=2, ensure_ascii=False)
    )

    print(f"\n=== Test evaluation (rules frozen) ===")
    print(f"  n_total: {test['n_total']}")
    print(f"  accuracy_macro: {test['accuracy_macro']:.3f}")
    for cls, stats in test["per_class"].items():
        print(f"    {cls:<12}: {stats['accuracy']:.3f} ({stats['correct']}/{stats['n']})")


if __name__ == "__main__":
    main()
