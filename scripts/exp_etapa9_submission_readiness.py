"""Checa critérios de prontidão de submissão sobre uma pasta de resultados.

Aceita `--input-dir` para apontar para v3_final ou v4_submission.

Critérios:
- [hard] leakage residual = zero (ver `scripts/_audit_leakage.py`)
- [hard] summary final presente
- [hard] análise estatística final salva
- [hard] pairwise randomizado e length-controlled presentes
- [soft] validation sample (`validation_sample.jsonl`) presente
- [soft] strong_judge_validation.* presentes (Fase 6)
- [hard] reprodutibilidade aponta para a pasta atual
- [hard] todas as linhas têm `context_chunks[*].text` (v4 only) — necessário
  para Groundedness ser auditável

Saída: relatório textual + exit code 0 se todos os critérios `hard` passam.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.response_cleaner import clean_response

ROOT = Path(__file__).resolve().parent.parent
REPRO = ROOT / "data" / "releases" / "legal_kg_v1" / "REPRODUCIBILITY.md"


def check_no_leakage(target_dir: Path) -> tuple[bool, str]:
    PATTERNS = [
        "doc_name:", "Document:", "fusion_channels", "fusion_ranks",
        "JOBNAME:", "## Relevant entities", "## Relationships",
        "# Relevant entities", "# Relationships", "# Context:",
        "Source: prose_facts", "context: source",
        "Note: This response is generated based on",
        "Note: This response is in a formal",
        "The final response has not been repeated",
        "The query has not been generated",
        "Doc1.pdf:", "Doc2.pdf:", "Doc3.pdf:", "Doc4.pdf:",
    ]
    bad = []
    for fn in target_dir.glob("*.json"):
        if fn.name.startswith("_") or fn.name.startswith("statistical_"):
            continue
        try:
            data = json.loads(fn.read_text())
        except Exception:
            continue
        queue = [data]
        while queue:
            o = queue.pop()
            if isinstance(o, dict):
                for k, v in o.items():
                    if k == "response" and isinstance(v, str):
                        for p in PATTERNS:
                            if p in v:
                                bad.append((fn.name, p))
                                break
                    else:
                        queue.append(v)
            elif isinstance(o, list):
                queue.extend(o)
    if bad:
        return False, f"leakage found in {len(bad)} response(s) e.g. {bad[:3]}"
    return True, "zero residual leakage"


def check_file(path: Path, hard: bool) -> tuple[bool, str]:
    return path.exists(), f"{path.relative_to(ROOT)} {'present' if path.exists() else 'MISSING'}"


def check_repro_points_to(target_name: str) -> tuple[bool, str]:
    if not REPRO.exists():
        return False, "REPRODUCIBILITY.md missing"
    text = REPRO.read_text()
    if target_name not in text:
        return False, f"REPRODUCIBILITY.md does not reference {target_name}"
    return True, f"REPRODUCIBILITY.md references {target_name}"


def count_chunks_persisted(target_dir: Path) -> tuple[int, int]:
    """Returns (n_rows, n_rows_with_chunk_text) across retrieval-based systems.

    Skips D_global (GraphRAG community-summary map-reduce; doesn't retrieve
    chunks by design — it consults pre-computed community reports instead).
    """
    n_rows = 0
    n_with_text = 0
    for fn in target_dir.glob("*.json"):
        if fn.name.startswith("_") or fn.name.startswith("statistical_"):
            continue
        if fn.name.startswith("pairwise") or fn.name.startswith("global_pairwise"):
            continue
        try:
            data = json.loads(fn.read_text())
        except Exception:
            continue
        for k, v in data.items():
            if not (isinstance(v, dict) and "rows" in v):
                continue
            # D_global uses community summaries map-reduce → no chunks
            if k == "D_global":
                continue
            for r in v["rows"]:
                n_rows += 1
                cc = r.get("context_chunks") or []
                if cc and isinstance(cc, list) and cc[0].get("text"):
                    n_with_text += 1
    return n_rows, n_with_text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",
                        default="results/graphrag_comparison/v4_submission")
    parser.add_argument("--summary-name", default=None,
                        help="Name of the final summary file. Defaults to "
                             "experiment_summary_submission.md (v4) "
                             "or experiment_summary_final.md (v3).")
    args = parser.parse_args()

    target = (ROOT / args.input_dir).resolve() if not Path(args.input_dir).is_absolute() else Path(args.input_dir)
    if not target.exists():
        print(f"ERROR: {target} does not exist.")
        return 1
    target_name = target.name

    summary_name = args.summary_name or (
        "experiment_summary_submission.md" if "v4" in target_name
        else "experiment_summary_final.md"
    )

    print("=" * 70)
    print(f"{target_name} submission readiness check")
    print("=" * 70)

    checks: list[tuple[str, bool, str, bool]] = []

    ok, msg = check_no_leakage(target)
    checks.append(("residual leakage = 0", True, msg, ok))

    # Dev-split stats are downgraded to soft for v5_deterministic_rerun and
    # later: the pre-registered hypotheses live on the test split, dev is
    # just a sanity check and not always run for all configs.
    soft_dev_stats = "v5_deterministic_rerun" in target_name or "v6" in target_name.lower()

    for label, path in [
        (summary_name, target / summary_name),
        ("statistical_analysis_local_test.md", target / "statistical_analysis_local_test.md"),
        ("statistical_analysis_local_dev.md", target / "statistical_analysis_local_dev.md"),
        ("statistical_analysis_multihop_test.md", target / "statistical_analysis_multihop_test.md"),
        ("pairwise_test_v1_randomized.json", target / "pairwise_test_v1_randomized.json"),
        ("pairwise_test_v1_randomized_lc1500.json", target / "pairwise_test_v1_randomized_lc1500.json"),
        ("global_pairwise_report.md", target / "global_pairwise_report.md"),
        ("global_pairwise_report.json", target / "global_pairwise_report.json"),
        ("validation_sample.jsonl", target / "validation_sample.jsonl"),
        ("validation_sample.md", target / "validation_sample.md"),
        ("strong_judge_validation.md", target / "strong_judge_validation.md"),
        ("strong_judge_validation.json", target / "strong_judge_validation.json"),
        ("figures/fig3_local_results_test.png", target / "figures" / "fig3_local_results_test.png"),
    ]:
        ok, _msg = check_file(path, hard=True)
        soft_items = {"validation_sample.jsonl", "validation_sample.md",
                       "global_pairwise_report.md", "global_pairwise_report.json",
                       "strong_judge_validation.md", "strong_judge_validation.json"}
        if soft_dev_stats and label == "statistical_analysis_local_dev.md":
            soft_items.add(label)
        hard = label not in soft_items
        checks.append((label, hard, _msg, ok))

    ok, msg = check_repro_points_to(target_name)
    checks.append((f"REPRODUCIBILITY → {target_name}", True, msg, ok))

    n_rows, n_with_text = count_chunks_persisted(target)
    n_missing = n_rows - n_with_text
    pct = n_missing / max(n_rows, 1)
    msg = (f"{n_with_text}/{n_rows} rows have context_chunks[0].text "
           f"({n_missing} missing, {pct:.1%})")
    is_v4 = "v4" in target_name
    checks.append(("context_chunks[*].text persisted",
                    is_v4,  # hard for v4, soft for v3
                    msg, n_missing == 0))

    width = max(len(c[0]) for c in checks) + 2
    hard_failed = 0
    soft_failed = 0
    for label, hard, msg, passed in checks:
        sev = "HARD" if hard else "soft"
        flag = "OK " if passed else "FAIL"
        if not passed:
            if hard:
                hard_failed += 1
            else:
                soft_failed += 1
        print(f"  [{flag}] [{sev}] {label.ljust(width)} {msg}")

    print()
    print(f"Hard failures: {hard_failed} | Soft failures: {soft_failed}")
    print()
    if hard_failed == 0:
        print(f"✓ All hard criteria satisfied — {target_name} structure is ready.")
        if soft_failed:
            print("  (soft items remain — see informational notes above.)")
        return 0
    else:
        print("✗ Hard criteria failed. Fix above before submitting.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
