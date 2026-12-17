"""Audita leakage residual aplicando o response_cleaner aos `response` dos JSONs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.rag.response_cleaner import clean_response

PATTERNS = [
    # Original prompt-template leaks
    "<|end_of_text|>",
    "<|eot_id|>",
    "Final response:",
    "Example Question:",
    "Example Answer:",
    # Retrieval/fusion debug telemetry
    "doc_name:",
    "Document:",
    "fusion_channels",
    "fusion_ranks",
    "JOBNAME:",
    # KG/prose_facts metadata
    "## Relevant entities",
    "## Relationships",
    "# Relevant entities",
    "# Relationships",
    "# Context:",
    "Source: prose_facts",
    "context: source",
    "n_facts:",
    "edge_ids: [",
    "seeds: [",
    # Repeated `DocN.pdf:` blocks
    "Doc1.pdf:",
    "Doc2.pdf:",
    "Doc3.pdf:",
    "Doc4.pdf:",
    "Doc5.pdf:",
    "Doc6.pdf:",
    "Doc7.pdf:",
    "Doc8.pdf:",
    # v3 → v4: meta-instruction tails
    "Note: This response is generated based on",
    "Note: This response is in a formal",
    "The final response has not been repeated",
    "The query has not been generated",
]


def audit(path: Path) -> tuple[int, dict, dict]:
    with open(path) as f:
        data = json.load(f)
    before = {p: 0 for p in PATTERNS}
    after = {p: 0 for p in PATTERNS}
    n_resp = 0
    queue: list = [data]
    while queue:
        o = queue.pop()
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "response" and isinstance(v, str):
                    n_resp += 1
                    for p in PATTERNS:
                        if p in v:
                            before[p] += 1
                    cleaned, _ = clean_response(v)
                    for p in PATTERNS:
                        if p in cleaned:
                            after[p] += 1
                else:
                    queue.append(v)
        elif isinstance(o, list):
            queue.extend(o)
    return n_resp, before, after


def main() -> int:
    files = [
        "results/graphrag_comparison/v2_clean/local_test_v1.json",
        "results/graphrag_comparison/v2_clean/multihop_test_v1.json",
        "results/graphrag_comparison/v2_clean/global_test_v1.json",
        "results/graphrag_comparison/v2_clean/local_dev_v1.json",
        "results/graphrag_comparison/v2_clean/multihop_dev_v1.json",
    ]
    if len(sys.argv) > 1:
        files = sys.argv[1:]

    rc = 0
    for fn in files:
        path = Path(fn)
        if not path.exists():
            print(f"SKIP {fn}")
            continue
        n_resp, before, after = audit(path)
        print(f"\n=== {fn} (n_resp={n_resp}) ===")
        any_before = any(before.values())
        any_after = any(after.values())
        for p in PATTERNS:
            if before[p] or after[p]:
                marker = " ✗" if after[p] else ""
                print(f"  {p}: before={before[p]} -> after={after[p]}{marker}")
        if not any_before:
            print("  (no patterns observed)")
        if any_after:
            rc = 1
    print()
    print("RESULT: zero residual leakage" if rc == 0 else "RESULT: leakage REMAINS")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
