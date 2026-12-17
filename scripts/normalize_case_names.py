"""
Step 1 of case-law enrichment — offline Case-name normalizer + matchability re-estimate.

The KG's `Case` entity names carry extraction artifacts (`obergefell v. . hodges`,
truncation `kilbourn v. .`, lowercasing) and a sizeable minority are reporter citations
(`139 s. ct. 2449 (2019)`) or OLC opinions (`20 op. o.l.c. 389`). This cleans each name,
splits parties / extracts citations, classifies resolvability, and emits a per-case query
for the CourtListener resolver (step 2). It also re-estimates the *confident* match rate
after cleanup. Offline, read-only inputs.

Output:
  data/processed/caselaw_enrich/normalized_cases.jsonl  — one record per Case entity
  data/processed/caselaw_enrich/normalize_report.md

Usage:
    python scripts/normalize_case_names.py
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
V3 = PROJECT_ROOT / "data" / "releases" / "legal_kg_v3"
OUT = PROJECT_ROOT / "data" / "processed" / "caselaw_enrich"

# common US reporters (modern + nominative) seen in the corpus
REPORTERS = (r"u\.?\s?s\.?|s\.?\s?ct\.?|l\.?\s?ed\.?(?:\s?2d)?|f\.?\s?(?:2d|3d|4th|supp\.?(?:\s?2d)?)?|"
             r"n\.?e\.?(?:\s?2d)?|n\.?w\.?(?:\s?2d)?|s\.?e\.?(?:\s?2d)?|s\.?w\.?(?:\s?2d)?|"
             r"p\.?(?:\s?2d|\s?3d)?|a\.?(?:\s?2d|\s?3d)?|so\.?(?:\s?2d|\s?3d)?|"
             r"dall\.?|cranch|wheat\.?|pet\.?|how\.?|black|wall\.?|"
             r"johnson|day|holmes|bond|thompson|op\.?\s?o\.?l\.?c\.?")
CITE_RE = re.compile(rf"(?i)\b(none|\d+)\s+({REPORTERS})\s+(\d+)")
YEAR_RE = re.compile(r"\b(1[789]\d\d|20[0-2]\d)\b")
VS_RE = re.compile(r"(?i)\s+vs?\.?\s*\.?\s*")        # " v. " / " v " / " v. . " / " vs. "
OLC_RE = re.compile(r"(?i)o\.?\s?l\.?\s?c\.?")


def clean(raw: str) -> str:
    s = re.sub(r"\s+", " ", (raw or "").strip())
    s = VS_RE.sub(" v. ", s)                          # normalize the versus separator
    s = re.sub(r"\s+([,.;])", r"\1", s)               # drop space before punctuation
    s = re.sub(r"\s+", " ", s).strip().strip(",;")
    return s


def classify(raw: str) -> dict:
    cleaned = clean(raw)
    low = cleaned.lower()
    cite = CITE_RE.search(cleaned)
    year = YEAR_RE.search(cleaned)
    rec = {"raw": raw, "cleaned": cleaned, "plaintiff": None, "defendant": None,
           "citation": None, "year": int(year.group(1)) if year else None}

    if OLC_RE.search(low) and " v. " not in low:
        rec["category"] = "non_case"        # Office of Legal Counsel opinion
    elif " v. " in f" {low} ":
        # adversarial — split on the (normalized) versus token
        parts = re.split(r"(?i)\bv\.\s*", cleaned, maxsplit=1)
        p = parts[0].strip(" .,") if parts else ""
        d = parts[1].strip(" .,") if len(parts) > 1 else ""
        rec["plaintiff"], rec["defendant"] = p or None, d or None
        rec["category"] = "name_complete" if (p and d) else "name_incomplete"
    elif cite:
        rec["citation"] = f"{cite.group(1)} {cite.group(2)} {cite.group(3)}".replace("none ", "")
        rec["category"] = "citation"
    else:
        rec["category"] = "unknown"

    # best query for the resolver, and confident-resolvable flag
    if rec["category"] == "name_complete":
        rec["query"], rec["query_kind"] = f"{rec['plaintiff']} v. {rec['defendant']}", "name"
    elif rec["category"] == "citation":
        rec["query"], rec["query_kind"] = rec["citation"], "citation"
    elif rec["category"] == "name_incomplete" and cite:
        rec["query"], rec["query_kind"] = rec["citation"], "citation"
    else:
        rec["query"], rec["query_kind"] = None, None
    rec["resolvable"] = rec["query"] is not None
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nodes = [json.loads(l) for l in open(V3 / "layer3_enriched" / "nodes_enriched.jsonl") if l.strip()]
    cases = [n for n in nodes if n.get("type") == "Case"]

    cats = Counter(); kinds = Counter(); n_resolv = 0
    recs = []
    samp = {"name_complete": [], "name_incomplete": [], "citation": [], "non_case": [], "unknown": []}
    for n in cases:
        r = classify(n.get("name", ""))
        r["node_id"] = n["node_id"]
        cats[r["category"]] += 1
        if r["resolvable"]:
            n_resolv += 1; kinds[r["query_kind"]] += 1
        if len(samp[r["category"]]) < 8:
            samp[r["category"]].append(f'{r["raw"]!r} -> {r["query"]!r}')
        recs.append(r)

    with open(OUT / "normalized_cases.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    N = len(cases)
    rep = ["# Case-name normalization & matchability re-estimate", "",
           f"{N} `Case` entities. After cleanup, **{n_resolv} ({n_resolv/N:.0%}) are confidently "
           f"resolvable** (complete name or reporter citation) for a CourtListener join.", "",
           "| category | n | share |", "|---|--:|--:|"]
    for c in ["name_complete", "citation", "name_incomplete", "non_case", "unknown"]:
        rep.append(f"| {c} | {cats.get(c,0)} | {cats.get(c,0)/N:.0%} |")
    rep += ["", f"Resolver query kinds: {dict(kinds)} "
            f"(name-search vs citation-lookup — CourtListener supports both).",
            f"Cases with a parsed year: {sum(1 for r in recs if r['year'])} "
            f"({sum(1 for r in recs if r['year'])/N:.0%}).", ""]
    for c in ["name_complete", "citation", "name_incomplete", "non_case", "unknown"]:
        rep += [f"### {c} (sample)"] + [f"- {s}" for s in samp[c]] + [""]
    delta = "improves on" if n_resolv / N > 0.79 else "refines"
    rep += [f"**Verdict:** {n_resolv/N:.0%} confidently resolvable after cleanup — this {delta} "
            "the raw 79% case-named estimate; `name_incomplete`/`unknown` are the lossy tail "
            "(truncated parties, non-case OLC items). Proceed to the CourtListener resolver "
            "(`scripts/courtlistener_enrich.py`) using the emitted per-case `query`/`query_kind`."]
    (OUT / "normalize_report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
