"""
Fully-offline case resolution against CourtListener bulk data (NO API → no throttling).

Resolves the KG's Case entities to CourtListener cluster IDs + FULL opinion IDs + decision
dates, entirely from local bulk files, then writes the resolved.jsonl the bulk citation
join (`courtlistener_enrich.py --from-bulk`) consumes.

Three stages (all stream the .bz2 — never store decompressed):
  1. citations  (127 MB) : citation-form cases → cluster_id by exact (vol,reporter,page) match
  2. clusters   (2.4 GB) : name-form cases → cluster_id by normalized case-name match
                           (disambiguate same-name clusters by highest citation_count / year)
  3. opinions   (54 GB)  : cluster_id → ALL its opinion_ids  (the opinion↔cluster bridge;
                           gives FULL citation coverage, fixing the API's one-opinion limit)

Download the bulk files first (resumable):
  B=https://com-courtlistener-storage.s3-us-west-2.amazonaws.com/bulk-data
  curl -L -C - -o data/external/courtlistener/citations-2026-03-31.csv.bz2        $B/citations-2026-03-31.csv.bz2
  curl -L -C - -o data/external/courtlistener/opinion-clusters-2026-03-31.csv.bz2 $B/opinion-clusters-2026-03-31.csv.bz2
  curl -L -C - -o data/external/courtlistener/opinions-2026-03-31.csv.bz2         $B/opinions-2026-03-31.csv.bz2   # 54 GB

Usage:
  python scripts/caselaw_bulk_resolve.py --skip-opinions     # stages 1-2: cluster resolution rate (fast)
  python scripts/caselaw_bulk_resolve.py                     # all 3 stages → resolved.jsonl
"""
from __future__ import annotations

import argparse
import bz2
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.normalize_case_names import clean  # noqa: E402

ENR = PROJECT_ROOT / "data" / "processed" / "caselaw_enrich"
EXT = PROJECT_ROOT / "data" / "external" / "courtlistener"
csv.field_size_limit(1_000_000_000)         # opinions have huge plain_text/html fields


_KEEP = frozenset("abcdefghijklmnopqrstuvwxyz0123456789 ")
_ALNUM = frozenset("abcdefghijklmnopqrstuvwxyz0123456789")


def name_key(s):
    """Fast normalized key for case-name matching (both sides normalized identically).
    Single pass — no per-row regex (matters at ~10M cluster rows)."""
    s = s.lower().replace(" v. ", " v ").replace(" vs ", " v ").replace(" v.", " v ")
    return " ".join("".join(c if c in _KEEP else " " for c in s).split())


def cite_key(vol, reporter, page):
    return (vol.strip(), "".join(c for c in reporter.lower() if c in _ALNUM), page.strip())


def rows(path):
    # CourtListener bulk CSVs use backslash-escaped quotes (\") inside fields, NOT the
    # CSV-default doubled-quote ("") — without this, multi-line text fields (plain_text,
    # syllabus) shred records into millions of fragments and column indices break.
    with bz2.open(path, "rt", newline="") as f:
        yield from csv.reader(f, escapechar="\\", doublequote=False)


def stage1_citations(cases, path):
    """citation-form cases → cluster_id via the citations (search_citation) bulk file."""
    target = {}
    for c in cases:
        if c.get("query_kind") == "citation":
            m = re.match(r"\s*(\d+)\s+(.+?)\s+(\d+)\s*$", c["query"])
            if m:
                target[cite_key(*m.groups())] = c["node_id"]
    if not target:
        return {}
    print(f"[1] citations: matching {len(target)} citation queries…", flush=True)
    out = {}
    it = rows(path); header = next(it)
    iv, ir, ip, ic = (header.index(x) for x in ("volume", "reporter", "page", "cluster_id"))
    for n, r in enumerate(it, 1):
        if n % 5_000_000 == 0:
            print(f"    …scanned {n:,} citation rows, resolved {len(out)}", flush=True)
        if len(r) <= ic:
            continue
        nid = target.get(cite_key(r[iv], r[ir], r[ip]))
        if nid:
            out[nid] = {"cluster_id": r[ic], "confidence": "citation-exact"}
    print(f"    resolved {len(out)}/{len(target)} citation cases", flush=True)
    return out


def stage2_clusters(cases, path, already):
    """name-form cases → cluster_id via opinion-clusters; disambiguate by citation_count."""
    target = defaultdict(list)                  # name_key -> [(node_id, year)]
    for c in cases:
        if c.get("query_kind") == "name" and c["node_id"] not in already:
            target[name_key(c["query"])].append((c["node_id"], c.get("year")))
    if not target:
        return {}
    print(f"[2] clusters: matching {len(target)} name queries (streaming 2.4 GB)…", flush=True)
    best = {}                                   # node_id -> (cluster_id, date_filed, cit_count)
    it = rows(path); header = next(it)
    inm, idt, icc, iid = (header.index(x) for x in
                          ("case_name", "date_filed", "citation_count", "id"))
    seen = 0
    for r in it:
        seen += 1
        if seen % 2_000_000 == 0:
            print(f"    …scanned {seen:,} clusters", flush=True)
        if len(r) <= max(inm, idt, icc, iid):
            continue
        hits = target.get(name_key(r[inm]))
        if not hits:
            continue
        try:
            cc = int(r[icc] or 0)
        except ValueError:
            cc = 0
        yr = (r[idt][:4] if r[idt] else None)
        for nid, qyear in hits:
            # prefer the most-cited cluster; if our case has a year, prefer a year match
            cur = best.get(nid)
            score = cc + (10_000 if (qyear and yr and str(qyear) == yr) else 0)
            if cur is None or score > cur[3]:
                best[nid] = (r[iid], r[idt], cc, score)
    out = {nid: {"cluster_id": cid, "date_filed": dt, "confidence": "name-match"}
           for nid, (cid, dt, cc, sc) in best.items()}
    print(f"    resolved {len(out)}/{len(target)} name cases", flush=True)
    return out


def stage3_opinions(cluster2node, path):
    """cluster_id → ALL opinion_ids by streaming the 54 GB opinions file."""
    wanted = set(cluster2node)
    print(f"[3] opinions: scanning 54 GB for opinion ids of {len(wanted)} clusters…", flush=True)
    cl2ops = defaultdict(list)
    it = rows(path); header = next(it)
    iid, icl = header.index("id"), header.index("cluster_id")
    seen = found = 0
    for r in it:
        seen += 1
        if seen % 2_000_000 == 0:
            print(f"    …scanned {seen:,} opinions, matched {found}", flush=True)
        if len(r) <= max(iid, icl):
            continue
        if r[icl] in wanted:
            cl2ops[r[icl]].append(r[iid]); found += 1
    print(f"    found {found} opinions across {len(cl2ops)} clusters", flush=True)
    return cl2ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--citations", default=str(EXT / "citations-2026-03-31.csv.bz2"))
    ap.add_argument("--clusters", default=str(EXT / "opinion-clusters-2026-03-31.csv.bz2"))
    ap.add_argument("--opinions", default=str(EXT / "opinions-2026-03-31.csv.bz2"))
    ap.add_argument("--skip-opinions", action="store_true",
                    help="run only stages 1-2 (cluster resolution rate) — skip the 54 GB scan")
    ap.add_argument("--reuse-clusters", action="store_true",
                    help="skip stages 1-2; load cached bulk_resolved_clusters.jsonl, run only stage 3")
    args = ap.parse_args()
    cases = [json.loads(l) for l in open(ENR / "normalized_cases.jsonl") if l.strip()]
    resolvable = [c for c in cases if c.get("resolvable")]
    cache_f = ENR / "bulk_resolved_clusters.jsonl"

    if args.reuse_clusters and cache_f.exists():
        resolved = {}
        for l in open(cache_f):
            d = json.loads(l); resolved[d.pop("node_id")] = d
        print(f"[reuse] loaded {len(resolved)} resolved clusters from cache", flush=True)
    else:
        resolved = {}
        if Path(args.citations).exists():
            resolved.update(stage1_citations(resolvable, args.citations))
        else:
            print(f"[1] SKIP — {args.citations} not found", flush=True)
        if Path(args.clusters).exists():
            resolved.update(stage2_clusters(resolvable, args.clusters, set(resolved)))
        else:
            print(f"[2] SKIP — {args.clusters} not found (download opinion-clusters)", flush=True)
        node_meta = {c["node_id"]: c for c in resolvable}
        for nid, r in resolved.items():
            r["query"] = node_meta[nid]["query"]; r["query_kind"] = node_meta[nid]["query_kind"]
        cache_f.write_text("".join(json.dumps({"node_id": k, **v}) + "\n"
                                   for k, v in resolved.items()))
        rate = len(resolved) / max(len(resolvable), 1)
        print(f"\nCLUSTER RESOLUTION: {len(resolved)}/{len(resolvable)} ({rate:.0%}) "
              f"→ bulk_resolved_clusters.jsonl", flush=True)

    if args.skip_opinions:
        print("Stopping before the 54 GB opinions scan (--skip-opinions). "
              "Re-run without it to add opinion ids and write resolved.jsonl.", flush=True)
        return

    cluster2node = defaultdict(list)
    for nid, r in resolved.items():
        cluster2node[r["cluster_id"]].append(nid)
    if not Path(args.opinions).exists():
        sys.exit(f"[3] {args.opinions} not found — download the 54 GB opinions file first.")
    cl2ops = stage3_opinions(cluster2node, args.opinions)

    with open(ENR / "resolved.jsonl", "w") as f:
        for nid, r in resolved.items():
            f.write(json.dumps({"node_id": nid, "cluster_id": r["cluster_id"],
                                "opinion_ids": cl2ops.get(r["cluster_id"], []),
                                "date_filed": r.get("date_filed"),
                                "confidence": r["confidence"], "provenance": "bulk",
                                "query": r["query"], "query_kind": r["query_kind"]}) + "\n")
    n_ops = sum(len(cl2ops.get(r["cluster_id"], [])) for r in resolved.values())
    print(f"\nWROTE resolved.jsonl: {len(resolved)} cases, {n_ops} opinion ids (full coverage). "
          "Next: courtlistener_enrich.py --from-bulk", flush=True)


if __name__ == "__main__":
    main()
