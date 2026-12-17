"""
Step 2 of case-law enrichment — resolve Case entities to CourtListener and harvest the
REAL citation graph (the `CITES` backbone the KG is missing).

NETWORK-DEPENDENT. Reads scripts/normalize_case_names.py output, resolves each resolvable
Case to a CourtListener opinion cluster (exact citation-lookup where a reporter cite
exists, else name search), records court + decision date, then extracts CITES edges
*among our resolved cases* (the internal citation subgraph that densifies the KG).

Resumable: every resolution is cached to disk; re-runs skip done work. Rate-limited and
auth via env var so it is safe to run against the live API.

Setup:
    export COURTLISTENER_TOKEN=...        # free token: https://www.courtlistener.com/help/api/
Run:
    python scripts/courtlistener_enrich.py --limit 50      # smoke test on 50 cases
    python scripts/courtlistener_enrich.py                 # full resolve + citation harvest
    python scripts/courtlistener_enrich.py --dry-run       # validate pipeline, no network

Outputs (data/processed/caselaw_enrich/):
    resolution_cache/<node_id>.json   — per-case raw resolution (resumable)
    resolved.jsonl                    — node_id → cluster_id, court, date_filed, confidence
    cites_edges.jsonl                 — new CITES edges between resolved Case entities
    enrich_report.md                  — resolution rate + citation-graph density gained
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
OUT = PROJECT_ROOT / "data" / "processed" / "caselaw_enrich"
CACHE = OUT / "resolution_cache"
API = "https://www.courtlistener.com/api/rest/v4"
NORMALIZED = OUT / "normalized_cases.jsonl"


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


# Canonical reporter casing — the citation-lookup endpoint (eyecite) is case-sensitive.
REPORTER_CANON = {
    "u.s.": "U.S.", "u. s.": "U.S.", "s. ct.": "S. Ct.", "s.ct.": "S. Ct.",
    "l. ed.": "L. Ed.", "l. ed. 2d": "L. Ed. 2d", "f.": "F.", "f. 2d": "F.2d",
    "f.2d": "F.2d", "f. 3d": "F.3d", "f.3d": "F.3d", "f. supp.": "F. Supp.",
    "f. supp. 2d": "F. Supp. 2d", "dall.": "Dall.", "cranch": "Cranch",
    "wheat.": "Wheat.", "pet.": "Pet.", "how.": "How.", "wall.": "Wall.", "black": "Black",
}


def canon_cite(text):
    """Re-case `<vol> <reporter> <page>` to a form eyecite recognizes."""
    import re
    m = re.match(r"(?i)\s*(\d+)\s+(.+?)\s+(\d+)\s*$", text)
    if not m:
        return text
    vol, rep, page = m.groups()
    return f"{vol} {REPORTER_CANON.get(rep.lower().strip(), rep.title())} {page}"


def load_env():
    """Populate COURTLISTENER_TOKEN from .env if not already in the environment.
    Uses python-dotenv when available, else a minimal KEY=VALUE parser (no dependency)."""
    if os.environ.get("COURTLISTENER_TOKEN"):
        return
    envf = PROJECT_ROOT / ".env"
    if not envf.exists():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(envf); return
    except Exception:
        pass
    for line in envf.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def make_session(token):
    import requests
    s = requests.Session()
    if token:
        s.headers["Authorization"] = f"Token {token}"
    s.headers["User-Agent"] = "legal-graph-rag/research (academic KG enrichment)"
    return s


class RateLimited(Exception):
    """Raised when the server's Retry-After exceeds our max_backoff — skip & retry later."""
    def __init__(self, wait):
        self.wait = wait
        super().__init__(f"Retry-After {wait}s exceeds max_backoff")


class Resolver:
    """Wraps the two CourtListener resolution paths. Each public method returns a dict
    {cluster_id, opinion_ids, case_name, court, date_filed, confidence} or None."""
    def __init__(self, session, sleep=0.6, max_backoff=180):
        self.s = session
        self.sleep = sleep
        self.max_backoff = max_backoff           # don't sleep longer than this on a 429

    def _request(self, method, path, **kw):
        url = path if path.startswith("http") else f"{API}/{path}"
        for attempt in range(6):
            r = self.s.request(method, url, timeout=30, **kw)
            if r.status_code == 429:                 # respect Retry-After, else exp. backoff
                wait = int(r.headers.get("Retry-After", 0)) or min(120, 5 * 2 ** attempt)
                if wait > self.max_backoff:          # huge cooldown → bail, retry on next run
                    raise RateLimited(wait)
                print(f"    429 — backing off {wait}s", flush=True)
                time.sleep(wait); continue
            time.sleep(self.sleep)                   # be polite between successful calls
            r.raise_for_status()
            return r.json()
        r.raise_for_status()

    def _get(self, path, **params):
        return self._request("GET", path, params=params)

    def _post(self, path, payload):
        return self._request("POST", path, json=payload)

    @staticmethod
    def _pack(obj, confidence):
        # capture opinion ids — the bulk citation-map is keyed by OPINION, not cluster.
        # v4 search results nest sub-opinions under 'opinions'; citation-lookup clusters
        # use 'sub_opinions' (which may be URLs ending in the opinion id).
        op_ids = []
        for o in (obj.get("opinions") or obj.get("sub_opinions") or []):
            oid = o.get("id") if isinstance(o, dict) else str(o).rstrip("/").split("/")[-1]
            if oid:
                op_ids.append(str(oid))
        return {"cluster_id": obj.get("cluster_id") or obj.get("id"),
                "opinion_ids": op_ids,
                "case_name": obj.get("case_name") or obj.get("caseName"),
                "court": obj.get("court") or obj.get("court_id"),
                "date_filed": obj.get("date_filed") or obj.get("dateFiled"),
                "confidence": confidence}

    def by_citation(self, cite_text):
        """Exact resolution via the citation-lookup endpoint (unambiguous)."""
        data = self._post("citation-lookup/", {"text": canon_cite(cite_text)})
        for item in (data if isinstance(data, list) else data.get("citations", [])):
            clusters = item.get("clusters") or []
            if clusters:
                return self._pack(clusters[0], "high")
        return None

    def by_name(self, query, year=None):
        """Name search; disambiguate by year when available, else take the top hit."""
        params = {"type": "o", "q": query}
        if year:
            params["filed_after"] = f"{year-1}-01-01"; params["filed_before"] = f"{year+1}-12-31"
        data = self._get("search/", **params)
        results = data.get("results", [])
        if not results:
            return None
        conf = "medium" if (len(results) == 1 or year) else "low"
        return self._pack(results[0], conf)

    def cited_clusters(self, cluster_id):
        """Cluster ids this opinion cites (the outgoing citation edges)."""
        data = self._get("clusters/" + str(cluster_id) + "/")
        cited = set()
        # v4: sub-opinions carry `opinions_cited`; resolve each cited opinion → its cluster
        for op_url in data.get("sub_opinions", []):
            op = self._get_url(op_url)
            for c in op.get("opinions_cited", []):
                cl = (self._get_url(c).get("cluster") if isinstance(c, str) else None)
                if cl:
                    cited.add(str(cl).rstrip("/").split("/")[-1])
        return cited

    def _get_url(self, url):
        return self._request("GET", url)


def resolve_all(cases, resolver, limit=None, dry_run=False, no_citation_lookup=False):
    CACHE.mkdir(parents=True, exist_ok=True)
    resolved = {}
    todo = [c for c in cases if c.get("resolvable")]
    if limit:
        todo = todo[:limit]
    consec_throttle = 0
    for i, c in enumerate(todo):
        cache_f = CACHE / f"{c['node_id']}.json"
        if cache_f.exists():
            rec = json.loads(cache_f.read_text())
            if "opinion_ids" in rec:                 # current-format cache → reuse
                resolved[c["node_id"]] = rec; continue
            # else: stale pre-opinion-id cache → fall through and re-resolve
        if dry_run:
            continue
        try:
            # citation-lookup is the most throttled endpoint; --no-citation-lookup routes
            # citation-form cases through the (more generous) search endpoint instead.
            use_search = no_citation_lookup or c["query_kind"] != "citation"
            res = (resolver.by_name(c["query"], c.get("year")) if use_search
                   else resolver.by_citation(c["query"]))
            consec_throttle = 0
        except RateLimited as e:
            consec_throttle += 1
            print(f"    rate-limited (Retry-After {e.wait}s) — skip {c['node_id']} this run "
                  f"({consec_throttle} in a row)", flush=True)
            if consec_throttle >= 5:
                print(f"\n  STOPPING: {consec_throttle} consecutive hard rate-limits. "
                      f"{len(resolved)} resolved/cached so far. The cooldown is server-side; "
                      f"re-run later to resume from the cache.", flush=True)
                break
            continue
        except Exception as e:                       # noqa: BLE001
            print(f"    error {c['node_id']}: {repr(e)[:80]}", flush=True)
            continue
        # cache ONLY successful resolutions → errors/skips retry on the next run
        if res and res.get("cluster_id"):
            res["query"] = c["query"]; res["query_kind"] = c["query_kind"]
            cache_f.write_text(json.dumps(res)); resolved[c["node_id"]] = res
        if (i + 1) % 25 == 0:
            print(f"  resolved {len(resolved)}/{i+1} attempted", flush=True)
    return resolved


def from_bulk(bulk_path, resolved):
    """Join the CourtListener citation-map (opinion→opinion) against our resolved opinion
    ids → CITES edges among our Case entities. Streams the .bz2 (no full decompress)."""
    import bz2
    import csv
    op2node = {}
    n_with_ops = 0
    for r in resolved:
        ops = r.get("opinion_ids") or []
        n_with_ops += bool(ops)
        for oid in ops:
            op2node[str(oid)] = r["node_id"]
    opener = bz2.open if str(bulk_path).endswith(".bz2") else open
    edges, seen, scanned = [], set(), 0
    with opener(bulk_path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        cit = next((c for c in cols if "citing" in c.lower()), None)
        ced = next((c for c in cols if "cited" in c.lower()), None)
        if not (cit and ced):
            raise SystemExit(f"citing/cited columns not found in citation-map header: {cols}")
        for row in reader:
            scanned += 1
            s = op2node.get((row.get(cit) or "").strip())
            t = op2node.get((row.get(ced) or "").strip())
            if s and t and s != t and (s, t) not in seen:
                seen.add((s, t))
                edges.append({"source": s, "target": t, "relation": "CITES",
                              "provenance": "courtlistener_bulk"})
    return edges, {"resolved": len(resolved), "with_opinion_ids": n_with_ops,
                   "distinct_opinion_ids": len(op2node), "rows_scanned": scanned}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-bulk", default=None, metavar="CITATION_MAP.csv.bz2",
                    help="offline citation-graph join: read this CourtListener citation-map "
                         "bulk file and emit CITES edges among already-resolved cases (no API)")
    ap.add_argument("--limit", type=int, default=None, help="resolve only the first N (smoke test)")
    ap.add_argument("--dry-run", action="store_true", help="no network; validate pipeline on cache")
    ap.add_argument("--resolve-only", action="store_true",
                    help="resolve cases to clusters but SKIP the call-heavy citation harvest "
                         "(do the citation graph via bulk data instead — recommended)")
    ap.add_argument("--sleep", type=float, default=1.5, help="seconds between API calls")
    ap.add_argument("--max-backoff", type=float, default=180,
                    help="skip a case (retry next run) if the server asks to wait longer than this")
    ap.add_argument("--no-citation-lookup", action="store_true",
                    help="route citation-form cases through the search endpoint (avoids the "
                         "aggressively-throttled citation-lookup endpoint) — recommended")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    # ---- offline citation-graph join (no API) ----
    if args.from_bulk:
        resolved_f = OUT / "resolved.jsonl"
        if not resolved_f.exists():
            sys.exit("No resolved.jsonl yet — run the resolution pass first "
                     "(python scripts/courtlistener_enrich.py --resolve-only).")
        resolved = load_jsonl(resolved_f)
        print(f"[bulk] joining {Path(args.from_bulk).name} against {len(resolved)} resolved "
              "cases (streaming, no API)…", flush=True)
        edges, stats = from_bulk(args.from_bulk, resolved)
        with open(OUT / "cites_edges.jsonl", "w") as f:
            for e in edges:
                f.write(json.dumps(e) + "\n")
        deg = defaultdict(int)
        for e in edges:
            deg[e["source"]] += 1; deg[e["target"]] += 1
        rep = ["# CITES edges from CourtListener bulk citation-map", "",
               f"Resolved cases: {stats['resolved']} ({stats['with_opinion_ids']} with opinion "
               f"ids → {stats['distinct_opinion_ids']} opinions); citation-map rows scanned: "
               f"{stats['rows_scanned']:,}.", "",
               f"**New CITES edges among our cases: {len(edges)}** over {len(deg)} cases "
               f"(avg case↔case degree {round(sum(deg.values())/max(len(deg),1),2)}).", "",
               "Compare to the KG's current internal case↔case graph: 104 edges over 180 cases.",
               "Next: merge `cites_edges.jsonl` into the entity graph and re-run "
               "`scripts/neurosym_readiness.py` + the GNN experiments on the densified graph."]
        (OUT / "bulk_cites_report.md").write_text("\n".join(rep) + "\n")
        print("\n".join(rep))
        return

    if not NORMALIZED.exists():
        sys.exit("Run scripts/normalize_case_names.py first.")
    cases = load_jsonl(NORMALIZED)

    load_env()
    token = os.environ.get("COURTLISTENER_TOKEN")
    if not args.dry_run and not token:
        print("WARN: COURTLISTENER_TOKEN not set — unauthenticated calls are heavily "
              "rate-limited. Proceeding anyway.", flush=True)
    resolver = (None if args.dry_run else
                Resolver(make_session(token), sleep=args.sleep, max_backoff=args.max_backoff))

    print("[1/3] resolving cases…", flush=True)
    resolved = resolve_all(cases, resolver, limit=args.limit, dry_run=args.dry_run,
                           no_citation_lookup=args.no_citation_lookup)
    ok = {k: v for k, v in resolved.items() if v.get("cluster_id")}
    cluster_to_node = {str(v["cluster_id"]): k for k, v in ok.items()}
    with open(OUT / "resolved.jsonl", "w") as f:
        for nid, v in ok.items():
            f.write(json.dumps({"node_id": nid, **v}) + "\n")

    print("[2/3] harvesting CITES edges among resolved cases…", flush=True)
    cites = []
    if args.resolve_only:
        print("      (--resolve-only: skipping per-case citation harvest; "
              "use bulk citation data instead)", flush=True)
    if not args.dry_run and not args.resolve_only:
        for nid, v in ok.items():
            try:
                for cl in resolver.cited_clusters(v["cluster_id"]):
                    if cl in cluster_to_node and cluster_to_node[cl] != nid:
                        cites.append({"source": nid, "target": cluster_to_node[cl],
                                      "relation": "CITES", "provenance": "courtlistener",
                                      "src_cluster": str(v["cluster_id"]), "tgt_cluster": cl})
            except Exception as e:                   # noqa: BLE001
                print(f"  cites fetch failed for {nid}: {e}", flush=True)
        seen = set(); uniq = []
        for e in cites:
            key = (e["source"], e["target"])
            if key not in seen:
                seen.add(key); uniq.append(e)
        cites = uniq
        with open(OUT / "cites_edges.jsonl", "w") as f:
            for e in cites:
                f.write(json.dumps(e) + "\n")

    print("[3/3] report…", flush=True)
    conf = Counter(v.get("confidence") for v in ok.values())
    deg = defaultdict(int)
    for e in cites:
        deg[e["source"]] += 1; deg[e["target"]] += 1
    n_res = len([c for c in cases if c.get("resolvable")])
    rep = ["# CourtListener case-law enrichment", "",
           f"Resolvable cases attempted: {n_res}{' (limited)' if args.limit else ''}; "
           f"successfully resolved to a cluster: **{len(ok)}**; confidence {dict(conf)}.", "",
           f"**New CITES edges among resolved cases: {len(cites)}** "
           f"(over {len(deg)} cases; avg case↔case degree "
           f"{round(sum(deg.values())/max(len(deg),1),2)}).", "",
           "Compare to the KG's current internal case↔case graph: 104 edges over 180 cases.",
           "Next: merge `cites_edges.jsonl` into the entity graph, re-run "
           "`scripts/neurosym_readiness.py` (closure/chain support) and the GNN relation-"
           "completion / link-prediction experiments on the densified citation graph.",
           "" if not args.dry_run else
           "\n*(dry-run: no network calls made; pipeline + cache validated only.)*"]
    (OUT / "enrich_report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
