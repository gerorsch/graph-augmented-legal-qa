"""
Validation harness for the legal KG triples.

Two complementary measurements a dataset paper needs:

1. PRECISION (precision-sample → annotate → score)
   Stratified sample of EXTRACTED triples, OVERSAMPLING rare relations so each
   relation gets enough rows for a per-relation precision estimate. A human marks
   each triple correct / incorrect / partial; `score` computes precision per
   relation (+ inter-annotator agreement if two annotators).

2. RECALL on rare relations (recall-probe)  ← the pivotal "domain vs extractor" test
   For each sparse relation, find chunks whose TEXT contains high-signal lexical
   cues for that relation (cue-positive chunks). Then check how many cue-positive
   chunks the extractor actually produced that relation for (the extractor
   hit-rate). It also emits cue-positive chunks — especially the MISSES — for a
   human to confirm whether the relation is truly present, which yields true recall.
     - Low hit-rate on cue-positive chunks  => likely an EXTRACTION RECALL failure.
     - High hit-rate (or few cue-positive chunks at all) => the sparsity is a
       DOMAIN PROPERTY (the corpus genuinely rarely asserts it).

Usage:
    python scripts/validate_triples.py precision-sample --release-dir data/releases/legal_kg_v3 --per-relation 20
    python scripts/validate_triples.py recall-probe     --release-dir data/releases/legal_kg_v3 --sample-per-relation 15
    python scripts/validate_triples.py score            --labeled data/releases/legal_kg_v3/validation/precision_sample.labeled.jsonl

Outputs land in <release-dir>/validation/.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42

# Relations whose recall we probe (the sparse / argumentative tail). Cues are
# high-signal phrasings from US/common-law judicial prose; case-insensitive,
# matched as regex against chunk text.
RECALL_CUES = {
    "OVERRULED_BY": [r"overrul", r"no longer good law", r"is hereby overruled"],
    "DISTINGUISHED_FROM": [r"distinguish", r"is distinguishable", r"distinguishable from"],
    "CONFLICTS_WITH": [r"circuit split", r"split among", r"in conflict with",
                        r"conflicts with", r"circuits are divided", r"in tension with",
                        r"other circuits", r"disagree(?:s|d)? with"],
    "MODIFIED_BY": [r"narrowed", r"broadened", r"expanded the", r"\bmodified\b",
                     r"limited .{0,20}holding", r"refined the"],
    "ABROGATED_BY": [r"abrogat", r"superseded by statute", r"legislatively overruled"],
    # Scrutiny relations: cue = OUTCOME/trigger language. The entity prerequisite
    # (a real standard-of-review term + a named case) is enforced separately so we
    # don't catch procedural "survives summary judgment" etc.
    "TRIGGERS_STANDARD": [r"triggers?", r"subject to", r"warrants?", r"calls for",
                           r"reviewed under", r"appl(?:y|ies|ied)"],
    "SURVIVES_STANDARD": [r"upheld", r"survives?", r"survived", r"satisf(?:y|ies|ied)",
                           r"withst(?:and|ood)", r"sustained", r"constitutional"],
    "FAILS_STANDARD": [r"struck down", r"str(?:ike|uck) down", r"fail(?:s|ed)?",
                        r"invalidat", r"unconstitutional", r"cannot survive",
                        r"does not satisf", r"violat"],
    "ESTABLISHES_STANDARD": [r"establish", r"set forth", r"announc", r"adopt", r"formulat"],
    "RELYING_ON": [r"relying on", r"relied (?:on|upon)", r"in reliance on"],
    "CONTRASTS_WITH": [r"in contrast", r"as opposed to", r"by contrast", r"differs from"],
}


def load_jsonl(path: Path) -> list:
    return [json.loads(l) for l in open(path) if l.strip()]


def _chunk_text_map(release: Path) -> dict:
    chunks = load_jsonl(release / "layer1_raw" / "chunks.jsonl")
    return {c["chunk_id"]: c.get("text", "") for c in chunks}


def _excerpt(text: str, evidence: str, width: int = 320) -> str:
    """Return a window of chunk text centered on the evidence span."""
    if not text:
        return ""
    idx = text.lower().find((evidence or "").lower()[:40]) if evidence else -1
    if idx < 0:
        return text[:width].replace("\n", " ").strip() + " …"
    a = max(0, idx - width // 2)
    b = min(len(text), idx + width // 2)
    return ("… " if a else "") + text[a:b].replace("\n", " ").strip() + (" …" if b < len(text) else "")


# ─────────────────────────────────────────────────────────────────────────
# 1. PRECISION SAMPLE
# ─────────────────────────────────────────────────────────────────────────

def precision_sample(release: Path, per_relation: int) -> None:
    triples = load_jsonl(release / "layer1_raw" / "raw_triples.jsonl")
    texts = _chunk_text_map(release)
    rng = random.Random(SEED)

    by_rel = defaultdict(list)
    for t in triples:
        by_rel[t["relation"]].append(t)

    rows = []
    for rel in sorted(by_rel):
        pool = by_rel[rel]
        pick = pool if len(pool) <= per_relation else rng.sample(pool, per_relation)
        for t in pick:
            rows.append({
                "id": f"{rel}:{len(rows)}",
                "relation": rel,
                "subject": t["subject"], "subject_type": t["subject_type"],
                "object": t["object"], "object_type": t["object_type"],
                "evidence": t.get("evidence", ""),
                "citation_type": t.get("citation_type", ""),
                "standard_outcome": t.get("standard_outcome", ""),
                "source_chunk_id": t.get("source_chunk_id", ""),
                "source_doc": t.get("source_doc", ""),
                "chunk_excerpt": _excerpt(texts.get(t.get("source_chunk_id", ""), ""), t.get("evidence", "")),
                "label": "",   # correct | incorrect | partial
                "notes": "",
            })
    rng.shuffle(rows)  # de-cluster relations so annotator isn't primed

    out = release / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "precision_sample.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")

    counts = Counter(r["relation"] for r in rows)
    md = ["# Precision annotation sheet — legal_kg_v3",
          "",
          f"{len(rows)} triples, stratified (up to {per_relation}/relation; rare relations fully sampled).",
          "",
          "For each item set **label** to `correct`, `incorrect`, or `partial` in "
          "`precision_sample.jsonl` (the machine-readable twin of this sheet). A triple is "
          "`correct` iff the chunk text actually asserts (subject)-[relation]->(object).",
          "",
          "| relation | n sampled | total in KG |", "|---|---|---|"]
    total = Counter(t["relation"] for t in triples)
    for rel in sorted(counts):
        md.append(f"| {rel} | {counts[rel]} | {total[rel]} |")
    md += ["", "---", ""]
    for r in rows:
        flags = []
        if r["citation_type"]:
            flags.append(f"citation_type={r['citation_type']}")
        if r["standard_outcome"]:
            flags.append(f"outcome={r['standard_outcome']}")
        flag = ("  _(" + ", ".join(flags) + ")_") if flags else ""
        md.append(f"### `{r['id']}`  ·  **{r['relation']}**{flag}")
        md.append(f"- triple: `{r['subject_type']}:{r['subject']}` "
                  f"--{r['relation']}--> `{r['object_type']}:{r['object']}`")
        md.append(f"- evidence: \"{r['evidence']}\"")
        md.append(f"- chunk `{r['source_chunk_id']}` ({r['source_doc']}): {r['chunk_excerpt']}")
        md.append("- **label**: ____  · notes: ")
        md.append("")
    (out / "precision_sample.md").write_text("\n".join(md))
    print(f"Wrote {len(rows)} triples across {len(counts)} relations → {out}/precision_sample.(jsonl|md)")


# ─────────────────────────────────────────────────────────────────────────
# 2. RECALL PROBE (domain-sparsity vs extraction-recall)
# ─────────────────────────────────────────────────────────────────────────

# Case↔Case relations: the prerequisite (≥2 named cases in the chunk) is checked
# independently of the LLM (eyecite finds cases), so the hit-rate is non-circular.
CASE_CASE_RELATIONS = {"OVERRULED_BY", "DISTINGUISHED_FROM", "CONFLICTS_WITH", "RELYING_ON"}

# Closed, deterministic vocabulary of genuine standards of review (NOT procedural
# postures like "summary judgment"). Used as a non-circular entity prerequisite for
# the scrutiny relations, isolating constitutional scrutiny from procedural survival.
STANDARD_TERM_RX = re.compile(
    r"strict scrutiny|intermediate scrutiny|heightened scrutiny|exacting scrutiny|"
    r"rational[- ]basis(?: review)?|strict review|undue burden|"
    r"compelling (?:state |government(?:al)? )?interest", re.IGNORECASE)
STANDARD_RELATIONS = {"SURVIVES_STANDARD", "FAILS_STANDARD", "ESTABLISHES_STANDARD",
                       "TRIGGERS_STANDARD"}


def _prereq_ok(rel, cid, cases_by_chunk, texts) -> bool:
    """Non-circular entity prerequisite for a chunk to plausibly contain `rel`."""
    ncases = len(cases_by_chunk.get(cid, ()))
    if rel in CASE_CASE_RELATIONS:
        return ncases >= 2
    if rel in {"SURVIVES_STANDARD", "FAILS_STANDARD", "ESTABLISHES_STANDARD"}:
        return ncases >= 1 and bool(STANDARD_TERM_RX.search(texts.get(cid, "") or ""))
    if rel == "TRIGGERS_STANDARD":
        return bool(STANDARD_TERM_RX.search(texts.get(cid, "") or ""))
    return True  # cue-only (no non-circular entity prerequisite available)


def recall_probe(release: Path, sample_per_relation: int) -> None:
    triples = load_jsonl(release / "layer1_raw" / "raw_triples.jsonl")
    texts = _chunk_text_map(release)
    rng = random.Random(SEED)

    # chunk_id -> set of relations the extractor produced there
    rels_by_chunk = defaultdict(set)
    # chunk_id -> set of distinct named Case entities surfaced there (eyecite-driven,
    # independent of the LLM relation extraction)
    cases_by_chunk = defaultdict(set)
    for t in triples:
        cid = t.get("source_chunk_id", "")
        rels_by_chunk[cid].add(t["relation"])
        if t["subject_type"] == "Case":
            cases_by_chunk[cid].add(t["subject"])
        if t["object_type"] == "Case":
            cases_by_chunk[cid].add(t["object"])

    annot_rows = []
    summary = []
    for rel, patterns in RECALL_CUES.items():
        rx = re.compile("|".join(patterns), re.IGNORECASE)
        entity_aware = rel in CASE_CASE_RELATIONS or rel in STANDARD_RELATIONS
        cue_pos, hit, miss = [], 0, []
        for cid, text in texts.items():
            if not rx.search(text or ""):
                continue
            # non-circular entity prerequisite (≥2 cases, or case + real standard term)
            if entity_aware and not _prereq_ok(rel, cid, cases_by_chunk, texts):
                continue
            cue_pos.append(cid)
            if rel in rels_by_chunk.get(cid, ()):
                hit += 1
            else:
                miss.append(cid)
        n = len(cue_pos)
        hit_rate = (hit / n) if n else 0.0
        total_rel = sum(1 for t in triples if t["relation"] == rel)
        summary.append({
            "relation": rel, "entity_aware": entity_aware,
            "cue_positive_chunks": n,
            "extractor_hit": hit, "extractor_miss": len(miss),
            "hit_rate_on_cue_positive": round(hit_rate, 3),
            "total_extracted": total_rel,
            "signal": ("DOMAIN_SPARSE" if n < 10 else
                       "LIKELY_RECALL_GAP" if hit_rate < 0.25 else
                       "MIXED"),
        })
        # sample misses (prime suspects for missed recall) for human confirmation
        sample = rng.sample(miss, min(sample_per_relation, len(miss)))
        for cid in sample:
            annot_rows.append({
                "relation": rel, "source_chunk_id": cid,
                "extractor_produced_relation": False,
                "chunk_excerpt": _excerpt(texts.get(cid, ""), "", width=420),
                "relation_truly_present": "",   # yes | no  (human)
                "notes": "",
            })

    out = release / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "recall_probe_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out / "recall_probe_annotation.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in annot_rows) + "\n")

    # human-readable report
    md = ["# Recall probe — rare relations (domain-sparsity vs extraction-recall)", "",
          "Cue-positive = chunks whose text matches high-signal lexical cues for the relation. "
          "`hit_rate` = fraction of cue-positive chunks where the extractor actually produced the "
          "relation. **Low hit-rate ⇒ likely recall gap; few cue-positive chunks ⇒ domain-sparse.** "
          "Cues are heuristic (false positives expected) — confirm the sampled MISSES in "
          "`recall_probe_annotation.jsonl` (`relation_truly_present` = yes/no) to get true recall.",
          "",
          "`entity-aware` rows additionally require ≥2 named cases in the chunk "
          "(non-circular, since cases come from eyecite, not the LLM).",
          "",
          "| relation | entity-aware | extracted | cue+ chunks | hit | miss | hit-rate | signal |",
          "|---|---|---|---|---|---|---|---|"]
    for s in sorted(summary, key=lambda x: x["hit_rate_on_cue_positive"]):
        md.append(f"| {s['relation']} | {'yes' if s['entity_aware'] else 'no'} | "
                  f"{s['total_extracted']} | {s['cue_positive_chunks']} | "
                  f"{s['extractor_hit']} | {s['extractor_miss']} | "
                  f"{s['hit_rate_on_cue_positive']:.2f} | {s['signal']} |")
    md += ["", "**Signal legend:** `DOMAIN_SPARSE` = <10 cue-positive chunks (corpus rarely asserts it); "
           "`LIKELY_RECALL_GAP` = many cue-positive chunks but extractor caught <25%; "
           "`MIXED` = in between. Confirm with the human pass before citing as recall."]
    (out / "recall_probe_report.md").write_text("\n".join(md))
    print(f"Wrote recall probe → {out}/recall_probe_report.md "
          f"(+ summary.json, annotation.jsonl with {len(annot_rows)} miss samples)")
    # echo the table to stdout for an immediate read
    print("\n".join(md))


# ─────────────────────────────────────────────────────────────────────────
# 3. SCORE (after annotation)
# ─────────────────────────────────────────────────────────────────────────

def score(labeled: Path, labeled2: Path | None) -> None:
    rows = load_jsonl(labeled)
    norm = lambda v: (v or "").strip().lower()
    by_rel = defaultdict(lambda: Counter())
    for r in rows:
        by_rel[r["relation"]][norm(r.get("label"))] += 1

    print(f"=== Precision per relation ({labeled.name}) ===")
    print(f"{'relation':22} {'n':>4} {'correct':>8} {'partial':>8} {'precision':>10}")
    tot_c = tot_n = 0
    for rel in sorted(by_rel):
        c = by_rel[rel]
        n = sum(c.values()) - c.get("", 0)
        correct = c.get("correct", 0)
        partial = c.get("partial", 0)
        prec = (correct + 0.5 * partial) / n if n else 0.0
        tot_c += correct + 0.5 * partial
        tot_n += n
        print(f"{rel:22} {n:4d} {correct:8d} {partial:8d} {prec:10.2f}")
    print(f"{'MICRO-AVG':22} {tot_n:4d} {'':8} {'':8} {tot_c/max(tot_n,1):10.2f}")

    if labeled2 and labeled2.exists():
        rows2 = {r["id"]: norm(r.get("label")) for r in load_jsonl(labeled2)}
        shared = [(norm(r.get("label")), rows2[r["id"]]) for r in rows
                  if r.get("id") in rows2 and norm(r.get("label")) and rows2[r["id"]]]
        if shared:
            agree = sum(1 for a, b in shared if a == b) / len(shared)
            # Cohen's kappa
            labels = sorted({x for pair in shared for x in pair})
            pa = agree
            pe = sum((sum(1 for a, _ in shared if a == l) / len(shared)) *
                     (sum(1 for _, b in shared if b == l) / len(shared)) for l in labels)
            kappa = (pa - pe) / (1 - pe) if pe < 1 else 1.0
            print(f"\nInter-annotator (n={len(shared)}): raw agreement {agree:.2f}, Cohen's κ {kappa:.2f}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("precision-sample")
    a.add_argument("--release-dir", required=True)
    a.add_argument("--per-relation", type=int, default=20)

    b = sub.add_parser("recall-probe")
    b.add_argument("--release-dir", required=True)
    b.add_argument("--sample-per-relation", type=int, default=15)

    c = sub.add_parser("score")
    c.add_argument("--labeled", required=True)
    c.add_argument("--labeled2", default=None, help="Second annotator file for IAA.")

    args = p.parse_args()
    if args.cmd == "precision-sample":
        precision_sample(Path(args.release_dir), args.per_relation)
    elif args.cmd == "recall-probe":
        recall_probe(Path(args.release_dir), args.sample_per_relation)
    elif args.cmd == "score":
        score(Path(args.labeled), Path(args.labeled2) if args.labeled2 else None)


if __name__ == "__main__":
    main()
