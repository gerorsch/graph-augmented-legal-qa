#!/usr/bin/env python3
"""Build a deterministic sample for semantic-rescue extraction.

The sample targets two failure modes observed in the KG:

1. ``orphan_legal_knowledge``: chunks classified as substantive legal knowledge
   in Layer 3 coverage but with no triples.
2. ``anchor_only``: chunks already covered, but only by citation/statute anchor
   relations such as CITES and REFERENCES_STATUTE.

This script does not call an LLM. It prepares a JSONL file consumed by
``scripts/extract_semantic_rescue_triples.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ANCHOR_RELATIONS = {"CITES", "REFERENCES_STATUTE", "DECIDED_BY"}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def stable_key(seed: int, *parts: str) -> str:
    payload = ":".join([str(seed), *parts]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def strip_chunk_prefix(value: str) -> str:
    return value[len("chunk:"):] if value.startswith("chunk:") else value


def chunk_source_meta(chunk: dict[str, Any]) -> dict[str, Any]:
    metadata = chunk.get("metadata") or {}
    return {
        "source_family": (
            metadata.get("corpus_v2_source_family")
            or metadata.get("corpus_v2_1_source_family")
            or ""
        ),
        "source_corpus_role": (
            metadata.get("corpus_v2_corpus_role")
            or metadata.get("corpus_v2_1_corpus_role")
            or ""
        ),
        "source_jurisdiction": (
            metadata.get("corpus_v2_jurisdiction")
            or metadata.get("corpus_v2_1_jurisdiction")
            or ""
        ),
        "source_historical": bool(
            metadata.get("corpus_v2_historical")
            or metadata.get("corpus_v2_1_historical")
            or False
        ),
    }


def build_relations_by_chunk(triples: list[dict[str, Any]]) -> dict[str, Counter]:
    relations_by_chunk: dict[str, Counter] = defaultdict(Counter)
    for triple in triples:
        relation = triple.get("relation", "")
        for cid in triple.get("source_chunk_ids", []):
            if cid:
                relations_by_chunk[strip_chunk_prefix(cid)][relation] += 1
        if triple.get("subject_type") == "DocChunk":
            relations_by_chunk[strip_chunk_prefix(triple.get("subject", ""))][relation] += 1
    return relations_by_chunk


def take_stratified(
    candidates: list[dict[str, Any]],
    target: int,
    seed: int,
    max_per_doc: int,
) -> list[dict[str, Any]]:
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        by_doc[row["doc_name"]].append(row)

    for rows in by_doc.values():
        rows.sort(key=lambda r: stable_key(seed, r["chunk_id"], r["candidate_type"]))

    selected: list[dict[str, Any]] = []
    doc_counts: Counter = Counter()
    doc_names = sorted(by_doc)
    while len(selected) < target:
        progressed = False
        for doc in doc_names:
            if len(selected) >= target:
                break
            if doc_counts[doc] >= max_per_doc:
                continue
            bucket = by_doc[doc]
            if not bucket:
                continue
            selected.append(bucket.pop(0))
            doc_counts[doc] += 1
            progressed = True
        if not progressed:
            break

    selected.sort(key=lambda r: stable_key(seed, r["candidate_type"], r["chunk_id"]))
    return selected


def render_report(summary: dict[str, Any]) -> str:
    lines = [
        "# Semantic Rescue Sample",
        "",
        "## Summary",
        "",
    ]
    for key in (
        "release_dir",
        "sample_size",
        "seed",
        "orphan_target",
        "anchor_only_target",
        "selected_total",
    ):
        lines.append(f"- {key}: `{summary[key]}`")

    lines.extend([
        "",
        "## Candidate Pools",
        "",
        "| pool | count |",
        "|---|---:|",
    ])
    for pool, count in summary["candidate_pool_counts"].items():
        lines.append(f"| `{pool}` | {count} |")

    lines.extend([
        "",
        "## Selected By Type",
        "",
        "| type | count |",
        "|---|---:|",
    ])
    for pool, count in summary["selected_by_type"].items():
        lines.append(f"| `{pool}` | {count} |")

    lines.extend([
        "",
        "## Top Documents",
        "",
        "| document | selected |",
        "|---|---:|",
    ])
    for doc, count in summary["selected_by_doc"][:30]:
        lines.append(f"| `{doc}` | {count} |")

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/semantic_rescue_sample"))
    parser.add_argument("--sample-name", default="semantic_rescue_sample")
    parser.add_argument("--sample-size", type=int, default=800)
    parser.add_argument("--orphan-target", type=int, default=400)
    parser.add_argument("--anchor-only-target", type=int, default=400)
    parser.add_argument("--max-per-doc", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260508)
    args = parser.parse_args()

    release = args.release_dir
    layer1 = release / "layer1_raw"
    layer2 = release / "layer2_clean"
    layer3 = release / "layer3_enriched"

    chunks = load_jsonl(layer1 / "chunks.jsonl")
    chunks_by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    triples = load_jsonl(layer2 / "clean_triples.jsonl")
    relations_by_chunk = build_relations_by_chunk(triples)

    manifest = json.loads((release / "corpus_manifest.json").read_text(encoding="utf-8"))
    duplicate_docs = {
        (doc.get("name") or doc.get("file_name"))
        for doc in manifest.get("documents", [])
        if doc.get("duplicate_of")
    }

    orphan_report = json.loads((layer3 / "orphan_chunks_report.json").read_text(encoding="utf-8"))
    orphan_candidates = []
    for sample in orphan_report.get("samples", []):
        if sample.get("category") != "LEGAL_KNOWLEDGE":
            continue
        chunk = chunks_by_id.get(sample["chunk_id"])
        if not chunk or chunk["doc_name"] in duplicate_docs:
            continue
        row = dict(chunk)
        row["candidate_type"] = "orphan_legal_knowledge"
        row["semantic_rescue"] = {
            "candidate_type": "orphan_legal_knowledge",
            "orphan_category": sample.get("category", ""),
            "orphan_reason": sample.get("reason", ""),
            "existing_relations": {},
        }
        row.update(chunk_source_meta(chunk))
        orphan_candidates.append(row)

    anchor_only_candidates = []
    for chunk in chunks:
        if chunk["doc_name"] in duplicate_docs:
            continue
        relations = relations_by_chunk.get(chunk["chunk_id"], Counter())
        if not relations:
            continue
        if set(relations) - ANCHOR_RELATIONS:
            continue
        row = dict(chunk)
        row["candidate_type"] = "anchor_only"
        row["semantic_rescue"] = {
            "candidate_type": "anchor_only",
            "orphan_category": "",
            "orphan_reason": "",
            "existing_relations": dict(relations),
        }
        row.update(chunk_source_meta(chunk))
        anchor_only_candidates.append(row)

    orphan_selected = take_stratified(
        orphan_candidates,
        min(args.orphan_target, args.sample_size),
        args.seed,
        args.max_per_doc,
    )
    remaining = args.sample_size - len(orphan_selected)
    anchor_target = min(args.anchor_only_target, remaining)
    anchor_selected = take_stratified(
        anchor_only_candidates,
        anchor_target,
        args.seed + 1,
        args.max_per_doc,
    )

    selected = orphan_selected + anchor_selected
    selected.sort(key=lambda r: stable_key(args.seed, r["candidate_type"], r["chunk_id"]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sample_path = args.output_dir / f"{args.sample_name}.jsonl"
    summary_path = args.output_dir / f"{args.sample_name}_summary.json"
    report_path = args.output_dir / f"{args.sample_name}_report.md"

    write_jsonl(sample_path, selected)

    summary = {
        "release_dir": str(release),
        "sample_file": str(sample_path),
        "sample_size": args.sample_size,
        "seed": args.seed,
        "orphan_target": args.orphan_target,
        "anchor_only_target": args.anchor_only_target,
        "selected_total": len(selected),
        "candidate_pool_counts": {
            "orphan_legal_knowledge": len(orphan_candidates),
            "anchor_only": len(anchor_only_candidates),
        },
        "selected_by_type": dict(Counter(row["candidate_type"] for row in selected)),
        "selected_by_doc": Counter(row["doc_name"] for row in selected).most_common(),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_path.write_text(render_report(summary), encoding="utf-8")

    print(f"candidate_pool_counts={summary['candidate_pool_counts']}")
    print(f"selected_by_type={summary['selected_by_type']}")
    print(f"selected_total={len(selected)}")
    print(f"sample_file={sample_path}")
    print(f"report_file={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
