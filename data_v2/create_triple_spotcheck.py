#!/usr/bin/env python3
"""Create a human spot-check packet for extracted triples.

The script joins ``triples.jsonl`` with the preserved ``chunks.jsonl`` and
writes both JSONL and Markdown review files. It intentionally oversamples
non-citation relations when they exist, because those are usually the highest
risk and highest value relations for a dataset paper.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


CITATION_RELATIONS = {"CITES", "REFERENCES_STATUTE"}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dedupe_triples(triples: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for triple in triples:
        key = (
            triple.get("source_chunk_id", ""),
            triple.get("subject_type", ""),
            triple.get("subject", ""),
            triple.get("relation", ""),
            triple.get("object_type", ""),
            triple.get("object", ""),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(triple)
    return out


def compact_text(text: str, limit: int) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def stratified_sample(triples: list[dict], sample_size: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_relation = defaultdict(list)
    for triple in triples:
        by_relation[triple.get("relation", "UNKNOWN")].append(triple)

    semantic = [
        t for t in triples
        if t.get("relation") not in CITATION_RELATIONS
    ]
    citation = [
        t for t in triples
        if t.get("relation") in CITATION_RELATIONS
    ]

    selected = []
    # Take all scarce semantic triples up to 40% of the packet.
    semantic_target = min(len(semantic), max(1, int(sample_size * 0.4)))
    if semantic_target:
        selected.extend(rng.sample(semantic, semantic_target))

    remaining = sample_size - len(selected)
    if remaining > 0:
        # Fill citation/provenance relations proportionally by relation type.
        citation_by_relation = defaultdict(list)
        for triple in citation:
            citation_by_relation[triple.get("relation", "UNKNOWN")].append(triple)

        relation_names = sorted(citation_by_relation)
        while remaining > 0 and relation_names:
            progressed = False
            for relation in relation_names:
                bucket = citation_by_relation[relation]
                if not bucket:
                    continue
                idx = rng.randrange(len(bucket))
                selected.append(bucket.pop(idx))
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
            relation_names = [r for r in relation_names if citation_by_relation[r]]
            if not progressed:
                break

    remaining = sample_size - len(selected)
    if remaining > 0:
        selected_keys = {
            (
                item.get("source_chunk_id", ""),
                item.get("subject_type", ""),
                item.get("subject", ""),
                item.get("relation", ""),
                item.get("object_type", ""),
                item.get("object", ""),
            )
            for item in selected
        }
        leftovers = []
        for triple in triples:
            key = (
                triple.get("source_chunk_id", ""),
                triple.get("subject_type", ""),
                triple.get("subject", ""),
                triple.get("relation", ""),
                triple.get("object_type", ""),
                triple.get("object", ""),
            )
            if key not in selected_keys:
                leftovers.append(triple)
        if leftovers:
            selected.extend(rng.sample(leftovers, min(remaining, len(leftovers))))

    rng.shuffle(selected)
    return selected[:sample_size]


def render_markdown(samples: list[dict], chunks_by_id: dict[str, dict], summary: dict) -> str:
    lines = [
        "# Triple Spot-Check Packet",
        "",
        "## Summary",
        "",
        f"- triples_before_dedup: {summary['triples_before_dedup']}",
        f"- triples_after_dedup: {summary['triples_after_dedup']}",
        f"- sample_size: {summary['sample_size']}",
        f"- seed: {summary['seed']}",
        "",
        "## Relation Distribution After Dedup",
        "",
        "| relation | count |",
        "|---|---:|",
    ]
    for relation, count in summary["relation_distribution"].items():
        lines.append(f"| `{relation}` | {count} |")

    lines.extend([
        "",
        "## Items",
        "",
        "Review labels suggestion: `valid`, `partially_valid`, `invalid`, `unclear`.",
        "",
    ])

    for idx, triple in enumerate(samples, start=1):
        chunk = chunks_by_id.get(triple.get("source_chunk_id", ""), {})
        metadata = chunk.get("metadata") or {}
        text = compact_text(chunk.get("text", ""), 1400)
        edge = (
            f"{triple.get('subject_type')}:{triple.get('subject')} "
            f"--{triple.get('relation')}--> "
            f"{triple.get('object_type')}:{triple.get('object')}"
        )
        lines.extend([
            f"### {idx}. {triple.get('relation')}",
            "",
            f"- edge: `{edge}`",
            f"- evidence: {triple.get('evidence', '')}",
            f"- source_doc: `{triple.get('source_doc', '')}`",
            f"- source_chunk_id: `{triple.get('source_chunk_id', '')}`",
            f"- source_family: `{triple.get('source_family') or metadata.get('corpus_v2_1_source_family') or metadata.get('corpus_v2_source_family') or ''}`",
            f"- jurisdiction: `{triple.get('source_jurisdiction') or metadata.get('corpus_v2_1_jurisdiction') or metadata.get('corpus_v2_jurisdiction') or ''}`",
            "- label:",
            "- notes:",
            "",
            "Context:",
            "",
            f"> {text}",
            "",
        ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--triples-file", required=True)
    parser.add_argument("--chunks-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260508)
    parser.add_argument("--name", default="triple_spotcheck")
    args = parser.parse_args()

    triples_file = Path(args.triples_file)
    chunks_file = Path(args.chunks_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    triples = load_jsonl(triples_file)
    chunks = load_jsonl(chunks_file)
    chunks_by_id = {c["chunk_id"]: c for c in chunks}

    deduped = dedupe_triples(triples)
    samples = stratified_sample(deduped, args.sample_size, args.seed)

    enriched_samples = []
    for sample in samples:
        chunk = chunks_by_id.get(sample.get("source_chunk_id", ""), {})
        enriched = dict(sample)
        enriched["review"] = {
            "label": "",
            "notes": "",
        }
        enriched["chunk_text_excerpt"] = compact_text(chunk.get("text", ""), 1400)
        enriched["chunk_metadata"] = chunk.get("metadata", {})
        enriched_samples.append(enriched)

    relation_distribution = Counter(t.get("relation", "UNKNOWN") for t in deduped)
    summary = {
        "triples_file": str(triples_file),
        "chunks_file": str(chunks_file),
        "triples_before_dedup": len(triples),
        "triples_after_dedup": len(deduped),
        "sample_size": len(samples),
        "seed": args.seed,
        "relation_distribution": dict(relation_distribution.most_common()),
        "sample_relation_distribution": dict(
            Counter(t.get("relation", "UNKNOWN") for t in samples).most_common()
        ),
    }

    jsonl_path = output_dir / f"{args.name}.jsonl"
    md_path = output_dir / f"{args.name}.md"
    summary_path = output_dir / f"{args.name}_summary.json"

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in enriched_samples:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    md_path.write_text(render_markdown(samples, chunks_by_id, summary), encoding="utf-8")
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Wrote {jsonl_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {summary_path}")
    print(f"Triples before dedup: {len(triples)}")
    print(f"Triples after dedup:  {len(deduped)}")
    print(f"Sample size:          {len(samples)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
