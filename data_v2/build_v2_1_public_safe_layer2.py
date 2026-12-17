#!/usr/bin/env python3
"""
Build a conservative public-safe Layer 2 subset for Legal-KG-Bench v2.1.

This script implements the validation decision from:

  data/corpus_v2_1/validation/v2_1_full_refined_triple_spotcheck_validated.md

The full v2.1 extraction is useful for research, but the public-safe KG should
not publish all extracted relations as equally reliable. This exporter keeps:

  - CITES, when it is DocChunk -> Case;
  - REFERENCES_STATUTE, when it is DocChunk -> Statute;
  - INTERPRETS, when the object is a Statute.

It also applies deterministic scope repair for common ECHR and UK GDPR statute
anchors, then deduplicates the transformed triples.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


SAFE_RELATIONS = {"CITES", "REFERENCES_STATUTE", "INTERPRETS"}


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def canonical_id(entity_type: str, name: str) -> str:
    return f"{entity_type}:{normalize_name(name)}"


def split_canonical(entity_id: str) -> tuple[str, str]:
    if ":" not in entity_id:
        return "LegalConcept", entity_id
    entity_type, name = entity_id.split(":", 1)
    return entity_type, name


def is_echr_source(source_docs: list[str], source_families: list[str]) -> bool:
    docs = " ".join(source_docs).lower()
    families = " ".join(source_families).lower()
    return "echr case-law guides" in families or "echr_guide_" in docs


def is_ico_source(source_docs: list[str], source_families: list[str]) -> bool:
    docs = " ".join(source_docs).lower()
    families = " ".join(source_families).lower()
    return "ico" in families or "ico_uk_gdpr" in docs


def canonicalize_statute(
    name: str,
    source_docs: list[str],
    source_families: list[str],
) -> tuple[str, bool, str | None]:
    """Return (canonical statute name, changed, reason)."""
    original = normalize_name(name)
    docs = " ".join(source_docs).lower()

    if is_ico_source(source_docs, source_families):
        if original in {
            "gdpr",
            "the gdpr",
            "uk gdpr",
            "the uk gdpr",
            "general data protection regulation",
        }:
            return "uk gdpr", original != "uk gdpr", "ico_gdpr_scope"

        match = re.fullmatch(
            r"(?:the\s+)?(?:(?:uk\s+)?gdpr\s+)?article\s+([0-9]+[a-z]?)(.*)",
            original,
        )
        if match and "uk gdpr" not in original:
            tail = normalize_name(match.group(2))
            tail = f" {tail}" if tail else ""
            return f"uk gdpr article {match.group(1)}{tail}", True, "ico_article_scope"

    if is_echr_source(source_docs, source_families):
        if any(token in original for token in ("convention", "protocol no", "protocol no.")):
            return original, False, None

        match = re.fullmatch(
            r"article\s+([0-9]+[a-z]?)(?:\s*(?:§|para\.?|paragraph)\s*([0-9]+[a-z]?))?",
            original,
        )
        if match:
            article = match.group(1)
            paragraph = match.group(2)
            para_suffix = f" § {paragraph}" if paragraph else ""
            if article == "1" and "protocol_1_article_1" in docs:
                return "article 1 of protocol no. 1", True, "echr_protocol_1_scope"
            if article == "1" and "protocol_12" in docs:
                return "article 1 of protocol no. 12", True, "echr_protocol_12_scope"
            return f"article {article}{para_suffix} of the convention", True, "echr_convention_scope"

    return original, False, None


def has_safe_signature(triple: dict) -> tuple[bool, str | None]:
    relation = triple.get("relation")
    if relation not in SAFE_RELATIONS:
        return False, "relation_not_public_safe"

    if relation == "CITES":
        if triple.get("subject_type") == "DocChunk" and triple.get("object_type") == "Case":
            return True, None
        return False, "bad_cites_signature"

    if relation == "REFERENCES_STATUTE":
        if triple.get("subject_type") == "DocChunk" and triple.get("object_type") == "Statute":
            return True, None
        return False, "bad_references_statute_signature"

    if relation == "INTERPRETS":
        if triple.get("object_type") == "Statute":
            return True, None
        return False, "bad_interprets_signature"

    return False, "unexpected_relation"


def list_union(rows: list[dict], key: str) -> list:
    seen = set()
    out = []
    for row in rows:
        for item in row.get(key, []) or []:
            marker = json.dumps(item, sort_keys=True, ensure_ascii=False)
            if marker not in seen:
                seen.add(marker)
                out.append(item)
    return out


def merge_group(rows: list[dict]) -> dict:
    base = dict(rows[0])
    for key in (
        "evidences",
        "source_chunk_ids",
        "source_docs",
        "source_families",
        "source_corpus_roles",
        "source_jurisdictions",
        "triple_eras",
    ):
        base[key] = list_union(rows, key)
    base["raw_triple_count"] = sum(int(r.get("raw_triple_count", 1) or 1) for r in rows)
    base["frequency"] = sum(int(r.get("frequency", 1) or 1) for r in rows)
    base["n_distinct_chunks"] = len(set(base.get("source_chunk_ids", [])))
    base["has_historical_evidence"] = any(bool(r.get("has_historical_evidence")) for r in rows)
    transforms = list_union(rows, "public_safe_transforms")
    if transforms:
        base["public_safe_transforms"] = transforms
    return base


def add_alias_if_missing(aliases_by_id: dict[str, dict], entity_id: str, entity_type: str, name: str) -> None:
    if entity_id in aliases_by_id:
        return
    aliases_by_id[entity_id] = {
        "canonical_id": entity_id,
        "type": entity_type,
        "canonical_name": normalize_name(name),
        "aliases": [normalize_name(name)],
        "alias_count": 1,
        "filtered": False,
        "filter_reason": None,
    }


def build_public_safe_layer2(release_dir: Path, output_dir: Path) -> dict:
    layer2 = release_dir / "layer2_clean"
    triples = load_jsonl(layer2 / "clean_triples.jsonl")
    aliases = load_jsonl(layer2 / "entity_aliases.jsonl")
    aliases_by_id = {row["canonical_id"]: row for row in aliases}

    kept = []
    dropped_by_relation = Counter()
    dropped_by_reason = Counter()
    transform_counts = Counter()

    for triple in triples:
        ok, reason = has_safe_signature(triple)
        if not ok:
            dropped_by_relation[triple.get("relation", "UNKNOWN")] += 1
            dropped_by_reason[reason or "unknown"] += 1
            continue

        row = dict(triple)
        row["public_safe_transforms"] = []
        if row.get("object_type") == "Statute" and row.get("relation") in {
            "REFERENCES_STATUTE",
            "INTERPRETS",
        }:
            old_name = row.get("object") or split_canonical(row.get("object_canonical", ""))[1]
            new_name, changed, transform_reason = canonicalize_statute(
                old_name,
                row.get("source_docs", []),
                row.get("source_families", []),
            )
            if changed:
                row["object"] = new_name
                row["object_canonical"] = canonical_id("Statute", new_name)
                row["public_safe_transforms"].append({
                    "type": "object_canonicalization",
                    "reason": transform_reason,
                    "from": old_name,
                    "to": new_name,
                })
                transform_counts[transform_reason or "canonicalized"] += 1

        kept.append(row)

    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in kept:
        grouped[(row["subject_canonical"], row["relation"], row["object_canonical"])].append(row)
    merged = [merge_group(rows) for rows in grouped.values()]
    merged.sort(key=lambda r: (r["relation"], r["subject_canonical"], r["object_canonical"]))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "clean_triples.jsonl", merged)

    for row in merged:
        add_alias_if_missing(
            aliases_by_id,
            row["subject_canonical"],
            row["subject_type"],
            row.get("subject") or split_canonical(row["subject_canonical"])[1],
        )
        add_alias_if_missing(
            aliases_by_id,
            row["object_canonical"],
            row["object_type"],
            row.get("object") or split_canonical(row["object_canonical"])[1],
        )
    write_jsonl(output_dir / "entity_aliases.jsonl", sorted(aliases_by_id.values(), key=lambda a: a["canonical_id"]))

    chunk_aliases = layer2 / "chunk_aliases.jsonl"
    if chunk_aliases.exists():
        shutil.copy2(chunk_aliases, output_dir / "chunk_aliases.jsonl")

    relation_counts = Counter(row["relation"] for row in merged)
    summary = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "release_dir": str(release_dir),
        "output_dir": str(output_dir),
        "input_triples": len(triples),
        "kept_before_dedup": len(kept),
        "kept_after_dedup": len(merged),
        "dropped": len(triples) - len(kept),
        "relation_counts": dict(relation_counts),
        "dropped_by_relation": dict(dropped_by_relation),
        "dropped_by_reason": dict(dropped_by_reason),
        "transform_counts": dict(transform_counts),
    }
    (output_dir / "public_safe_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (output_dir / "public_safe_report.md").write_text(build_markdown_report(summary))
    return summary


def build_markdown_report(summary: dict) -> str:
    lines = [
        "# Public-Safe Layer 2 Report",
        "",
        f"Build: {summary['built_at']}",
        "",
        "## Summary",
        "",
        f"- Input canonical triples: **{summary['input_triples']:,}**",
        f"- Kept before deduplication: **{summary['kept_before_dedup']:,}**",
        f"- Kept after deduplication: **{summary['kept_after_dedup']:,}**",
        f"- Dropped: **{summary['dropped']:,}**",
        "",
        "## Kept Relation Distribution",
        "",
        "| Relation | Triples |",
        "|---|---:|",
    ]
    for rel, count in sorted(summary["relation_counts"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{rel}` | {count:,} |")

    lines.extend(["", "## Deterministic Canonicalization", "", "| Transform | Count |", "|---|---:|"])
    if summary["transform_counts"]:
        for reason, count in sorted(summary["transform_counts"].items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"| `{reason}` | {count:,} |")
    else:
        lines.append("| none | 0 |")

    lines.extend(["", "## Dropped Relation Distribution", "", "| Relation | Dropped |", "|---|---:|"])
    for rel, count in sorted(summary["dropped_by_relation"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| `{rel}` | {count:,} |")

    lines.extend([
        "",
        "## Validation Basis",
        "",
        "This subset follows the validated v2.1 spot-check decision:",
        "",
        "- publish `CITES` as a high-confidence structural citation backbone;",
        "- publish `REFERENCES_STATUTE` after deterministic scope canonicalization;",
        "- publish `INTERPRETS` after deterministic statute/provision canonicalization;",
        "- hold out `DECIDED_BY`, `RELYING_ON`, `APPLIED_IN`, and tail doctrinal relations.",
        "",
    ])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--release-dir",
        default="data/releases/legal_kg_v2_1",
        help="Release directory containing layer2_clean.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/releases/legal_kg_v2_1/layer2_public_safe",
        help="Output directory for the public-safe Layer 2 subset.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_public_safe_layer2(Path(args.release_dir), Path(args.output_dir))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

