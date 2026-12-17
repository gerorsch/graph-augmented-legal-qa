"""Prepare a merged Corpus v2.1 Layer 1 release.

This script combines the existing ``legal_kg_v2_phase1`` Layer 1 artifacts
with the completed v2.1 enrichment extraction (ECHR guides + UK ICO guidance).

Expected output:

    data/releases/legal_kg_v2_1/
        corpus_manifest.json
        layer1_raw/chunks.jsonl
        layer1_raw/chunks_meta.jsonl
        layer1_raw/raw_triples.jsonl
        layer1_raw/layer1_stats.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_BASE_RELEASE = REPO_ROOT / "data/releases/legal_kg_v2_phase1"
DEFAULT_ENRICHMENT_EXTRACTION_DIR = (
    REPO_ROOT / "data/processed/triples_v2_1_candidate_full_refined"
)
DEFAULT_ENRICHMENT_MANIFEST = (
    REPO_ROOT / "data/corpus_v2_1/corpus_manifest_v2_1_candidates.json"
)
DEFAULT_RELEASE_DIR = REPO_ROOT / "data/releases/legal_kg_v2_1"
DEFAULT_DATASET_VERSION = "legal_kg_v2_1"


def resolve_repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {relative_path(path)}")


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def count_jsonl(path: Path) -> int:
    with path.open("rb") as fh:
        return sum(1 for _ in fh)


def chunk_meta_value(metadata: dict[str, Any], suffix: str, default: str = "unknown") -> Any:
    return (
        metadata.get(f"corpus_v2_{suffix}")
        or metadata.get(f"corpus_v2_1_{suffix}")
        or default
    )


def unique_chunk_id(old_id: str, chunk: dict[str, Any], used_ids: set[str]) -> str:
    candidate = old_id
    salt = 0
    while candidate in used_ids:
        material = (
            f"v2_1:{old_id}:{chunk.get('doc_name', '')}:"
            f"{chunk.get('metadata', {}).get('corpus_v2_1_source_path', '')}:"
            f"{salt}:{chunk.get('text', '')[:500]}"
        )
        candidate = hashlib.md5(material.encode("utf-8")).hexdigest()[:12]
        salt += 1
    return candidate


def remap_docchunk_reference(value: str, id_map: dict[str, str]) -> str:
    if not isinstance(value, str) or not value.startswith("chunk:"):
        return value
    old_id = value.split("chunk:", 1)[1]
    return f"chunk:{id_map.get(old_id, old_id)}"


def load_enrichment_chunks(chunks_file: Path, used_ids: set[str]) -> tuple[list[dict], dict[str, str]]:
    chunks: list[dict] = []
    id_map: dict[str, str] = {}

    for chunk in iter_jsonl(chunks_file):
        old_id = chunk["chunk_id"]
        new_id = unique_chunk_id(old_id, chunk, used_ids)
        id_map[old_id] = new_id
        used_ids.add(new_id)
        if new_id != old_id:
            metadata = chunk.setdefault("metadata", {})
            metadata["v2_1_release_original_chunk_id"] = old_id
            chunk["chunk_id"] = new_id
        chunks.append(chunk)

    return chunks, id_map


def load_enrichment_triples(triples_file: Path, id_map: dict[str, str]) -> list[dict]:
    triples: list[dict] = []
    for triple in iter_jsonl(triples_file):
        old_source = triple.get("source_chunk_id", "")
        if old_source in id_map:
            triple["source_chunk_id"] = id_map[old_source]
        if triple.get("subject_type") == "DocChunk":
            triple["subject"] = remap_docchunk_reference(triple.get("subject", ""), id_map)
        if triple.get("object_type") == "DocChunk":
            triple["object"] = remap_docchunk_reference(triple.get("object", ""), id_map)
        triples.append(triple)
    return triples


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def write_chunks_meta(chunks: list[dict[str, Any]], output_file: Path) -> dict[str, Any]:
    docs = Counter()
    roles = Counter()
    families = Counter()
    jurisdictions = Counter()
    historical = Counter()

    with output_file.open("w", encoding="utf-8") as out:
        for chunk in chunks:
            doc_name = chunk.get("doc_name", "")
            metadata = chunk.get("metadata", {})
            text = chunk.get("text", "")
            row = {
                "chunk_id": chunk.get("chunk_id", ""),
                "doc_name": doc_name,
                "source_doc": chunk.get("source_doc", doc_name),
                "chunk_index": chunk.get("chunk_index"),
                "text_chars": len(text),
                "metadata": metadata,
            }
            out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

            docs[doc_name] += 1
            roles[chunk_meta_value(metadata, "corpus_role")] += 1
            families[chunk_meta_value(metadata, "source_family")] += 1
            jurisdictions[chunk_meta_value(metadata, "jurisdiction")] += 1
            historical["historical" if chunk_meta_value(metadata, "historical", False) else "current"] += 1

    return {
        "chunks": len(chunks),
        "documents": len(docs),
        "chunks_by_doc": dict(docs.most_common()),
        "distributions": {
            "corpus_role": dict(roles.most_common()),
            "source_family": dict(families.most_common()),
            "jurisdiction": dict(jurisdictions.most_common()),
            "historical": dict(historical.most_common()),
        },
    }


def write_readme(release_dir: Path, dataset_version: str) -> None:
    readme = f"""# {dataset_version}

Merged Corpus v2.1 release workspace.

This release combines `legal_kg_v2_phase1` with the v2.1 enrichment batch:
ECHR Case-Law Guides and UK ICO GDPR guidance.

## Build Layer 2

```bash
uv run python scripts/build_layer2.py \\
  --release-dir {relative_path(release_dir)} \\
  --dataset-version {dataset_version}
```

## Build Layer 3

```bash
uv run python scripts/build_layer3.py \\
  --release-dir {relative_path(release_dir)} \\
  --dataset-version {dataset_version}
```
"""
    (release_dir / "README.md").write_text(readme, encoding="utf-8")


def prepare_release(args: argparse.Namespace) -> dict[str, Any]:
    base_layer1 = args.base_release / "layer1_raw"
    enrichment_chunks_file = args.enrichment_extraction_dir / "chunks.jsonl"
    enrichment_triples_file = args.enrichment_extraction_dir / "triples.jsonl"
    enrichment_stats_file = args.enrichment_extraction_dir / "extraction_stats.json"

    for path in [
        args.base_release / "corpus_manifest.json",
        base_layer1 / "chunks.jsonl",
        base_layer1 / "raw_triples.jsonl",
        base_layer1 / "layer1_stats.json",
        enrichment_chunks_file,
        enrichment_triples_file,
        enrichment_stats_file,
        args.enrichment_manifest,
    ]:
        require_file(path)

    if args.release_dir.exists() and any(args.release_dir.iterdir()):
        if not args.force:
            raise FileExistsError(
                f"{relative_path(args.release_dir)} already exists and is not empty. "
                "Pass --force to overwrite Layer 1 release artifacts."
            )
        shutil.rmtree(args.release_dir)

    layer1 = args.release_dir / "layer1_raw"
    layer1.mkdir(parents=True, exist_ok=True)

    base_chunks = list(iter_jsonl(base_layer1 / "chunks.jsonl"))
    base_triples = list(iter_jsonl(base_layer1 / "raw_triples.jsonl"))
    used_ids = {chunk["chunk_id"] for chunk in base_chunks}

    enrichment_chunks, id_map = load_enrichment_chunks(enrichment_chunks_file, used_ids)
    enrichment_triples = load_enrichment_triples(enrichment_triples_file, id_map)

    all_chunks = base_chunks + enrichment_chunks
    all_triples = base_triples + enrichment_triples

    chunks_file = layer1 / "chunks.jsonl"
    triples_file = layer1 / "raw_triples.jsonl"
    chunks_meta_file = layer1 / "chunks_meta.jsonl"
    stats_file = layer1 / "layer1_stats.json"

    write_jsonl(chunks_file, all_chunks)
    write_jsonl(triples_file, all_triples)
    chunk_stats = write_chunks_meta(all_chunks, chunks_meta_file)

    base_manifest = json.loads((args.base_release / "corpus_manifest.json").read_text(encoding="utf-8"))
    enrichment_manifest = json.loads(args.enrichment_manifest.read_text(encoding="utf-8"))
    base_stats = json.loads((base_layer1 / "layer1_stats.json").read_text(encoding="utf-8"))
    enrichment_stats = json.loads(enrichment_stats_file.read_text(encoding="utf-8"))

    layer1_stats = {
        "dataset_version": args.dataset_version,
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "source_base_release": relative_path(args.base_release),
        "source_enrichment_extraction_dir": relative_path(args.enrichment_extraction_dir),
        "source_enrichment_manifest": relative_path(args.enrichment_manifest),
        "chunks": chunk_stats["chunks"],
        "raw_triples": len(all_triples),
        "documents": chunk_stats["documents"],
        "distributions": chunk_stats["distributions"],
        "chunks_by_doc": chunk_stats["chunks_by_doc"],
        "base_layer1_stats": base_stats,
        "enrichment_extraction_stats": enrichment_stats,
        "enrichment": {
            "chunks": len(enrichment_chunks),
            "raw_triples": len(enrichment_triples),
            "documents": len({chunk.get("doc_name", "") for chunk in enrichment_chunks}),
            "chunk_id_remaps": sum(1 for old, new in id_map.items() if old != new),
        },
    }
    write_json(stats_file, layer1_stats)

    manifest = {
        **base_manifest,
        "corpus_name": args.dataset_version,
        "dataset_version": args.dataset_version,
        "release_phase": "v2_1_enriched",
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "source_base_release": relative_path(args.base_release),
        "source_enrichment_manifest": relative_path(args.enrichment_manifest),
        "documents": base_manifest.get("documents", []) + enrichment_manifest.get("documents", []),
        "layer1_raw": layer1_stats,
    }
    write_json(args.release_dir / "corpus_manifest.json", manifest)
    write_readme(args.release_dir, args.dataset_version)

    return {
        "release_dir": relative_path(args.release_dir),
        "dataset_version": args.dataset_version,
        "chunks": len(all_chunks),
        "raw_triples": len(all_triples),
        "documents": chunk_stats["documents"],
        "enrichment_chunks": len(enrichment_chunks),
        "enrichment_raw_triples": len(enrichment_triples),
        "chunk_id_remaps": layer1_stats["enrichment"]["chunk_id_remaps"],
        "layer2_command": (
            "uv run python scripts/build_layer2.py "
            f"--release-dir {relative_path(args.release_dir)} "
            f"--dataset-version {args.dataset_version}"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-release", type=Path, default=DEFAULT_BASE_RELEASE)
    parser.add_argument("--enrichment-extraction-dir", type=Path, default=DEFAULT_ENRICHMENT_EXTRACTION_DIR)
    parser.add_argument("--enrichment-manifest", type=Path, default=DEFAULT_ENRICHMENT_MANIFEST)
    parser.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE_DIR)
    parser.add_argument("--dataset-version", default=DEFAULT_DATASET_VERSION)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    args.base_release = resolve_repo_path(args.base_release)
    args.enrichment_extraction_dir = resolve_repo_path(args.enrichment_extraction_dir)
    args.enrichment_manifest = resolve_repo_path(args.enrichment_manifest)
    args.release_dir = resolve_repo_path(args.release_dir)

    summary = prepare_release(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
