"""Prepare the Corpus v2 Phase 1 Layer 1 release artifacts.

The Layer 2 builder expects a release-shaped directory:

    data/releases/<dataset_version>/
        corpus_manifest.json
        layer1_raw/chunks.jsonl
        layer1_raw/chunks_meta.jsonl
        layer1_raw/raw_triples.jsonl
        layer1_raw/layer1_stats.json

This script materializes that structure from the completed Phase 1 extraction
directory, filtering the corpus manifest to the documents present in the Phase 1
split. It does not modify the raw extraction outputs.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_EXTRACTION_DIR = (
    REPO_ROOT / "data/processed/triples_corpus_v2_phase1_current_primary"
)
DEFAULT_SPLIT_SUMMARY = (
    REPO_ROOT / "data/corpus_new/extraction_splits/phase1_current_primary_summary.json"
)
DEFAULT_CORPUS_MANIFEST = REPO_ROOT / "data/corpus_new/corpus_manifest_v2.json"
DEFAULT_RELEASE_DIR = REPO_ROOT / "data/releases/legal_kg_v2_phase1"
DEFAULT_DATASET_VERSION = "legal_kg_v2_phase1"


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def count_jsonl(path: Path) -> int:
    count = 0
    with path.open("rb") as fh:
        for _line in fh:
            count += 1
    return count


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {relative_path(path)}")


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def resolve_repo_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_chunks_meta(chunks_file: Path, output_file: Path) -> dict[str, Any]:
    docs = Counter()
    roles = Counter()
    families = Counter()
    jurisdictions = Counter()
    historical = Counter()
    n_chunks = 0

    with output_file.open("w", encoding="utf-8") as out:
        for chunk in iter_jsonl(chunks_file):
            n_chunks += 1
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
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

            docs[doc_name] += 1
            roles[metadata.get("corpus_v2_corpus_role", "unknown")] += 1
            families[metadata.get("corpus_v2_source_family", "unknown")] += 1
            jurisdictions[metadata.get("corpus_v2_jurisdiction", "unknown")] += 1
            historical[
                "historical" if metadata.get("corpus_v2_historical") else "current"
            ] += 1

    return {
        "chunks": n_chunks,
        "documents": len(docs),
        "chunks_by_doc": dict(docs.most_common()),
        "distributions": {
            "corpus_role": dict(roles.most_common()),
            "source_family": dict(families.most_common()),
            "jurisdiction": dict(jurisdictions.most_common()),
            "historical": dict(historical.most_common()),
        },
    }


def filter_manifest(
    corpus_manifest_file: Path,
    split_summary_file: Path,
    dataset_version: str,
    extraction_dir: Path,
    layer1_stats: dict[str, Any],
) -> dict[str, Any]:
    manifest = json.loads(corpus_manifest_file.read_text(encoding="utf-8"))
    split_summary = json.loads(split_summary_file.read_text(encoding="utf-8"))

    phase1_docs = {
        row["doc_name"]
        for row in split_summary.get("documents_detail", [])
    }
    docs = [
        doc
        for doc in manifest.get("documents", [])
        if doc.get("file_name") in phase1_docs
    ]
    found_docs = {doc.get("file_name") for doc in docs}
    missing = sorted(phase1_docs - found_docs)
    if missing:
        missing_list = ", ".join(missing[:10])
        raise ValueError(
            "Split summary contains documents not found in manifest: "
            f"{missing_list}"
        )

    return {
        **manifest,
        "corpus_name": dataset_version,
        "dataset_version": dataset_version,
        "release_phase": "phase1_current_primary",
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "source_corpus_manifest": relative_path(corpus_manifest_file),
        "source_split_summary": relative_path(split_summary_file),
        "source_extraction_dir": relative_path(extraction_dir),
        "documents": docs,
        "layer1_raw": layer1_stats,
    }


def write_readme(release_dir: Path, dataset_version: str) -> None:
    readme = f"""# {dataset_version}

Corpus v2 Phase 1 release workspace.

This directory was prepared from the completed extraction in
`data/processed/triples_corpus_v2_phase1_current_primary`.

## Build Layer 2

```bash
uv run python scripts/build_layer2.py \\
  --release-dir {relative_path(release_dir)} \\
  --dataset-version {dataset_version}
```

## Layer 1 Raw Artifacts

- `layer1_raw/chunks.jsonl`: extracted Phase 1 chunks.
- `layer1_raw/chunks_meta.jsonl`: chunk metadata without full text.
- `layer1_raw/raw_triples.jsonl`: raw triples from the extraction pipeline.
- `layer1_raw/layer1_stats.json`: copied extraction stats plus release counts.
"""
    (release_dir / "README.md").write_text(readme, encoding="utf-8")


def existing_release_summary(release_dir: Path, dataset_version: str) -> dict[str, Any] | None:
    layer1_dir = release_dir / "layer1_raw"
    required = [
        release_dir / "corpus_manifest.json",
        layer1_dir / "chunks.jsonl",
        layer1_dir / "chunks_meta.jsonl",
        layer1_dir / "raw_triples.jsonl",
        layer1_dir / "layer1_stats.json",
    ]
    if not all(path.is_file() for path in required):
        return None

    stats = json.loads((layer1_dir / "layer1_stats.json").read_text(encoding="utf-8"))
    return {
        "release_dir": relative_path(release_dir),
        "chunks": stats.get("chunks"),
        "raw_triples": stats.get("raw_triples"),
        "documents": stats.get("documents"),
        "already_prepared": True,
        "layer2_command": (
            "uv run python scripts/build_layer2.py "
            f"--release-dir {relative_path(release_dir)} "
            f"--dataset-version {dataset_version}"
        ),
    }


def prepare_release(args: argparse.Namespace) -> dict[str, Any]:
    extraction_dir = args.extraction_dir
    release_dir = args.release_dir
    layer1_dir = release_dir / "layer1_raw"

    chunks_src = extraction_dir / "chunks.jsonl"
    triples_src = extraction_dir / "triples.jsonl"
    extraction_stats_src = extraction_dir / "extraction_stats.json"

    for path in [
        chunks_src,
        triples_src,
        extraction_stats_src,
        args.split_summary,
        args.corpus_manifest,
    ]:
        require_file(path)

    if release_dir.exists() and any(release_dir.iterdir()) and not args.force:
        existing = existing_release_summary(release_dir, args.dataset_version)
        if existing:
            return existing
        raise FileExistsError(
            f"{relative_path(release_dir)} already exists and is not empty. "
            "It does not look like a complete Layer 1 release. "
            "Pass --force to overwrite Layer 1 release artifacts."
        )

    layer1_dir.mkdir(parents=True, exist_ok=True)

    chunks_dst = layer1_dir / "chunks.jsonl"
    triples_dst = layer1_dir / "raw_triples.jsonl"
    chunks_meta_dst = layer1_dir / "chunks_meta.jsonl"
    stats_dst = layer1_dir / "layer1_stats.json"

    shutil.copy2(chunks_src, chunks_dst)
    shutil.copy2(triples_src, triples_dst)

    chunks_meta_stats = write_chunks_meta(chunks_dst, chunks_meta_dst)
    raw_triples_count = count_jsonl(triples_dst)
    extraction_stats = json.loads(extraction_stats_src.read_text(encoding="utf-8"))

    layer1_stats = {
        "dataset_version": args.dataset_version,
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "source_extraction_dir": relative_path(extraction_dir),
        "source_chunks_file": relative_path(chunks_src),
        "source_triples_file": relative_path(triples_src),
        "chunks": chunks_meta_stats["chunks"],
        "raw_triples": raw_triples_count,
        "documents": chunks_meta_stats["documents"],
        "distributions": chunks_meta_stats["distributions"],
        "chunks_by_doc": chunks_meta_stats["chunks_by_doc"],
        "extraction_stats": extraction_stats,
    }
    write_json(stats_dst, layer1_stats)

    manifest = filter_manifest(
        args.corpus_manifest,
        args.split_summary,
        args.dataset_version,
        extraction_dir,
        layer1_stats,
    )
    write_json(release_dir / "corpus_manifest.json", manifest)
    write_readme(release_dir, args.dataset_version)

    return {
        "release_dir": relative_path(release_dir),
        "chunks": chunks_meta_stats["chunks"],
        "raw_triples": raw_triples_count,
        "documents": chunks_meta_stats["documents"],
        "layer2_command": (
            "uv run python scripts/build_layer2.py "
            f"--release-dir {relative_path(release_dir)} "
            f"--dataset-version {args.dataset_version}"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extraction-dir", type=Path, default=DEFAULT_EXTRACTION_DIR)
    parser.add_argument("--split-summary", type=Path, default=DEFAULT_SPLIT_SUMMARY)
    parser.add_argument("--corpus-manifest", type=Path, default=DEFAULT_CORPUS_MANIFEST)
    parser.add_argument("--release-dir", type=Path, default=DEFAULT_RELEASE_DIR)
    parser.add_argument("--dataset-version", default=DEFAULT_DATASET_VERSION)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.extraction_dir = resolve_repo_path(args.extraction_dir)
    args.split_summary = resolve_repo_path(args.split_summary)
    args.corpus_manifest = resolve_repo_path(args.corpus_manifest)
    args.release_dir = resolve_repo_path(args.release_dir)

    summary = prepare_release(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
