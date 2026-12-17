"""Parse and chunk the candidate v2.1 enrichment corpus.

This is intentionally separate from ``freeze_corpus_v2.py``. It consumes the
candidate download manifest produced by ``fetch_v2_1_enrichment_sources.py`` and
preserves per-source metadata from that manifest in every chunk.

Outputs:
  - data/corpus_v2_1/corpus_manifest_v2_1_candidates.json
  - data/corpus_v2_1/all_chunks_candidates.jsonl
  - data/corpus_v2_1/chunking_report_v2_1_candidates.json
  - data/corpus_v2_1/chunking_report_v2_1_candidates.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.extraction.triple_extractor import generate_chunk_id  # noqa: E402


INPUT_FOLDERS = ("echr", "uk_guidance", "eu_guidance", "open_access_scholarship")
EXCLUDED_FOLDERS = ("logs",)


@dataclass
class CandidateDocument:
    doc_id: str
    title: str
    local_path: str
    folder: str
    file_name: str
    file_ext: str
    file_size: int
    sha256: str
    mime_type: str
    source_id: str
    source_url: str
    access_date: str
    source_family: str
    license_category: str
    redistribution_status: str
    corpus_role: str
    jurisdiction: str
    expected_relation_gain: str
    historical: bool
    included: bool
    parse_status: str
    loaded_documents: int
    raw_chunks: int
    useful_chunks: int
    filtered_short_chunks: int
    filtered_boilerplate_chunks: int
    error: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def slug_from_path(path: Path) -> str:
    return path.stem.lower().replace(" ", "_")


def title_from_name(path: Path) -> str:
    return path.stem.replace("_", " ").strip().title()


def load_download_manifest(corpus_dir: Path) -> dict[str, dict[str, Any]]:
    path = corpus_dir / "logs" / "download_manifest.json"
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("records", [])
    return {row["local_path"]: row for row in rows}


def list_source_files(corpus_dir: Path) -> list[Path]:
    files: list[Path] = []
    for folder in INPUT_FOLDERS:
        root = corpus_dir / folder
        if root.exists():
            files.extend(p for p in root.iterdir() if p.is_file())
    return sorted(files, key=lambda p: (p.parent.name, p.name.lower()))


def is_navigation_boilerplate(text: str, source_meta: dict[str, Any]) -> bool:
    """Detect source-site navigation chunks that are not legal content."""
    source_family = source_meta.get("source_family", "")
    if source_family != "ICO":
        return False

    markdown_links = text.count("](")
    internal_nav_links = text.count("/for-organisations/") + text.count("/for-the-public/")
    word_count = max(1, len(text.split()))
    link_density = markdown_links / word_count
    nav_markers = sum(
        marker in text
        for marker in (
            "For the public",
            "Official information",
            "Nuisance calls",
            "For organisations",
            "Action we've taken",
            "About the ICO",
            "Follow us",
            "Back to top",
            "Print this page",
            "Who we are",
            "What we do",
            "Media centre",
            "Careers",
            "Modern Slavery Statement",
            "Privacy notice",
            "Cookies",
        )
    )
    if markdown_links >= 8 and internal_nav_links >= 6 and nav_markers >= 3:
        return True
    if "Follow us" in text and markdown_links >= 8:
        return True
    if markdown_links >= 12 and internal_nav_links >= 8:
        return True
    if text.lstrip().startswith("* [") and markdown_links >= 6 and nav_markers >= 2:
        return True
    if link_density >= 0.035 and markdown_links >= 6 and nav_markers >= 2:
        return True
    return False


def chunk_file(
    path: Path,
    corpus_dir: Path,
    source_meta: dict[str, Any],
    chunk_size: int,
    min_chunk_chars: int,
) -> tuple[list[dict], dict[str, int]]:
    reader = SimpleDirectoryReader(input_files=[str(path)])
    documents = reader.load_data(num_workers=1)
    splitter = SentenceSplitter(chunk_size=chunk_size)
    nodes = splitter.get_nodes_from_documents(documents)

    chunks: list[dict] = []
    filtered_short = 0
    filtered_boilerplate = 0
    rel_path = str(path.relative_to(corpus_dir))
    for node in nodes:
        doc_name = node.metadata.get("file_name", path.name)
        text = node.get_content().strip()
        if len(text) < min_chunk_chars:
            filtered_short += 1
            continue
        if is_navigation_boilerplate(text, source_meta):
            filtered_boilerplate += 1
            continue

        metadata = dict(node.metadata)
        metadata.update({
            "corpus_v2_1_source_path": rel_path,
            "corpus_v2_1_source_id": source_meta.get("source_id", path.stem),
            "corpus_v2_1_source_url": source_meta.get("url", ""),
            "corpus_v2_1_access_date": source_meta.get("access_date", ""),
            "corpus_v2_1_source_folder": path.parent.name,
            "corpus_v2_1_source_family": source_meta.get("source_family", "unknown"),
            "corpus_v2_1_license_category": source_meta.get("license_category", "unknown"),
            "corpus_v2_1_redistribution_status": source_meta.get("redistribution_status", "unknown"),
            "corpus_v2_1_corpus_role": source_meta.get("corpus_role", "unknown"),
            "corpus_v2_1_jurisdiction": source_meta.get("jurisdiction", "unknown"),
            "corpus_v2_1_expected_relation_gain": source_meta.get("expected_relation_gain", "unknown"),
            "corpus_v2_1_historical": False,
        })
        base_chunk_id = generate_chunk_id(text, doc_name)
        metadata["base_chunk_id"] = base_chunk_id
        chunks.append({
            "chunk_id": base_chunk_id,
            "text": text,
            "doc_name": doc_name,
            "metadata": metadata,
        })

    stats = {
        "loaded_documents": len(documents),
        "raw_chunks": len(nodes),
        "useful_chunks": len(chunks),
        "filtered_short_chunks": filtered_short,
        "filtered_boilerplate_chunks": filtered_boilerplate,
    }
    return chunks, stats


def ensure_unique_chunk_ids(chunks: list[dict]) -> dict[str, int]:
    base_counts = Counter(chunk["chunk_id"] for chunk in chunks)
    seen = Counter()
    for global_index, chunk in enumerate(chunks):
        base_chunk_id = chunk["chunk_id"]
        metadata = chunk.setdefault("metadata", {})
        metadata["base_chunk_id"] = base_chunk_id
        if base_counts[base_chunk_id] == 1:
            metadata["chunk_id_strategy"] = "base_unique"
            continue
        seen[base_chunk_id] += 1
        unique_input = (
            f"{base_chunk_id}:"
            f"{chunk.get('doc_name', '')}:"
            f"{metadata.get('corpus_v2_1_source_path', '')}:"
            f"{global_index}:"
            f"{chunk.get('text', '')[:500]}"
        )
        chunk["chunk_id"] = hashlib.md5(unique_input.encode("utf-8")).hexdigest()[:12]
        metadata["chunk_id_strategy"] = "deduped_global"
        metadata["base_chunk_duplicate_index"] = seen[base_chunk_id]

    unique_counts = Counter(chunk["chunk_id"] for chunk in chunks)
    return {
        "duplicate_base_chunk_ids": sum(1 for count in base_counts.values() if count > 1),
        "rows_with_duplicate_base_chunk_id": sum(count for count in base_counts.values() if count > 1),
        "duplicate_chunk_ids_after_dedup": sum(1 for count in unique_counts.values() if count > 1),
    }


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def render_report(manifest: dict[str, Any], report: dict[str, Any]) -> str:
    lines = [
        "# Corpus v2.1 Candidate Chunking Report",
        "",
        f"Generated: {manifest['generated_at']}",
        "",
        "## Parameters",
        "",
        f"- corpus_dir: `{manifest['corpus_dir']}`",
        f"- chunk_size: {manifest['chunking']['chunk_size']}",
        f"- chunk_overlap: {manifest['chunking']['chunk_overlap']}",
        f"- min_chunk_chars: {manifest['chunking']['min_chunk_chars']}",
        "",
        "## Summary",
        "",
        f"- included_documents: {report['summary']['included_documents']}",
        f"- parsed_documents: {report['summary']['parsed_documents']}",
        f"- failed_documents: {report['summary']['failed_documents']}",
        f"- raw_chunks: {report['summary']['raw_chunks']}",
        f"- useful_chunks: {report['summary']['useful_chunks']}",
        f"- filtered_short_chunks: {report['summary']['filtered_short_chunks']}",
        f"- filtered_boilerplate_chunks: {report['summary']['filtered_boilerplate_chunks']}",
        "",
        "## Documents",
        "",
        "| file | source_family | license | reuse | role | jurisdiction | chunks | status |",
        "|---|---|---|---|---|---|---:|---|",
    ]
    for doc in manifest["documents"]:
        lines.append(
            f"| `{doc['local_path']}` | {doc['source_family']} | {doc['license_category']} | "
            f"{doc['redistribution_status']} | {doc['corpus_role']} | {doc['jurisdiction']} | "
            f"{doc['useful_chunks']} | {doc['parse_status']} |"
        )

    lines.extend([
        "",
        "## Source Families",
        "",
        "| source_family | documents | useful_chunks |",
        "|---|---:|---:|",
    ])
    for family, info in sorted(report["source_family_summary"].items()):
        lines.append(f"| {family} | {info['documents']} | {info['useful_chunks']} |")

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/corpus_v2_1"))
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    parser.add_argument("--min-chunk-chars", type=int, default=200)
    args = parser.parse_args()

    corpus_dir = args.corpus_dir
    source_meta_by_path = load_download_manifest(corpus_dir)
    source_files = list_source_files(corpus_dir)
    generated_at = datetime.now(timezone.utc).isoformat()

    all_chunks: list[dict] = []
    documents: list[CandidateDocument] = []

    for path in source_files:
        rel_path = str(path.relative_to(corpus_dir))
        source_meta = source_meta_by_path.get(rel_path, {})
        common = {
            "doc_id": slug_from_path(path),
            "title": source_meta.get("title") or title_from_name(path),
            "local_path": rel_path,
            "folder": path.parent.name,
            "file_name": path.name,
            "file_ext": path.suffix.lower().lstrip("."),
            "file_size": path.stat().st_size,
            "sha256": sha256_file(path),
            "mime_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            "source_id": source_meta.get("source_id", path.stem),
            "source_url": source_meta.get("url", ""),
            "access_date": source_meta.get("access_date", ""),
            "source_family": source_meta.get("source_family", "unknown"),
            "license_category": source_meta.get("license_category", "unknown"),
            "redistribution_status": source_meta.get("redistribution_status", "unknown"),
            "corpus_role": source_meta.get("corpus_role", "unknown"),
            "jurisdiction": source_meta.get("jurisdiction", "unknown"),
            "expected_relation_gain": source_meta.get("expected_relation_gain", "unknown"),
            "historical": False,
        }
        try:
            chunks, stats = chunk_file(path, corpus_dir, source_meta, args.chunk_size, args.min_chunk_chars)
            all_chunks.extend(chunks)
            included = stats["useful_chunks"] > 0
            parse_status = "ok" if included else "empty_text"
            documents.append(CandidateDocument(
                **common,
                included=included,
                parse_status=parse_status,
                loaded_documents=stats["loaded_documents"],
                raw_chunks=stats["raw_chunks"],
                useful_chunks=stats["useful_chunks"],
                filtered_short_chunks=stats["filtered_short_chunks"],
                filtered_boilerplate_chunks=stats["filtered_boilerplate_chunks"],
                error="" if included else "parsed successfully but produced no chunks above min_chunk_chars",
            ))
            print(f"{parse_status} {rel_path}: {stats['useful_chunks']} chunks")
        except Exception as exc:  # noqa: BLE001
            documents.append(CandidateDocument(
                **common,
                included=False,
                parse_status="error",
                loaded_documents=0,
                raw_chunks=0,
                useful_chunks=0,
                filtered_short_chunks=0,
                filtered_boilerplate_chunks=0,
                error=repr(exc),
            ))
            print(f"error {rel_path}: {exc}", file=sys.stderr)

    doc_rows = [asdict(doc) for doc in documents]
    dedup_stats = ensure_unique_chunk_ids(all_chunks)

    manifest = {
        "corpus_name": "legal_graph_rag_corpus_v2_1_candidates",
        "generated_at": generated_at,
        "corpus_dir": str(corpus_dir),
        "input_folders": list(INPUT_FOLDERS),
        "excluded_folders": list(EXCLUDED_FOLDERS),
        "chunking": {
            "library": "llama_index.core.node_parser.SentenceSplitter",
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap if args.chunk_overlap is not None else "llamaindex_default",
            "min_chunk_chars": args.min_chunk_chars,
        },
        "documents": doc_rows,
    }

    by_family: dict[str, dict[str, int]] = {}
    for doc in doc_rows:
        info = by_family.setdefault(doc["source_family"], {"documents": 0, "useful_chunks": 0})
        info["documents"] += 1
        info["useful_chunks"] += doc["useful_chunks"]

    report = {
        "summary": {
            "included_documents": sum(1 for doc in doc_rows if doc["included"]),
            "parsed_documents": sum(1 for doc in doc_rows if doc["parse_status"] == "ok"),
            "empty_text_documents": sum(1 for doc in doc_rows if doc["parse_status"] == "empty_text"),
            "failed_documents": sum(1 for doc in doc_rows if doc["parse_status"] == "error"),
            "total_loaded_documents": sum(doc["loaded_documents"] for doc in doc_rows),
            "raw_chunks": sum(doc["raw_chunks"] for doc in doc_rows),
            "useful_chunks": len(all_chunks),
            "filtered_short_chunks": sum(doc["filtered_short_chunks"] for doc in doc_rows),
            "filtered_boilerplate_chunks": sum(doc["filtered_boilerplate_chunks"] for doc in doc_rows),
            **dedup_stats,
        },
        "source_family_summary": by_family,
    }

    write_json(corpus_dir / "corpus_manifest_v2_1_candidates.json", manifest)
    write_json(corpus_dir / "chunking_report_v2_1_candidates.json", report)
    write_jsonl(corpus_dir / "all_chunks_candidates.jsonl", all_chunks)
    (corpus_dir / "chunking_report_v2_1_candidates.md").write_text(
        render_report(manifest, report),
        encoding="utf-8",
    )

    print(json.dumps(report["summary"], indent=2))
    return 0 if report["summary"]["failed_documents"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
