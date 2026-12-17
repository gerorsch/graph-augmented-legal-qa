"""Freeze Corpus v2 into manifest and full chunk artifacts.

Outputs:
  - data/corpus_new/corpus_manifest_v2.json
  - data/corpus_new/all_chunks.jsonl
  - data/corpus_new/chunking_report_v2.json
  - data/corpus_new/chunking_report_v2.md

The script intentionally parses one source file at a time so parse errors are
visible per document. It uses the same chunking parameters as the extraction
pipeline: LlamaIndex SentenceSplitter(chunk_size=512) with default overlap and
min_chunk_chars=200.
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


INPUT_FOLDERS = ("treatises", "primary_law")
EXCLUDED_FOLDERS = ("logs", "sample", "redundant")


@dataclass
class FrozenDocument:
    doc_id: str
    title: str
    local_path: str
    folder: str
    file_name: str
    file_ext: str
    file_size: int
    sha256: str
    mime_type: str
    source_family: str
    license_category: str
    corpus_role: str
    jurisdiction: str
    historical: bool
    included: bool
    parse_status: str
    loaded_documents: int
    raw_chunks: int
    useful_chunks: int
    filtered_short_chunks: int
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
    name = path.stem
    for prefix in (
        "cali_",
        "h2o_",
        "otl_",
        "opensuny_",
        "saylor_",
        "gutenberg_",
        "wikimedia_",
        "archive_",
        "eurlex_",
        "coe_",
        "legislation_uk_",
    ):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    return name.replace("_", " ").strip().title()


def source_family(path: Path) -> str:
    name = path.name.lower()
    if name.startswith("archive_us_constitution_annotated"):
        return "Congressional Research Service"
    if name.startswith("cali_"):
        return "CALI eLangdell"
    if name.startswith("h2o_"):
        return "H2O/Open Casebook"
    if name.startswith("otl_"):
        return "Open Textbook Library"
    if name.startswith("saylor_"):
        return "Saylor"
    if name.startswith("opensuny_"):
        return "Open SUNY"
    if name.startswith("gutenberg_"):
        return "Project Gutenberg"
    if name.startswith("wikimedia_"):
        return "Wikimedia Commons"
    if name.startswith("archive_"):
        return "Internet Archive/Open Library"
    if name.startswith("eurlex_"):
        return "EUR-Lex"
    if name.startswith("coe_"):
        return "Council of Europe"
    if name.startswith("legislation_uk_"):
        return "legislation.gov.uk"
    return "unknown"


def license_category(path: Path) -> str:
    name = path.name.lower()
    family = source_family(path)
    if family in {"Project Gutenberg", "Wikimedia Commons", "Internet Archive/Open Library"}:
        return "public-domain"
    if family in {"CALI eLangdell", "H2O/Open Casebook", "Open Textbook Library", "Saylor", "Open SUNY"}:
        return "open-license"
    if family in {"Congressional Research Service", "EUR-Lex", "Council of Europe", "legislation.gov.uk"}:
        return "official-primary-law"
    if "constitution" in name and "gutenberg" in name:
        return "public-domain"
    return "unknown"


def jurisdiction(path: Path) -> str:
    name = path.name.lower()
    if name.startswith("eurlex_"):
        return "EU"
    if name.startswith("coe_"):
        return "ECHR"
    if name.startswith("legislation_uk_"):
        return "UK"
    if "constitution_us" in name or "us_constitution" in name:
        return "US"
    if name.startswith(("cali_", "h2o_", "otl_", "saylor_", "opensuny_")):
        return "US/common-law"
    if name.startswith(("archive_", "wikimedia_", "gutenberg_")):
        return "historical common-law/US"
    return "mixed/unknown"


def corpus_role(path: Path, folder: str) -> str:
    if folder == "primary_law":
        return "primary_law"
    if source_family(path) in {"Project Gutenberg", "Wikimedia Commons", "Internet Archive/Open Library"}:
        return "historical_treatise"
    return "modern_doctrinal_source"


def is_historical(path: Path) -> bool:
    return source_family(path) in {
        "Project Gutenberg",
        "Wikimedia Commons",
        "Internet Archive/Open Library",
    }


def list_source_files(corpus_dir: Path) -> list[Path]:
    files: list[Path] = []
    text_replacements = preferred_text_replacements(corpus_dir)
    for folder in INPUT_FOLDERS:
        files.extend(
            p for p in (corpus_dir / folder).iterdir()
            if p.is_file() and p not in text_replacements
        )
    return sorted(files, key=lambda p: (p.parent.name, p.name.lower()))


def preferred_text_replacements(corpus_dir: Path) -> set[Path]:
    """Prefer same-stem OCR/plain text over a PDF when both are present."""
    replacements: set[Path] = set()
    for folder in INPUT_FOLDERS:
        root = corpus_dir / folder
        if not root.exists():
            continue
        for pdf_path in root.glob("*.pdf"):
            if pdf_path.with_suffix(".txt").exists():
                replacements.add(pdf_path)
    return replacements


def list_excluded_files(corpus_dir: Path) -> list[dict[str, Any]]:
    excluded: list[dict[str, Any]] = []
    for path in sorted(preferred_text_replacements(corpus_dir), key=lambda p: (p.parent.name, p.name.lower())):
        excluded.append({
            "local_path": str(path.relative_to(corpus_dir)),
            "folder": path.parent.name,
            "file_size": path.stat().st_size,
            "sha256": sha256_file(path),
            "reason": "excluded_preferred_ocr_text",
        })
    for folder in EXCLUDED_FOLDERS:
        root = corpus_dir / folder
        if not root.exists():
            continue
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            excluded.append({
                "local_path": str(path.relative_to(corpus_dir)),
                "folder": folder,
                "file_size": path.stat().st_size,
                "sha256": sha256_file(path),
                "reason": f"excluded_{folder}",
            })
    return excluded


def chunk_file(path: Path, chunk_size: int, min_chunk_chars: int) -> tuple[list[dict], dict[str, int]]:
    reader = SimpleDirectoryReader(input_files=[str(path)])
    documents = reader.load_data(num_workers=1)
    splitter = SentenceSplitter(chunk_size=chunk_size)
    nodes = splitter.get_nodes_from_documents(documents)

    chunks: list[dict] = []
    filtered_short = 0
    for node in nodes:
        doc_name = node.metadata.get("file_name", path.name)
        text = node.get_content().strip()
        if len(text) < min_chunk_chars:
            filtered_short += 1
            continue
        metadata = dict(node.metadata)
        metadata["corpus_v2_source_path"] = str(path)
        metadata["corpus_v2_source_folder"] = path.parent.name
        metadata["corpus_v2_source_family"] = source_family(path)
        metadata["corpus_v2_license_category"] = license_category(path)
        metadata["corpus_v2_corpus_role"] = corpus_role(path, path.parent.name)
        metadata["corpus_v2_jurisdiction"] = jurisdiction(path)
        metadata["corpus_v2_historical"] = is_historical(path)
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
    }
    return chunks, stats


def ensure_unique_chunk_ids(chunks: list[dict]) -> dict[str, int]:
    """Keep legacy IDs as base IDs, but publish globally unique chunk IDs."""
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
            f"{metadata.get('corpus_v2_source_path', '')}:"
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
        "# Corpus v2 Chunking Report",
        "",
        f"Generated: {manifest['generated_at']}",
        "",
        "## Parameters",
        "",
        f"- corpus_dir: `{manifest['corpus_dir']}`",
        f"- chunk_size: {manifest['chunking']['chunk_size']}",
        f"- chunk_overlap: {manifest['chunking']['chunk_overlap']}",
        f"- min_chunk_chars: {manifest['chunking']['min_chunk_chars']}",
        f"- input_folders: {', '.join(manifest['input_folders'])}",
        f"- excluded_folders: {', '.join(manifest['excluded_folders'])}",
        "",
        "## Summary",
        "",
        f"- included_documents: {report['summary']['included_documents']}",
        f"- parsed_documents: {report['summary']['parsed_documents']}",
        f"- empty_text_documents: {report['summary']['empty_text_documents']}",
        f"- failed_documents: {report['summary']['failed_documents']}",
        f"- total_loaded_documents: {report['summary']['total_loaded_documents']}",
        f"- raw_chunks: {report['summary']['raw_chunks']}",
        f"- useful_chunks: {report['summary']['useful_chunks']}",
        f"- filtered_short_chunks: {report['summary']['filtered_short_chunks']}",
        f"- duplicate_base_chunk_ids: {report['summary']['duplicate_base_chunk_ids']}",
        f"- rows_with_duplicate_base_chunk_id: {report['summary']['rows_with_duplicate_base_chunk_id']}",
        f"- duplicate_chunk_ids_after_dedup: {report['summary']['duplicate_chunk_ids_after_dedup']}",
        "",
        "## Documents",
        "",
        "| file | folder | source_family | license | role | jurisdiction | included | chunks | status |",
        "|---|---|---|---|---|---|---|---:|---|",
    ]
    for doc in manifest["documents"]:
        lines.append(
            f"| `{doc['file_name']}` | {doc['folder']} | {doc['source_family']} | "
            f"{doc['license_category']} | {doc['corpus_role']} | {doc['jurisdiction']} | "
            f"{doc['included']} | {doc['useful_chunks']} | {doc['parse_status']} |"
        )

    failed = [doc for doc in manifest["documents"] if doc["parse_status"] == "error"]
    if failed:
        lines.extend(["", "## Parse Errors", ""])
        for doc in failed:
            lines.append(f"- `{doc['file_name']}`: {doc['error']}")

    lines.extend([
        "",
        "## Source Families",
        "",
        "| source_family | documents | useful_chunks |",
        "|---|---:|---:|",
    ])
    for family, info in sorted(report["source_family_summary"].items()):
        lines.append(f"| {family} | {info['documents']} | {info['useful_chunks']} |")

    lines.extend([
        "",
        "## Excluded Files",
        "",
        "| file | reason |",
        "|---|---|",
    ])
    for row in manifest["excluded_files"]:
        lines.append(f"| `{row['local_path']}` | {row['reason']} |")

    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/corpus_new"))
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=None)
    parser.add_argument("--min-chunk-chars", type=int, default=200)
    args = parser.parse_args()

    corpus_dir = args.corpus_dir
    source_files = list_source_files(corpus_dir)
    generated_at = datetime.now(timezone.utc).isoformat()

    all_chunks: list[dict] = []
    documents: list[FrozenDocument] = []

    for path in source_files:
        folder = path.parent.name
        rel_path = path.relative_to(corpus_dir)
        common = {
            "doc_id": slug_from_path(path),
            "title": title_from_name(path),
            "local_path": str(rel_path),
            "folder": folder,
            "file_name": path.name,
            "file_ext": path.suffix.lower().lstrip("."),
            "file_size": path.stat().st_size,
            "sha256": sha256_file(path),
            "mime_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            "source_family": source_family(path),
            "license_category": license_category(path),
            "corpus_role": corpus_role(path, folder),
            "jurisdiction": jurisdiction(path),
            "historical": is_historical(path),
        }
        try:
            chunks, stats = chunk_file(path, args.chunk_size, args.min_chunk_chars)
            all_chunks.extend(chunks)
            included = stats["useful_chunks"] > 0
            parse_status = "ok" if included else "empty_text"
            documents.append(FrozenDocument(
                **common,
                included=included,
                parse_status=parse_status,
                loaded_documents=stats["loaded_documents"],
                raw_chunks=stats["raw_chunks"],
                useful_chunks=stats["useful_chunks"],
                filtered_short_chunks=stats["filtered_short_chunks"],
                error="" if included else "parsed successfully but produced no chunks above min_chunk_chars",
            ))
            print(f"{parse_status} {rel_path}: {stats['useful_chunks']} chunks")
        except Exception as exc:  # noqa: BLE001 - document parse errors are report data.
            documents.append(FrozenDocument(
                **common,
                included=False,
                parse_status="error",
                loaded_documents=0,
                raw_chunks=0,
                useful_chunks=0,
                filtered_short_chunks=0,
                error=repr(exc),
            ))
            print(f"error {rel_path}: {exc}", file=sys.stderr)

    doc_rows = [asdict(doc) for doc in documents]
    dedup_stats = ensure_unique_chunk_ids(all_chunks)
    chunk_id_counts = Counter(chunk["chunk_id"] for chunk in all_chunks)
    duplicate_chunk_ids_after_dedup = {
        cid: n for cid, n in chunk_id_counts.items() if n > 1
    }

    manifest = {
        "corpus_name": "legal_graph_rag_corpus_v2",
        "generated_at": generated_at,
        "corpus_dir": str(corpus_dir),
        "input_folders": list(INPUT_FOLDERS),
        "excluded_folders": list(EXCLUDED_FOLDERS),
        "chunking": {
            "library": "llama_index.core.node_parser.SentenceSplitter",
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.chunk_overlap if args.chunk_overlap is not None else "llamaindex_default",
            "min_chunk_chars": args.min_chunk_chars,
            "base_chunk_id": "md5(f'{doc_name}:{text[:200]}')[:12]",
            "chunk_id": (
                "base_chunk_id when globally unique; otherwise "
                "md5(f'{base_chunk_id}:{doc_name}:{source_path}:{global_index}:{text[:500]}')[:12]"
            ),
        },
        "documents": doc_rows,
        "excluded_files": list_excluded_files(corpus_dir),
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
            **dedup_stats,
        },
        "source_family_summary": by_family,
        "duplicate_chunk_ids_after_dedup": duplicate_chunk_ids_after_dedup,
    }

    write_json(corpus_dir / "corpus_manifest_v2.json", manifest)
    write_json(corpus_dir / "chunking_report_v2.json", report)
    write_jsonl(corpus_dir / "all_chunks.jsonl", all_chunks)
    (corpus_dir / "chunking_report_v2.md").write_text(
        render_report(manifest, report),
        encoding="utf-8",
    )

    print(json.dumps(report["summary"], indent=2))
    return 0 if report["summary"]["failed_documents"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
