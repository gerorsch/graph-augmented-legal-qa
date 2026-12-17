"""Create Corpus v2 extraction splits.

The stratified extraction sample showed that historical treatises have very low
triple yield with the current prompt/OCR pipeline. This script materializes a
two-phase extraction plan:

  - phase1_current_primary: modern doctrinal sources plus primary law
  - phase2_historical_treatise: historical treatises only

It writes JSONL chunk files and reports so the choice is reproducible.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS_FILE = REPO_ROOT / "data/corpus_new/all_chunks.jsonl"
DEFAULT_MANIFEST_FILE = REPO_ROOT / "data/corpus_new/corpus_manifest_v2.json"
DEFAULT_OUT_DIR = REPO_ROOT / "data/corpus_new/extraction_splits"

PHASE1_NAME = "phase1_current_primary"
PHASE2_NAME = "phase2_historical_treatise"


def load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {
        doc["file_name"]: doc
        for doc in manifest.get("documents", [])
        if doc.get("included", True)
    }


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                records.append(json.loads(line))
    return records


def metadata_value(
    chunk: dict[str, Any],
    doc: dict[str, Any],
    manifest_key: str,
    metadata_key: str,
    default: Any = "",
) -> Any:
    metadata = chunk.get("metadata", {})
    return metadata.get(metadata_key, doc.get(manifest_key, default))


def chunk_context(
    chunk: dict[str, Any],
    manifest_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    doc_name = chunk.get("doc_name", "")
    doc = manifest_by_name.get(doc_name, {})
    return {
        "doc_name": doc_name,
        "title": doc.get("title", doc_name),
        "source_family": metadata_value(
            chunk, doc, "source_family", "corpus_v2_source_family", "unknown"
        ),
        "corpus_role": metadata_value(
            chunk, doc, "corpus_role", "corpus_v2_corpus_role", "unknown"
        ),
        "jurisdiction": metadata_value(
            chunk, doc, "jurisdiction", "corpus_v2_jurisdiction", "unknown"
        ),
        "historical": bool(metadata_value(
            chunk, doc, "historical", "corpus_v2_historical", False
        )),
    }


def assign_split(context: dict[str, Any]) -> str:
    role = context["corpus_role"]
    if role in {"modern_doctrinal_source", "primary_law"}:
        return PHASE1_NAME
    if role == "historical_treatise":
        return PHASE2_NAME
    return "excluded_unknown_role"


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def counter_to_dict(counter: Counter[str]) -> dict[str, int]:
    return dict(sorted(counter.items(), key=lambda item: (-item[1], item[0])))


def summarize_split(
    name: str,
    chunks: list[dict[str, Any]],
    contexts: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    by_doc: dict[str, int] = Counter(chunk["doc_name"] for chunk in chunks)
    doc_rows = []
    for doc_name, count in sorted(by_doc.items(), key=lambda item: (-item[1], item[0])):
        ctx = contexts[doc_name]
        doc_rows.append({
            "doc_name": doc_name,
            "title": ctx["title"],
            "source_family": ctx["source_family"],
            "corpus_role": ctx["corpus_role"],
            "jurisdiction": ctx["jurisdiction"],
            "historical": ctx["historical"],
            "chunks": count,
        })

    return {
        "split_name": name,
        "chunks": len(chunks),
        "documents": len(by_doc),
        "distributions": {
            "source_family": counter_to_dict(Counter(row["source_family"] for row in doc_rows for _ in range(row["chunks"]))),
            "corpus_role": counter_to_dict(Counter(row["corpus_role"] for row in doc_rows for _ in range(row["chunks"]))),
            "jurisdiction": counter_to_dict(Counter(row["jurisdiction"] for row in doc_rows for _ in range(row["chunks"]))),
            "historical": counter_to_dict(Counter(("historical" if row["historical"] else "current") for row in doc_rows for _ in range(row["chunks"]))),
        },
        "documents_detail": doc_rows,
    }


def render_distribution(title: str, rows: dict[str, int], total: int) -> list[str]:
    lines = [
        f"### {title}",
        "",
        "| value | chunks | % |",
        "|---|---:|---:|",
    ]
    for key, count in rows.items():
        lines.append(f"| `{key}` | {count:,} | {count / max(total, 1) * 100:.1f}% |")
    lines.append("")
    return lines


def render_split_report(
    summary: dict[str, Any],
    chunks_path: Path,
    output_dir: str,
) -> str:
    total = summary["chunks"]
    rel_chunks_path = relative_path(chunks_path)
    lines = [
        f"## {summary['split_name']}",
        "",
        f"- chunks_file: `{rel_chunks_path}`",
        f"- chunks: {total:,}",
        f"- documents: {summary['documents']:,}",
        "",
    ]
    lines.extend(render_distribution("Corpus Role", summary["distributions"]["corpus_role"], total))
    lines.extend(render_distribution("Source Family", summary["distributions"]["source_family"], total))
    lines.extend(render_distribution("Jurisdiction", summary["distributions"]["jurisdiction"], total))
    lines.extend(render_distribution("Historical Flag", summary["distributions"]["historical"], total))
    lines.extend([
        "### Extraction Command",
        "",
        "```bash",
        "uv run python -m src.extraction.triple_extractor \\",
        f"  --chunks-file {rel_chunks_path} \\",
        f"  --output-dir {output_dir} \\",
        "  --llm-backend openai \\",
        "  --llm-model gpt-4o-mini",
        "```",
        "",
        "### Largest Documents",
        "",
        "| document | source_family | role | jurisdiction | historical | chunks |",
        "|---|---|---|---|---:|---:|",
    ])
    for row in summary["documents_detail"][:20]:
        lines.append(
            f"| `{row['doc_name']}` | {row['source_family']} | "
            f"{row['corpus_role']} | {row['jurisdiction']} | "
            f"{str(row['historical']).lower()} | {row['chunks']:,} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_report(
    summaries: dict[str, dict[str, Any]],
    chunks_paths: dict[str, Path],
    chunks_file: Path,
    manifest_file: Path,
) -> str:
    lines = [
        "# Corpus v2 Extraction Splits",
        "",
        "The stratified 1,000-chunk extraction showed that historical treatises",
        "produce very low triple yield with the current extraction prompt. This",
        "split keeps the main extraction focused on modern doctrinal sources and",
        "primary law, while preserving historical treatises for a separate pass.",
        "",
        "## Inputs",
        "",
        f"- chunks_file: `{relative_path(chunks_file)}`",
        f"- manifest_file: `{relative_path(manifest_file)}`",
        "",
        "## Summary",
        "",
        "| split | chunks | documents |",
        "|---|---:|---:|",
    ]
    for name, summary in summaries.items():
        lines.append(f"| `{name}` | {summary['chunks']:,} | {summary['documents']:,} |")
    lines.append("")

    phase_outputs = {
        PHASE1_NAME: "data/processed/triples_corpus_v2_phase1_current_primary",
        PHASE2_NAME: "data/processed/triples_corpus_v2_phase2_historical_treatise",
    }
    for name, summary in summaries.items():
        lines.append(render_split_report(summary, chunks_paths[name], phase_outputs[name]))
    return "\n".join(lines)


def relative_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def create_splits(
    chunks: list[dict[str, Any]],
    manifest_by_name: dict[str, dict[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    splits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    contexts_by_doc: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        context = chunk_context(chunk, manifest_by_name)
        contexts_by_doc.setdefault(context["doc_name"], context)
        splits[assign_split(context)].append(chunk)
    return dict(splits), contexts_by_doc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--chunks-file", type=Path, default=DEFAULT_CHUNKS_FILE)
    parser.add_argument("--manifest-file", type=Path, default=DEFAULT_MANIFEST_FILE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_by_name = load_manifest(args.manifest_file)
    chunks = iter_jsonl(args.chunks_file)
    splits, contexts_by_doc = create_splits(chunks, manifest_by_name)

    summaries: dict[str, dict[str, Any]] = {}
    chunks_paths: dict[str, Path] = {}
    for name in (PHASE1_NAME, PHASE2_NAME):
        split_chunks = splits.get(name, [])
        chunks_path = args.out_dir / f"{name}_chunks.jsonl"
        summary_path = args.out_dir / f"{name}_summary.json"
        write_jsonl(chunks_path, split_chunks)
        summary = summarize_split(name, split_chunks, contexts_by_doc)
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summaries[name] = summary
        chunks_paths[name] = chunks_path

    if splits.get("excluded_unknown_role"):
        excluded_path = args.out_dir / "excluded_unknown_role_chunks.jsonl"
        write_jsonl(excluded_path, splits["excluded_unknown_role"])

    report_path = args.out_dir / "extraction_splits_report.md"
    report_path.write_text(
        render_report(summaries, chunks_paths, args.chunks_file, args.manifest_file),
        encoding="utf-8",
    )

    for name, summary in summaries.items():
        print(f"{name}_chunks={summary['chunks']}")
        print(f"{name}_documents={summary['documents']}")
    print(f"report_file={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
