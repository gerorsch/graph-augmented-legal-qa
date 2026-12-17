"""Select a stratified extraction sample from frozen Corpus v2 chunks.

The extractor's ``--limit N`` option reads the first N chunks in file order,
which can overrepresent a large early document such as CONAN. This script
builds a deterministic validation sample from ``data/corpus_new/all_chunks.jsonl``
using Corpus v2 metadata and per-document caps.

Outputs:
  - data/corpus_new/sample/stratified_<N>_chunks.jsonl
  - data/corpus_new/sample/stratified_<N>_summary.json
  - data/corpus_new/sample/stratified_<N>_report.md
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHUNKS_FILE = REPO_ROOT / "data/corpus_new/all_chunks.jsonl"
DEFAULT_MANIFEST_FILE = REPO_ROOT / "data/corpus_new/corpus_manifest_v2.json"
DEFAULT_OUT_DIR = REPO_ROOT / "data/corpus_new/sample"

BOILERPLATE_RE = re.compile(
    r"("
    r"all rights reserved|copyright notice|isbn|table of contents|contents\s*$|"
    r"project gutenberg|start of (the )?project gutenberg|"
    r"end of (the )?project gutenberg|transcriber'?s note|"
    r"cover image|front matter|for sale by the superintendent|"
    r"library of congress|blank page|intentionally left blank"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DocInfo:
    doc_name: str
    title: str
    source_family: str
    corpus_role: str
    jurisdiction: str
    historical: bool
    total_chunks: int
    candidate_chunks: int
    stratum: str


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
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            record["_global_index"] = line_no - 1
            records.append(record)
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


def normalized_doc_metadata(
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


def is_probable_boilerplate(text: str) -> bool:
    compact = " ".join(text.split())
    if not compact:
        return True
    if BOILERPLATE_RE.search(compact):
        return True
    alpha = sum(ch.isalpha() for ch in compact)
    if alpha / max(len(compact), 1) < 0.45:
        return True
    return False


def stratum_name(metadata: dict[str, Any], fields: list[str]) -> str:
    values = []
    for field in fields:
        value = metadata.get(field, "unknown")
        if isinstance(value, bool):
            value = "historical" if value else "current"
        values.append(f"{field}={value}")
    return " | ".join(values)


def build_candidate_pools(
    chunks: list[dict[str, Any]],
    manifest_by_name: dict[str, dict[str, Any]],
    stratify_by: list[str],
    drop_first_per_doc: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]], dict[str, DocInfo]]:
    all_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        all_by_doc[chunk["doc_name"]].append(chunk)

    candidates_by_doc: dict[str, list[dict[str, Any]]] = {}
    doc_info: dict[str, DocInfo] = {}

    for doc_name, doc_chunks in sorted(all_by_doc.items()):
        for doc_index, chunk in enumerate(doc_chunks):
            chunk["_doc_index"] = doc_index

        after_drop = doc_chunks[drop_first_per_doc:] if drop_first_per_doc else doc_chunks
        candidates = [c for c in after_drop if not is_probable_boilerplate(c.get("text", ""))]
        if not candidates:
            candidates = after_drop or doc_chunks

        meta = normalized_doc_metadata(doc_chunks[0], manifest_by_name)
        stratum = stratum_name(meta, stratify_by)
        candidates_by_doc[doc_name] = candidates
        doc_info[doc_name] = DocInfo(
            doc_name=doc_name,
            title=meta["title"],
            source_family=meta["source_family"],
            corpus_role=meta["corpus_role"],
            jurisdiction=meta["jurisdiction"],
            historical=meta["historical"],
            total_chunks=len(doc_chunks),
            candidate_chunks=len(candidates),
            stratum=stratum,
        )

    return all_by_doc, candidates_by_doc, doc_info


def allocate_slots(
    total_slots: int,
    keys: list[str],
    weights: dict[str, int],
    capacities: dict[str, int],
) -> dict[str, int]:
    """Largest-remainder allocation with hard capacities."""
    allocations = {key: 0 for key in keys}
    remaining = total_slots
    active = [key for key in keys if capacities.get(key, 0) > 0 and weights.get(key, 0) > 0]

    while remaining > 0 and active:
        total_weight = sum(weights[key] for key in active)
        if total_weight <= 0:
            break

        floors: dict[str, int] = {}
        remainders: list[tuple[float, str]] = []
        distributed = 0
        for key in active:
            ideal = remaining * weights[key] / total_weight
            add = min(capacities[key] - allocations[key], math.floor(ideal))
            floors[key] = max(add, 0)
            distributed += floors[key]
            remainders.append((ideal - math.floor(ideal), key))

        if distributed == 0:
            remainders.sort(reverse=True)
            progressed = False
            for _, key in remainders:
                if allocations[key] < capacities[key]:
                    allocations[key] += 1
                    remaining -= 1
                    progressed = True
                    break
            if not progressed:
                break
        else:
            for key, add in floors.items():
                allocations[key] += add
            remaining -= distributed

        active = [key for key in active if allocations[key] < capacities[key]]

    return allocations


def select_chunks_for_doc(
    candidates: list[dict[str, Any]],
    n: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if n <= 0:
        return []
    if n >= len(candidates):
        picked = list(candidates)
    else:
        picked = rng.sample(candidates, n)
    return sorted(picked, key=lambda c: c["_doc_index"])


def sample_chunks(
    chunks: list[dict[str, Any]],
    manifest_by_name: dict[str, dict[str, Any]],
    sample_size: int,
    max_per_doc: int,
    min_per_doc: int,
    drop_first_per_doc: int,
    stratify_by: list[str],
    seed: int,
    sample_name: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(seed)
    _, candidates_by_doc, doc_info = build_candidate_pools(
        chunks=chunks,
        manifest_by_name=manifest_by_name,
        stratify_by=stratify_by,
        drop_first_per_doc=drop_first_per_doc,
    )

    doc_names = sorted(candidates_by_doc)
    capacities = {
        doc_name: min(max_per_doc, len(candidates_by_doc[doc_name]))
        for doc_name in doc_names
    }
    total_capacity = sum(capacities.values())
    target_size = min(sample_size, total_capacity)

    allocations = {doc_name: 0 for doc_name in doc_names}
    if min_per_doc > 0 and target_size >= sum(min(min_per_doc, capacities[d]) for d in doc_names):
        for doc_name in doc_names:
            allocations[doc_name] = min(min_per_doc, capacities[doc_name])

    remaining = target_size - sum(allocations.values())
    if remaining > 0:
        strata_to_docs: dict[str, list[str]] = defaultdict(list)
        for doc_name in doc_names:
            strata_to_docs[doc_info[doc_name].stratum].append(doc_name)

        stratum_keys = sorted(strata_to_docs)
        stratum_weights = {
            stratum: sum(max(len(candidates_by_doc[d]) - allocations[d], 0) for d in docs)
            for stratum, docs in strata_to_docs.items()
        }
        stratum_capacities = {
            stratum: sum(max(capacities[d] - allocations[d], 0) for d in docs)
            for stratum, docs in strata_to_docs.items()
        }
        stratum_slots = allocate_slots(
            remaining,
            stratum_keys,
            stratum_weights,
            stratum_capacities,
        )

        for stratum, slots in stratum_slots.items():
            docs = sorted(strata_to_docs[stratum])
            doc_weights = {
                doc_name: max(len(candidates_by_doc[doc_name]) - allocations[doc_name], 0)
                for doc_name in docs
            }
            doc_capacities = {
                doc_name: max(capacities[doc_name] - allocations[doc_name], 0)
                for doc_name in docs
            }
            extra = allocate_slots(slots, docs, doc_weights, doc_capacities)
            for doc_name, add in extra.items():
                allocations[doc_name] += add

    selected: list[dict[str, Any]] = []
    for doc_name in doc_names:
        selected.extend(select_chunks_for_doc(candidates_by_doc[doc_name], allocations[doc_name], rng))

    rng.shuffle(selected)
    for rank, chunk in enumerate(selected):
        metadata = dict(chunk.get("metadata", {}))
        metadata["stratified_sample_name"] = sample_name
        metadata["stratified_sample_rank"] = rank
        metadata["stratified_sample_stratum"] = doc_info[chunk["doc_name"]].stratum
        chunk["metadata"] = metadata

    summary = build_summary(
        chunks=chunks,
        selected=selected,
        candidates_by_doc=candidates_by_doc,
        doc_info=doc_info,
        allocations=allocations,
        sample_size=sample_size,
        target_size=target_size,
        max_per_doc=max_per_doc,
        min_per_doc=min_per_doc,
        drop_first_per_doc=drop_first_per_doc,
        stratify_by=stratify_by,
        seed=seed,
        sample_name=sample_name,
    )
    return selected, summary


def clean_for_output(chunk: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in chunk.items()
        if not key.startswith("_")
    }


def build_summary(
    chunks: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    candidates_by_doc: dict[str, list[dict[str, Any]]],
    doc_info: dict[str, DocInfo],
    allocations: dict[str, int],
    sample_size: int,
    target_size: int,
    max_per_doc: int,
    min_per_doc: int,
    drop_first_per_doc: int,
    stratify_by: list[str],
    seed: int,
    sample_name: str,
) -> dict[str, Any]:
    selected_by_doc = Counter(chunk["doc_name"] for chunk in selected)
    selected_by_stratum = Counter(doc_info[chunk["doc_name"]].stratum for chunk in selected)

    doc_rows = []
    for doc_name in sorted(doc_info):
        info = doc_info[doc_name]
        selected_count = selected_by_doc[doc_name]
        doc_rows.append({
            "doc_name": doc_name,
            "title": info.title,
            "source_family": info.source_family,
            "corpus_role": info.corpus_role,
            "jurisdiction": info.jurisdiction,
            "historical": info.historical,
            "stratum": info.stratum,
            "total_chunks": info.total_chunks,
            "candidate_chunks": info.candidate_chunks,
            "selected_chunks": selected_count,
            "allocation": allocations[doc_name],
            "selected_rate_within_doc": selected_count / max(info.total_chunks, 1),
        })

    stratum_rows = []
    for stratum in sorted({info.stratum for info in doc_info.values()}):
        docs = [info for info in doc_info.values() if info.stratum == stratum]
        total_chunks = sum(info.total_chunks for info in docs)
        candidate_chunks = sum(info.candidate_chunks for info in docs)
        selected_chunks = selected_by_stratum[stratum]
        stratum_rows.append({
            "stratum": stratum,
            "documents": len(docs),
            "total_chunks": total_chunks,
            "candidate_chunks": candidate_chunks,
            "selected_chunks": selected_chunks,
            "selected_rate_within_stratum": selected_chunks / max(total_chunks, 1),
        })

    return {
        "sample_name": sample_name,
        "sample_size_requested": sample_size,
        "sample_size_selected": len(selected),
        "sample_size_effective_target": target_size,
        "input_chunks": len(chunks),
        "candidate_chunks": sum(len(v) for v in candidates_by_doc.values()),
        "documents": len(doc_info),
        "strata": len(stratum_rows),
        "parameters": {
            "max_per_doc": max_per_doc,
            "min_per_doc": min_per_doc,
            "drop_first_per_doc": drop_first_per_doc,
            "stratify_by": stratify_by,
            "seed": seed,
        },
        "distributions": build_distribution_counters(doc_rows),
        "strata_detail": stratum_rows,
        "documents_detail": doc_rows,
    }


def build_distribution_counters(doc_rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    counters: dict[str, Counter[str]] = {
        "source_family": Counter(),
        "corpus_role": Counter(),
        "jurisdiction": Counter(),
        "historical": Counter(),
    }
    for row in doc_rows:
        selected = row["selected_chunks"]
        counters["source_family"][row["source_family"]] += selected
        counters["corpus_role"][row["corpus_role"]] += selected
        counters["jurisdiction"][row["jurisdiction"]] += selected
        counters["historical"]["historical" if row["historical"] else "current"] += selected
    return {key: dict(counter) for key, counter in counters.items()}


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(clean_for_output(record), ensure_ascii=False) + "\n")


def render_counter_table(title: str, counter: dict[str, int], total: int) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| value | selected_chunks | % |",
        "|---|---:|---:|",
    ]
    for key, value in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| `{key}` | {value:,} | {value / max(total, 1) * 100:.1f}% |")
    lines.append("")
    return lines


def render_report(
    summary: dict[str, Any],
    chunks_file: Path,
    manifest_file: Path,
    sample_file: Path,
    summary_file: Path,
) -> str:
    total = summary["sample_size_selected"]
    sample_rel = relative_path_for_report(sample_file)
    lines = [
        f"# Stratified Extraction Sample: {summary['sample_name']}",
        "",
        "## Files",
        "",
        f"- chunks_file: `{chunks_file}`",
        f"- manifest_file: `{manifest_file}`",
        f"- sample_file: `{sample_file}`",
        f"- summary_file: `{summary_file}`",
        "",
        "## Summary",
        "",
        f"- input_chunks: {summary['input_chunks']:,}",
        f"- candidate_chunks_after_filters: {summary['candidate_chunks']:,}",
        f"- selected_chunks: {total:,}",
        f"- documents_covered: {summary['documents']:,}",
        f"- strata_covered: {summary['strata']:,}",
        f"- max_per_doc: {summary['parameters']['max_per_doc']}",
        f"- min_per_doc: {summary['parameters']['min_per_doc']}",
        f"- drop_first_per_doc: {summary['parameters']['drop_first_per_doc']}",
        f"- stratify_by: {', '.join(summary['parameters']['stratify_by'])}",
        f"- seed: {summary['parameters']['seed']}",
        "",
    ]

    for title, counter in (
        ("Distribution By Source Family", summary["distributions"]["source_family"]),
        ("Distribution By Corpus Role", summary["distributions"]["corpus_role"]),
        ("Distribution By Jurisdiction", summary["distributions"]["jurisdiction"]),
        ("Distribution By Historical Flag", summary["distributions"]["historical"]),
    ):
        lines.extend(render_counter_table(title, counter, total))

    lines.extend([
        "## Top Documents By Selected Chunks",
        "",
        "| document | source_family | role | jurisdiction | historical | total_chunks | candidates | selected |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ])
    top_docs = sorted(
        summary["documents_detail"],
        key=lambda row: (-row["selected_chunks"], row["doc_name"]),
    )[:25]
    for row in top_docs:
        lines.append(
            f"| `{row['doc_name']}` | {row['source_family']} | {row['corpus_role']} | "
            f"{row['jurisdiction']} | {str(row['historical']).lower()} | "
            f"{row['total_chunks']:,} | {row['candidate_chunks']:,} | {row['selected_chunks']:,} |"
        )

    lines.extend([
        "",
        "## Recommended Extraction Command",
        "",
        "From the repository root (`legal-graph-rag`):",
        "",
        "```bash",
        "uv run python -m src.extraction.triple_extractor \\",
        f"  --chunks-file {sample_rel} \\",
        f"  --output-dir data/processed/triples_corpus_v2_{summary['sample_name']} \\",
        "  --llm-backend openai \\",
        "  --llm-model gpt-4o-mini",
        "```",
        "",
    ])
    return "\n".join(lines)


def relative_path_for_report(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def parse_fields(value: str) -> list[str]:
    fields = [part.strip() for part in value.split(",") if part.strip()]
    allowed = {"source_family", "corpus_role", "jurisdiction", "historical"}
    invalid = [field for field in fields if field not in allowed]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"Invalid stratification fields: {', '.join(invalid)}"
        )
    return fields


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--chunks-file", type=Path, default=DEFAULT_CHUNKS_FILE)
    parser.add_argument("--manifest-file", type=Path, default=DEFAULT_MANIFEST_FILE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--sample-name", default=None)
    parser.add_argument("--max-per-doc", type=int, default=40)
    parser.add_argument("--min-per-doc", type=int, default=5)
    parser.add_argument("--drop-first-per-doc", type=int, default=2)
    parser.add_argument(
        "--stratify-by",
        type=parse_fields,
        default=parse_fields("corpus_role,source_family,jurisdiction,historical"),
        help="Comma-separated subset of: corpus_role,source_family,jurisdiction,historical",
    )
    parser.add_argument("--seed", type=int, default=20260505)
    args = parser.parse_args()

    if args.sample_size <= 0:
        raise SystemExit("--sample-size must be positive")
    if args.max_per_doc <= 0:
        raise SystemExit("--max-per-doc must be positive")
    if args.min_per_doc < 0:
        raise SystemExit("--min-per-doc cannot be negative")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sample_name = args.sample_name or f"stratified_{args.sample_size}"
    sample_file = args.out_dir / f"{sample_name}_chunks.jsonl"
    summary_file = args.out_dir / f"{sample_name}_summary.json"
    report_file = args.out_dir / f"{sample_name}_report.md"

    manifest_by_name = load_manifest(args.manifest_file)
    chunks = iter_jsonl(args.chunks_file)
    selected, summary = sample_chunks(
        chunks=chunks,
        manifest_by_name=manifest_by_name,
        sample_size=args.sample_size,
        max_per_doc=args.max_per_doc,
        min_per_doc=args.min_per_doc,
        drop_first_per_doc=args.drop_first_per_doc,
        stratify_by=args.stratify_by,
        seed=args.seed,
        sample_name=sample_name,
    )

    write_jsonl(sample_file, selected)
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report_file.write_text(
        render_report(summary, args.chunks_file, args.manifest_file, sample_file, summary_file),
        encoding="utf-8",
    )

    print(f"input_chunks={summary['input_chunks']}")
    print(f"candidate_chunks={summary['candidate_chunks']}")
    print(f"selected_chunks={summary['sample_size_selected']}")
    print(f"documents={summary['documents']}")
    print(f"strata={summary['strata']}")
    print(f"sample_file={sample_file}")
    print(f"report_file={report_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
