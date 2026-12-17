"""
Seleciona uma amostra estratificada de chunks para validar o novo corpus.

O objetivo e evitar que `--limit N` pegue apenas capa, sumario ou paginas
iniciais de um unico arquivo. O script chunka os diretorios informados,
agrupa por documento, remove boilerplate simples e salva:

  - all_chunks.jsonl: todos os chunks uteis materializados
  - sample_chunks.jsonl: amostra por documento para passar ao extrator
  - sample_report.md: contagens e IDs selecionados
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.extraction.triple_extractor import chunk_documents  # noqa: E402


BOILERPLATE_RE = re.compile(
    r"("
    r"creative commons|all rights reserved|copyright|isbn|"
    r"table of contents|contents\s*$|newsletter|subscribe|"
    r"project gutenberg|start of (the )?project gutenberg|"
    r"end of (the )?project gutenberg|"
    r"transcriber'?s note|cover image|front matter|"
    r"for sale by the superintendent|library of congress"
    r")",
    re.IGNORECASE,
)


def is_probable_boilerplate(text: str) -> bool:
    compact = " ".join(text.split())
    if BOILERPLATE_RE.search(compact):
        return True
    alpha = sum(ch.isalpha() for ch in compact)
    if compact and alpha / max(len(compact), 1) < 0.45:
        return True
    return False


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def select_sample(
    chunks: list[dict],
    per_doc: int,
    drop_first_per_doc: int,
    max_total: int | None,
    seed: int,
) -> tuple[list[dict], dict[str, dict]]:
    rng = random.Random(seed)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for chunk in chunks:
        grouped[chunk["doc_name"]].append(chunk)

    sample = []
    report: dict[str, dict] = {}
    for doc_name in sorted(grouped):
        doc_chunks = grouped[doc_name]
        after_drop = doc_chunks[drop_first_per_doc:] if drop_first_per_doc else doc_chunks
        candidates = [c for c in after_drop if not is_probable_boilerplate(c["text"])]
        if not candidates:
            candidates = after_drop or doc_chunks
        picked = rng.sample(candidates, min(per_doc, len(candidates)))
        picked.sort(key=lambda c: doc_chunks.index(c))
        report[doc_name] = {
            "total_chunks": len(doc_chunks),
            "candidate_chunks": len(candidates),
            "selected_chunks": len(picked),
            "selected_ids": [c["chunk_id"] for c in picked],
        }
        sample.extend(picked)

    if max_total is not None and len(sample) > max_total:
        capped = []
        by_doc = defaultdict(list)
        for chunk in sample:
            by_doc[chunk["doc_name"]].append(chunk)
        doc_names = sorted(by_doc)
        while len(capped) < max_total:
            progressed = False
            for doc_name in doc_names:
                if by_doc[doc_name] and len(capped) < max_total:
                    capped.append(by_doc[doc_name].pop(0))
                    progressed = True
            if not progressed:
                break
        sample = capped
        selected_by_id = {c["chunk_id"] for c in sample}
        for doc_report in report.values():
            doc_report["selected_ids"] = [
                cid for cid in doc_report["selected_ids"] if cid in selected_by_id
            ]
            doc_report["selected_chunks"] = len(doc_report["selected_ids"])

    return sample, report


def render_report(
    data_dirs: list[Path],
    all_chunks: list[dict],
    sample: list[dict],
    doc_report: dict[str, dict],
    args: argparse.Namespace,
) -> str:
    lines = [
        "# New Corpus Chunk Sample",
        "",
        "## Parameters",
        "",
        f"- data_dirs: {', '.join(str(p) for p in data_dirs)}",
        f"- chunk_size: {args.chunk_size}",
        f"- min_chunk_chars: {args.min_chunk_chars}",
        f"- per_doc: {args.per_doc}",
        f"- drop_first_per_doc: {args.drop_first_per_doc}",
        f"- max_total: {args.max_total}",
        f"- seed: {args.seed}",
        "",
        "## Summary",
        "",
        f"- total_chunks: {len(all_chunks)}",
        f"- sampled_chunks: {len(sample)}",
        f"- documents: {len(doc_report)}",
        "",
        "## Documents",
        "",
        "| document | total_chunks | candidate_chunks | selected_chunks | selected_ids |",
        "|---|---:|---:|---:|---|",
    ]
    for doc_name, info in doc_report.items():
        ids = ", ".join(info["selected_ids"])
        lines.append(
            f"| {doc_name} | {info['total_chunks']} | "
            f"{info['candidate_chunks']} | {info['selected_chunks']} | {ids} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--data-dir", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/corpus_new/sample"))
    parser.add_argument("--per-doc", type=int, default=4)
    parser.add_argument("--max-total", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--min-chunk-chars", type=int, default=200)
    parser.add_argument("--drop-first-per-doc", type=int, default=2)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_chunks = []
    for data_dir in args.data_dir:
        chunks = chunk_documents(
            data_dir,
            chunk_size=args.chunk_size,
            min_chunk_chars=args.min_chunk_chars,
        )
        for chunk in chunks:
            metadata = dict(chunk.get("metadata", {}))
            metadata["sample_source_dir"] = str(data_dir)
            chunk["metadata"] = metadata
        all_chunks.extend(chunks)

    sample, doc_report = select_sample(
        all_chunks,
        per_doc=args.per_doc,
        drop_first_per_doc=args.drop_first_per_doc,
        max_total=args.max_total,
        seed=args.seed,
    )

    write_jsonl(args.out_dir / "all_chunks.jsonl", all_chunks)
    write_jsonl(args.out_dir / "sample_chunks.jsonl", sample)
    (args.out_dir / "sample_report.md").write_text(
        render_report(args.data_dir, all_chunks, sample, doc_report, args),
        encoding="utf-8",
    )

    print(f"all_chunks={len(all_chunks)}")
    print(f"sample_chunks={len(sample)}")
    print(f"documents={len(doc_report)}")
    print(f"out_dir={args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
