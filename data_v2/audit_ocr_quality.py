"""Audit OCR/text quality for Corpus v2 historical Archive.org sources.

This script is a lightweight gate before Layer 3 extraction. It focuses on
same-stem OCR text replacements and other historical Archive.org text files,
computing cheap quality indicators and writing deterministic spot-check samples.

Outputs:
  - data/corpus_new/ocr_quality_audit_v2.json
  - data/corpus_new/ocr_quality_audit_v2.md
  - data/corpus_new/ocr_quality_spotcheck_v2.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_TARGET_PREFIXES = ("archive_",)
TOKEN_RE = re.compile(r"\b\S+\b")


@dataclass
class DocumentAudit:
    doc_name: str
    source_family: str
    corpus_role: str
    jurisdiction: str
    chunks: int = 0
    chars: int = 0
    tokens: int = 0
    short_lt_50_words: int = 0
    long_alpha_tokens: int = 0
    mixed_alnum_tokens: int = 0
    odd_tokens: int = 0
    suspicious_chunks: int = 0
    examples: list[str] = field(default_factory=list)

    def metrics(self) -> dict[str, Any]:
        token_denominator = max(self.tokens, 1)
        chunk_denominator = max(self.chunks, 1)
        return {
            **asdict(self),
            "avg_words_per_chunk": self.tokens / chunk_denominator,
            "chars_per_word": self.chars / token_denominator,
            "short_lt_50_words_rate": self.short_lt_50_words / chunk_denominator,
            "long_alpha_token_rate": self.long_alpha_tokens / token_denominator,
            "mixed_alnum_token_rate": self.mixed_alnum_tokens / token_denominator,
            "odd_token_rate": self.odd_tokens / token_denominator,
            "suspicious_chunk_rate": self.suspicious_chunks / chunk_denominator,
        }


def load_manifest(path: Path) -> dict[str, dict]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {
        doc["file_name"]: doc
        for doc in manifest["documents"]
        if doc.get("included", True)
    }


def clean_token(token: str) -> str:
    return token.strip(".,;:()[]{}'\"“”‘’")


def token_flags(token: str) -> tuple[bool, bool, bool]:
    cleaned = clean_token(token)
    has_alpha = any(ch.isalpha() for ch in cleaned)
    has_digit = any(ch.isdigit() for ch in cleaned)
    long_alpha = cleaned.isalpha() and len(cleaned) >= 24
    mixed_alnum = has_alpha and has_digit
    letters = sum(ch.isalpha() for ch in cleaned)
    nonletters = len(cleaned) - letters
    odd = len(cleaned) >= 8 and nonletters >= 3
    return long_alpha, mixed_alnum, odd


def is_target_doc(doc: dict, prefixes: tuple[str, ...]) -> bool:
    name = doc["file_name"].lower()
    if not name.endswith(".txt"):
        return False
    if not any(name.startswith(prefix) for prefix in prefixes):
        return False
    return doc.get("source_family") == "Internet Archive/Open Library"


def audit_chunks(
    chunks_path: Path,
    manifest_by_doc: dict[str, dict],
    sample_per_doc: int,
    seed: int,
    prefixes: tuple[str, ...],
) -> tuple[list[dict], list[dict]]:
    audits: dict[str, DocumentAudit] = {}
    samples_by_doc: dict[str, list[dict]] = defaultdict(list)
    rng = random.Random(seed)

    target_docs = {
        name: doc for name, doc in manifest_by_doc.items()
        if is_target_doc(doc, prefixes)
    }

    with chunks_path.open(encoding="utf-8") as fh:
        for line in fh:
            chunk = json.loads(line)
            doc_name = chunk["doc_name"]
            doc = target_docs.get(doc_name)
            if not doc:
                continue

            audit = audits.setdefault(
                doc_name,
                DocumentAudit(
                    doc_name=doc_name,
                    source_family=doc.get("source_family", ""),
                    corpus_role=doc.get("corpus_role", ""),
                    jurisdiction=doc.get("jurisdiction", ""),
                ),
            )
            text = chunk.get("text", "")
            tokens = TOKEN_RE.findall(text)

            long_alpha = mixed_alnum = odd = 0
            for token in tokens:
                is_long, is_mixed, is_odd = token_flags(token)
                long_alpha += int(is_long)
                mixed_alnum += int(is_mixed)
                odd += int(is_odd)
                cleaned = clean_token(token)
                if len(audit.examples) < 12 and (is_long or is_mixed or is_odd):
                    audit.examples.append(cleaned[:100])

            suspicious = (
                len(tokens) < 50
                or long_alpha >= 2
                or mixed_alnum / max(len(tokens), 1) > 0.05
                or odd / max(len(tokens), 1) > 0.02
            )

            audit.chunks += 1
            audit.chars += len(text)
            audit.tokens += len(tokens)
            audit.short_lt_50_words += int(len(tokens) < 50)
            audit.long_alpha_tokens += long_alpha
            audit.mixed_alnum_tokens += mixed_alnum
            audit.odd_tokens += odd
            audit.suspicious_chunks += int(suspicious)

            # Reservoir sample per document.
            sample = samples_by_doc[doc_name]
            seen = audit.chunks
            sample_record = {
                "doc_name": doc_name,
                "chunk_id": chunk["chunk_id"],
                "n_words": len(tokens),
                "n_chars": len(text),
                "suspicious": suspicious,
                "text_preview": text[:1200],
            }
            if len(sample) < sample_per_doc:
                sample.append(sample_record)
            else:
                j = rng.randrange(seen)
                if j < sample_per_doc:
                    sample[j] = sample_record

    audit_rows = [audit.metrics() for audit in sorted(audits.values(), key=lambda a: a.doc_name)]
    sample_rows = [
        row for doc_name in sorted(samples_by_doc)
        for row in samples_by_doc[doc_name]
    ]
    return audit_rows, sample_rows


def render_markdown(audits: list[dict], samples_path: Path) -> str:
    total_chunks = sum(row["chunks"] for row in audits)
    suspicious = sum(row["suspicious_chunks"] for row in audits)
    lines = [
        "# Corpus v2 OCR Quality Audit",
        "",
        "Scope: historical Archive.org OCR/plain-text files included in Corpus v2.",
        "",
        "## Summary",
        "",
        f"- audited_documents: {len(audits)}",
        f"- audited_chunks: {total_chunks:,}",
        f"- suspicious_chunks: {suspicious:,} ({suspicious / max(total_chunks, 1) * 100:.2f}%)",
        f"- spotcheck_samples: `{samples_path}`",
        "",
        "Heuristics are intentionally conservative. A suspicious chunk is not a failure;",
        "it is a candidate for human spot-checking before full LLM extraction.",
        "",
        "## Document Metrics",
        "",
        "| document | chunks | avg words/chunk | chars/word | <50 words | mixed alnum | odd tokens | suspicious chunks | examples |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in audits:
        examples = ", ".join(f"`{ex}`" for ex in row["examples"][:4])
        lines.append(
            f"| `{row['doc_name']}` | {row['chunks']:,} | "
            f"{row['avg_words_per_chunk']:.1f} | {row['chars_per_word']:.2f} | "
            f"{row['short_lt_50_words']} ({row['short_lt_50_words_rate'] * 100:.2f}%) | "
            f"{row['mixed_alnum_tokens']} ({row['mixed_alnum_token_rate'] * 100:.3f}%) | "
            f"{row['odd_tokens']} ({row['odd_token_rate'] * 100:.3f}%) | "
            f"{row['suspicious_chunks']} ({row['suspicious_chunk_rate'] * 100:.2f}%) | "
            f"{examples} |"
        )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "- `mixed alnum` captures OCR/citation tokens containing letters and digits.",
        "- `odd tokens` captures long tokens with several non-letter characters.",
        "- Remaining noise is expected in historical legal OCR, especially citations,",
        "  printer marks, footnotes, and archive headers.",
        "- The spot-check JSONL should be reviewed before running full Layer 3 extraction.",
        "",
    ])
    return "\n".join(lines)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-dir", type=Path, default=Path("data/corpus_new"))
    parser.add_argument("--sample-per-doc", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260504)
    parser.add_argument("--target-prefix", action="append", default=None)
    args = parser.parse_args()

    corpus_dir = args.corpus_dir
    prefixes = tuple(args.target_prefix or DEFAULT_TARGET_PREFIXES)
    manifest_path = corpus_dir / "corpus_manifest_v2.json"
    chunks_path = corpus_dir / "all_chunks.jsonl"
    samples_path = corpus_dir / "ocr_quality_spotcheck_v2.jsonl"

    manifest_by_doc = load_manifest(manifest_path)
    audits, samples = audit_chunks(
        chunks_path=chunks_path,
        manifest_by_doc=manifest_by_doc,
        sample_per_doc=args.sample_per_doc,
        seed=args.seed,
        prefixes=prefixes,
    )

    payload = {
        "corpus_dir": str(corpus_dir),
        "chunks_file": str(chunks_path),
        "manifest_file": str(manifest_path),
        "target_prefixes": prefixes,
        "sample_per_doc": args.sample_per_doc,
        "seed": args.seed,
        "documents": audits,
    }
    write_json(corpus_dir / "ocr_quality_audit_v2.json", payload)
    write_jsonl(samples_path, samples)
    (corpus_dir / "ocr_quality_audit_v2.md").write_text(
        render_markdown(audits, samples_path),
        encoding="utf-8",
    )

    print(json.dumps({
        "audited_documents": len(audits),
        "audited_chunks": sum(row["chunks"] for row in audits),
        "suspicious_chunks": sum(row["suspicious_chunks"] for row in audits),
        "samples": len(samples),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
