"""
Build Layer 2 (Clean Legal KG) — Semana 2 do plano de publicação.

Aplica normalização e deduplicação **com rastreabilidade** sobre Layer 1:

1. PDF-level dedup: usa corpus_manifest.json para identificar pares duplicados
   por SHA256; descarta chunks e triples sourced em PDFs duplicate.
2. Chunk content-level dedup: hash SHA256 do texto canônico (após strip);
   agrupa chunks com mesmo conteúdo; escolhe um canonical (alfabético).
3. Entity normalization tipada:
   - Case: usa _normalize_case_name existente (entity_preextractor)
   - Statute: regex para "Article N" ↔ "art N", "Section" ↔ "§"
   - Court: alias resolution via KNOWN_COURTS
   - Generic: lowercase + whitespace collapse
4. Filter noisy entities: AMBIGUOUS_ENTITY_NAMES + len < 3.
5. Triple dedup: triplas canônicas (subj_canon, rel, obj_canon) com evidências agregadas.
6. cleaning_report.md: stats before/after, distribution shifts, exemplos de alias.

Output em data/releases/legal_kg_v1/layer2_clean/:
    clean_triples.jsonl
    entity_aliases.jsonl
    chunk_aliases.jsonl
    cleaning_report.md

Uso:
    python scripts/build_layer2.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.extraction.entity_preextractor import KNOWN_COURTS, _normalize_case_name
from src.rag.graph_store import AMBIGUOUS_ENTITY_NAMES

DATASET_VERSION = "legal_kg_v3"
RELEASE_DIR = config.PROJECT_ROOT / "data" / "releases" / DATASET_VERSION


# ═══════════════════════════════════════════════════════════════════
# Entity normalization
# ═══════════════════════════════════════════════════════════════════

def normalize_generic(name: str) -> str:
    """Lowercase + whitespace collapse + strip trailing punct."""
    n = name.strip().lower()
    n = re.sub(r"[-–—_]", " ", n)
    n = re.sub(r"\s+", " ", n)
    n = n.rstrip(",;:")
    return n


def normalize_statute(name: str) -> str:
    """
    Normaliza referências a statutes/articles para forma canônica.

    Regras:
    - lowercase + whitespace collapse
    - "article", "art.", "Art" → "art"
    - "section", "sec.", "Sec." → "§" (símbolo unicode é menor e canônico)
    - remove "of the" entre numero e jurisdição: "art 6 of the eu" → "art 6 eu"
    - remove pontuação trailing
    """
    n = normalize_generic(name)
    # article/art/art. → art
    n = re.sub(r"\b(?:article|art\.?)\b", "art", n)
    # section/sec/sec. → §
    n = re.sub(r"\b(?:section|sec\.?)\b", "§", n)
    # "art N of the YYY" → "art N yyy"
    n = re.sub(r"(art\s+\d+(?:\(\d+\))?)\s+of\s+the\s+", r"\1 ", n)
    # "art N of YYY" (sem the) → "art N yyy"
    n = re.sub(r"(art\s+\d+(?:\(\d+\))?)\s+of\s+", r"\1 ", n)
    # múltiplos espaços e final
    n = re.sub(r"\s+", " ", n).strip()
    n = n.rstrip(".,;:")
    return n


def normalize_court(name: str) -> str:
    """Resolve para forma canônica via KNOWN_COURTS quando possível."""
    n = normalize_generic(name)
    # Match contra padrões conhecidos
    for pattern, (canonical_name, _authority) in KNOWN_COURTS.items():
        if pattern in n:
            return normalize_generic(canonical_name)
    return n


def normalize_case(name: str) -> str:
    """Reusa _normalize_case_name do entity_preextractor."""
    n = _normalize_case_name(name)
    n = normalize_generic(n)  # lowercase + whitespace
    return n


def normalize_entity(entity_type: str, entity_name: str) -> str:
    """Dispatch por tipo. Retorna nome canônico."""
    if entity_type == "Case":
        return normalize_case(entity_name)
    elif entity_type == "Statute":
        return normalize_statute(entity_name)
    elif entity_type == "Court":
        return normalize_court(entity_name)
    elif entity_type == "DocChunk":
        return entity_name  # chunk_id já é canônico
    else:
        return normalize_generic(entity_name)


# ═══════════════════════════════════════════════════════════════════
# Filtering noisy entities
# ═══════════════════════════════════════════════════════════════════

def is_noisy_entity(entity_type: str, name_normalized: str) -> str | None:
    """Retorna razão pra filtrar (ou None se OK)."""
    if entity_type == "DocChunk":
        return None  # chunks nunca filtrados aqui
    if len(name_normalized) < 3:
        return "too_short"
    if name_normalized in AMBIGUOUS_ENTITY_NAMES:
        return "ambiguous_stopword"
    # Numeric-only (ex: "1997")
    if name_normalized.isdigit():
        return "numeric_only"
    # Empty after normalization
    if not name_normalized.strip():
        return "empty_after_norm"
    return None


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def text_content_hash(text: str) -> str:
    """Hash do conteúdo textual canônico (whitespace-normalizado)."""
    canon = re.sub(r"\s+", " ", text.strip())
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]


def write_jsonl(path: Path, items):
    with path.open("w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def resolve_project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else config.PROJECT_ROOT / p


# ═══════════════════════════════════════════════════════════════════
# Pipeline
# ═══════════════════════════════════════════════════════════════════

def main():
    global DATASET_VERSION

    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", default=None)
    parser.add_argument("--dataset-version", default=DATASET_VERSION)
    args = parser.parse_args()

    DATASET_VERSION = args.dataset_version
    release = resolve_project_path(args.release_dir) if args.release_dir else (
        config.PROJECT_ROOT / "data" / "releases" / DATASET_VERSION
    )
    layer1 = release / "layer1_raw"
    layer2 = release / "layer2_clean"
    layer2.mkdir(parents=True, exist_ok=True)

    print(f"=== Building Layer 2 → {layer2} ===\n")

    # ─── Load Layer 1 ───
    print("[1/6] Loading Layer 1...")
    manifest = json.loads((release / "corpus_manifest.json").read_text())
    chunks = [json.loads(l) for l in (layer1 / "chunks.jsonl").read_text().strip().split("\n") if l]
    triples = [json.loads(l) for l in (layer1 / "raw_triples.jsonl").read_text().strip().split("\n") if l]
    n_chunks_layer1 = len(chunks)
    n_triples_layer1 = len(triples)
    print(f"      {len(chunks)} chunks, {len(triples)} triples")

    # ─── Step 1: PDF-level dedup ───
    print("[2/6] PDF-level dedup (using SHA256 from manifest)...")
    duplicate_doc_names = {
        (d.get("name") or d.get("file_name"))
        for d in manifest["documents"] if d.get("duplicate_of")
    }
    canonical_for_dup = {
        (d.get("name") or d.get("file_name")): d["duplicate_of"]
        for d in manifest["documents"]
        if d.get("duplicate_of")
    }
    chunks_pre = len(chunks)
    triples_pre = len(triples)
    chunks = [c for c in chunks if c["doc_name"] not in duplicate_doc_names]
    triples = [t for t in triples if t.get("source_doc", "") not in duplicate_doc_names]
    print(f"      Dropped {chunks_pre - len(chunks)} chunks and "
          f"{triples_pre - len(triples)} triples from {len(duplicate_doc_names)} duplicate PDFs")
    pdf_dedup_stats = {
        "duplicate_doc_names": sorted(duplicate_doc_names),
        "canonical_mapping": canonical_for_dup,
        "chunks_dropped": chunks_pre - len(chunks),
        "triples_dropped": triples_pre - len(triples),
    }

    # ─── Step 2: Chunk content-level dedup ───
    print("[3/6] Chunk content-level dedup (SHA256 of canonical text)...")
    by_content = defaultdict(list)
    for c in chunks:
        h = text_content_hash(c["text"])
        by_content[h].append(c)

    chunk_aliases = []  # registro de equivalências
    canonical_chunks = []
    canonical_chunk_id = {}  # original chunk_id → canonical chunk_id
    n_redundant = 0
    for h, group in by_content.items():
        # Canonical: chunk_id alfabeticamente menor
        group.sort(key=lambda c: c["chunk_id"])
        canon = group[0]
        canonical_chunks.append(canon)
        canonical_chunk_id[canon["chunk_id"]] = canon["chunk_id"]
        for dup in group[1:]:
            canonical_chunk_id[dup["chunk_id"]] = canon["chunk_id"]
            chunk_aliases.append({
                "alias_chunk_id": dup["chunk_id"],
                "canonical_chunk_id": canon["chunk_id"],
                "alias_doc_name": dup["doc_name"],
                "canonical_doc_name": canon["doc_name"],
                "content_hash": h,
            })
            n_redundant += 1
    print(f"      {len(canonical_chunks)} canonical chunks ({n_redundant} content duplicates removed)")

    # DocChunk subjects vêm prefixados como "chunk:<chunk_id>" — normalizar
    def _strip_chunk_prefix(s: str) -> str:
        return s[len("chunk:"):] if s.startswith("chunk:") else s

    # Re-key triples para usar canonical chunk_id
    for t in triples:
        cid = t.get("source_chunk_id", "")
        if cid in canonical_chunk_id and canonical_chunk_id[cid] != cid:
            t["_original_source_chunk_id"] = cid
            t["source_chunk_id"] = canonical_chunk_id[cid]
        # subject DocChunk: comparar sem prefixo, mas preservar prefixo no campo
        if t["subject_type"] == "DocChunk":
            raw_subj = t["subject"]
            chunk_part = _strip_chunk_prefix(raw_subj)
            if chunk_part in canonical_chunk_id and canonical_chunk_id[chunk_part] != chunk_part:
                t["_original_subject"] = raw_subj
                # Preserva o prefixo original (chunk: ou nada)
                if raw_subj.startswith("chunk:"):
                    t["subject"] = f"chunk:{canonical_chunk_id[chunk_part]}"
                else:
                    t["subject"] = canonical_chunk_id[chunk_part]

    # Drop triples cujo source_chunk_id ou DocChunk subject não exista mais
    valid_chunk_ids = {c["chunk_id"] for c in canonical_chunks}
    triples_pre_orphan = len(triples)
    triples = [
        t for t in triples
        if (
            (not t.get("source_chunk_id") or t["source_chunk_id"] in valid_chunk_ids)
            and (
                t["subject_type"] != "DocChunk"
                or _strip_chunk_prefix(t["subject"]) in valid_chunk_ids
            )
        )
    ]
    n_orphan_triples = triples_pre_orphan - len(triples)
    if n_orphan_triples:
        print(f"      Dropped {n_orphan_triples} orphan triples (chunk source not in canonical set)")

    chunks = canonical_chunks

    # ─── Step 3: Entity normalization ───
    print("[4/6] Entity normalization + alias table...")
    aliases: dict[str, dict] = {}  # canonical_id → spec
    raw_form_to_canonical: dict[tuple, str] = {}  # (type, raw_lower) → canonical_id

    def get_canonical_id(entity_type: str, entity_name: str) -> str:
        """Devolve canonical_id e atualiza alias table."""
        raw_key = (entity_type, entity_name.lower().strip())
        if raw_key in raw_form_to_canonical:
            return raw_form_to_canonical[raw_key]
        normalized = normalize_entity(entity_type, entity_name)
        canonical_id = f"{entity_type}:{normalized}"
        raw_form_to_canonical[raw_key] = canonical_id
        if canonical_id not in aliases:
            aliases[canonical_id] = {
                "canonical_id": canonical_id,
                "type": entity_type,
                "canonical_name": normalized,
                "aliases": [],
                "alias_count": 0,
            }
        spec = aliases[canonical_id]
        if entity_name not in spec["aliases"] and entity_name != normalized:
            spec["aliases"].append(entity_name)
            spec["alias_count"] = len(spec["aliases"])
        return canonical_id

    # Aplica em todas as triples
    for t in triples:
        t["_subject_raw"] = t["subject"]
        t["_object_raw"] = t["object"]
        t["subject_canonical"] = get_canonical_id(t["subject_type"], t["subject"])
        t["object_canonical"] = get_canonical_id(t["object_type"], t["object"])

    n_canonicals = len(aliases)
    n_with_aliases = sum(1 for a in aliases.values() if a["alias_count"] > 0)
    print(f"      {n_canonicals} canonical entities, {n_with_aliases} with ≥1 alias")

    # ─── Step 4: Filter noisy entities ───
    print("[5/6] Filtering noisy entities...")
    filtered_reasons = Counter()
    for canonical_id, spec in aliases.items():
        reason = is_noisy_entity(spec["type"], spec["canonical_name"])
        spec["filtered"] = bool(reason)
        spec["filter_reason"] = reason

    n_filtered = sum(1 for s in aliases.values() if s["filtered"])
    print(f"      {n_filtered} entities flagged as noisy "
          f"({sum(1 for s in aliases.values() if not s['filtered'])} retained)")

    triples_pre = len(triples)
    clean_triples = []
    for t in triples:
        s_id = t["subject_canonical"]
        o_id = t["object_canonical"]
        if aliases[s_id]["filtered"]:
            filtered_reasons[("subject", aliases[s_id]["filter_reason"])] += 1
            continue
        if aliases[o_id]["filtered"]:
            filtered_reasons[("object", aliases[o_id]["filter_reason"])] += 1
            continue
        clean_triples.append(t)
    print(f"      Dropped {triples_pre - len(clean_triples)} triples touching noisy entities")
    for (role, reason), n in filtered_reasons.most_common():
        print(f"        {role:<7} {reason:<22} : {n:>5}")

    # ─── Step 5: Triple dedup (canonical) ───
    print("[6/6] Triple dedup + evidence aggregation...")
    canonical_triples: dict[tuple, dict] = {}
    for t in clean_triples:
        key = (t["subject_canonical"], t["relation"], t["object_canonical"])
        if key not in canonical_triples:
            canonical_triples[key] = {
                "subject_canonical": t["subject_canonical"],
                "subject": aliases[t["subject_canonical"]]["canonical_name"],
                "subject_type": t["subject_type"],
                "relation": t["relation"],
                "object_canonical": t["object_canonical"],
                "object": aliases[t["object_canonical"]]["canonical_name"],
                "object_type": t["object_type"],
                "evidences": [],
                "source_chunk_ids": set(),
                "source_docs": set(),
                "source_families": set(),
                "source_corpus_roles": set(),
                "source_jurisdictions": set(),
                "triple_eras": set(),
                "has_historical_evidence": False,
                "raw_triple_count": 0,
            }
        ct = canonical_triples[key]
        ct["raw_triple_count"] += 1
        if t.get("evidence"):
            if t["evidence"] not in ct["evidences"]:
                ct["evidences"].append(t["evidence"])
        if t.get("source_chunk_id"):
            ct["source_chunk_ids"].add(t["source_chunk_id"])
        if t.get("source_doc"):
            ct["source_docs"].add(t["source_doc"])
        if t.get("source_family"):
            ct["source_families"].add(t["source_family"])
        if t.get("source_corpus_role"):
            ct["source_corpus_roles"].add(t["source_corpus_role"])
        if t.get("source_jurisdiction"):
            ct["source_jurisdictions"].add(t["source_jurisdiction"])
        if t.get("triple_era"):
            ct["triple_eras"].add(t["triple_era"])
        if t.get("source_historical"):
            ct["has_historical_evidence"] = True

    # converte sets pra listas (json-serializable)
    out_triples = []
    for ct in canonical_triples.values():
        out_triples.append({
            **ct,
            "source_chunk_ids": sorted(ct["source_chunk_ids"]),
            "source_docs": sorted(ct["source_docs"]),
            "source_families": sorted(ct["source_families"]),
            "source_corpus_roles": sorted(ct["source_corpus_roles"]),
            "source_jurisdictions": sorted(ct["source_jurisdictions"]),
            "triple_eras": sorted(ct["triple_eras"]),
            "has_historical_evidence": ct["has_historical_evidence"],
            "frequency": ct["raw_triple_count"],
            "n_distinct_chunks": len(ct["source_chunk_ids"]),
        })

    print(f"      {len(out_triples)} canonical triples "
          f"(from {len(clean_triples)} after noise filter)")
    print(f"      Compression: {len(triples)} → {len(out_triples)} "
          f"({len(out_triples)/max(len(triples),1)*100:.1f}%)")

    # ─── Save outputs ───
    write_jsonl(layer2 / "clean_triples.jsonl", out_triples)
    aliases_out = sorted(aliases.values(), key=lambda a: a["canonical_id"])
    write_jsonl(layer2 / "entity_aliases.jsonl", aliases_out)
    write_jsonl(layer2 / "chunk_aliases.jsonl", chunk_aliases)

    # ─── Cleaning report ───
    report = build_cleaning_report(
        manifest=manifest,
        n_chunks_layer1=n_chunks_layer1,
        n_triples_layer1=n_triples_layer1,
        pdf_dedup_stats=pdf_dedup_stats,
        n_canonical_chunks=len(chunks),
        n_chunk_content_dups=n_redundant,
        n_orphan_triples=n_orphan_triples,
        n_canonical_entities=n_canonicals,
        n_entities_with_aliases=n_with_aliases,
        n_entities_filtered=n_filtered,
        filter_reasons=filtered_reasons,
        n_canonical_triples=len(out_triples),
        aliases=aliases,
        out_triples=out_triples,
    )
    (layer2 / "cleaning_report.md").write_text(report)
    print(f"\nLayer 2 build complete: {layer2}")
    print(f"  - clean_triples.jsonl     {len(out_triples):,} canonical triples")
    print(f"  - entity_aliases.jsonl    {len(aliases):,} entities ({n_with_aliases} with aliases)")
    print(f"  - chunk_aliases.jsonl     {len(chunk_aliases):,} chunk-level dedups")
    print(f"  - cleaning_report.md      summary + diff stats")


def build_cleaning_report(**kw) -> str:
    """Gera cleaning_report.md com estatísticas de antes/depois."""
    out_triples = kw["out_triples"]
    aliases = kw["aliases"]
    pdf_stats = kw["pdf_dedup_stats"]

    # Distribuição de relações depois da limpeza
    rel_dist = Counter(t["relation"] for t in out_triples)

    # Top 20 entidades com mais aliases (excluindo filtradas pra clareza)
    aliases_sorted = sorted(
        [a for a in aliases.values() if a["alias_count"] > 0 and not a.get("filtered")],
        key=lambda a: -a["alias_count"],
    )[:20]

    lines = [
        "# Cleaning Report — Layer 2 (Clean Legal KG)",
        "",
        f"Build: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Overview",
        "",
        "This report documents the normalization and deduplication applied to "
        "Layer 1 raw artifacts to produce Layer 2. All decisions are reversible "
        "via `entity_aliases.jsonl` and `chunk_aliases.jsonl`.",
        "",
        "## Step 1 — PDF-level deduplication (by SHA256)",
        "",
        f"- Duplicate doc_names dropped: **{len(pdf_stats['duplicate_doc_names'])}** "
        f"({', '.join(pdf_stats['duplicate_doc_names'])})",
        f"- Chunks removed: **{pdf_stats['chunks_dropped']:,}**",
        f"- Triples removed: **{pdf_stats['triples_dropped']:,}**",
        "",
        "Mapping (alias → canonical):",
        "",
    ]
    for alias, canonical in pdf_stats["canonical_mapping"].items():
        lines.append(f"- `{alias}` → `{canonical}`")

    lines += [
        "",
        "**Note**: PDF-level duplicates are detected by file SHA256, but the "
        "extraction pipeline produced **slightly different chunk counts** for "
        "identical files (likely due to non-determinism in PDF parsing or chunk_id "
        "generation including doc_name). This is logged for awareness; the "
        "deduplication uses the canonical doc_name and discards the duplicate's "
        "chunks/triples entirely.",
        "",
        "## Step 2 — Chunk content-level deduplication",
        "",
        f"- Canonical chunks (after PDF dedup): **{kw['n_canonical_chunks']:,}**",
        f"- Content duplicates removed: **{kw['n_chunk_content_dups']}**",
        f"- Orphan triples dropped (source_chunk_id not in canonical set): "
        f"**{kw['n_orphan_triples']}**",
        "",
        "Strategy: SHA256 of whitespace-normalized text. Canonical chunk_id chosen "
        "alphabetically (smallest first). Mapping preserved in `chunk_aliases.jsonl`.",
        "",
        "## Step 3 — Entity normalization",
        "",
        f"- Canonical entities: **{kw['n_canonical_entities']:,}**",
        f"- Entities with ≥1 alias (raw form differing from canonical): "
        f"**{kw['n_entities_with_aliases']:,}**",
        "",
        "### Normalization rules per type",
        "",
        "- **Case**: reuses `_normalize_case_name` from `entity_preextractor.py` "
        "(strips citation prefixes/suffixes, procedural markers, et al, etc.) + "
        "lowercase + whitespace collapse.",
        "- **Statute**: `article|art|art.` → `art`; `section|sec|sec.` → `§`; "
        "removes `of the` between `art N` and jurisdiction.",
        "- **Court**: alias-resolved against `KNOWN_COURTS` curated list (39 "
        "variants → 14 canonical).",
        "- **Generic** (LegalPrinciple, LegalConcept, etc.): lowercase + whitespace "
        "collapse + strip trailing punctuation.",
        "",
        "### Top 20 entities by alias count",
        "",
        "| Canonical | Type | Aliases | Examples |",
        "|---|---|---|---|",
    ]
    def _esc(s: str) -> str:
        # escape para tabela markdown: \n e | viram " " e "\\|"
        return s.replace("\n", " ").replace("\r", " ").replace("|", "\\|")

    for a in aliases_sorted:
        examples = ", ".join(f"`{_esc(x)}`" for x in a["aliases"][:3])
        lines.append(
            f"| `{_esc(a['canonical_name'])}` | {a['type']} | "
            f"{a['alias_count']} | {examples} |"
        )

    lines += [
        "",
        "## Step 4 — Noise filtering",
        "",
        f"- Entities flagged as noisy: **{kw['n_entities_filtered']:,}** "
        f"({kw['n_entities_filtered']/kw['n_canonical_entities']*100:.1f}% of canonical)",
        "",
        "### Filter reasons",
        "",
        "| Role | Reason | Triples dropped |",
        "|---|---|---|",
    ]
    for (role, reason), n in kw["filter_reasons"].most_common():
        lines.append(f"| {role} | `{reason}` | {n:,} |")

    lines += [
        "",
        "Filter rules:",
        "",
        "- `too_short`: canonical name < 3 characters.",
        "- `ambiguous_stopword`: matches `AMBIGUOUS_ENTITY_NAMES` "
        "(stopwords like `the`, `commission`, `state`, etc.).",
        "- `numeric_only`: name is purely numeric (e.g., `1997`).",
        "- `empty_after_norm`: empty after normalization.",
        "",
        "## Step 5 — Triple deduplication",
        "",
        f"- Canonical triples (output): **{kw['n_canonical_triples']:,}**",
        f"- Originally Layer 1 triples: **{kw['n_triples_layer1']:,}**",
        f"- Compression ratio: "
        f"**{kw['n_canonical_triples']/kw['n_triples_layer1']*100:.1f}%**",
        "",
        "Each canonical triple aggregates `evidence`, `source_chunk_ids`, and "
        "`source_docs` from all raw triples that mapped to the same canonical "
        "(subject_canonical, relation, object_canonical). The field `frequency` "
        "captures how many raw triples were merged.",
        "",
        "### Relation distribution (canonical)",
        "",
        "| Relation | Canonical triples | % |",
        "|---|---|---|",
    ]
    total = sum(rel_dist.values())
    for rel, n in rel_dist.most_common():
        pct = 100 * n / total
        lines.append(f"| `{rel}` | {n:,} | {pct:.1f}% |")

    lines += [
        "",
        "## Reversibility",
        "",
        "All cleaning decisions can be reversed using:",
        "",
        "- `entity_aliases.jsonl`: maps each raw entity name to its canonical_id, "
        "preserving original forms in `aliases` field.",
        "- `chunk_aliases.jsonl`: maps each duplicate chunk_id to its canonical_id, "
        "preserving the original doc_name.",
        "- Layer 1 raw artifacts are preserved unmodified.",
        "",
        "To regenerate Layer 2 from Layer 1, run `scripts/build_layer2.py`.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
