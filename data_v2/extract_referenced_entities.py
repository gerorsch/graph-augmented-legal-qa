"""
Extrai entidades externas referenciadas pelo KG (estatutos e casos)
a partir do triples.jsonl do projeto KG-LQ-GNN.

A ideia: o corpus atual tem MUITOS triples cujo object é um estatuto ou
caso *referenciado* mas não presente no corpus como texto-fonte. Estes
são exatamente os nós-stub que precisamos transformar em nós com
text-source para destravar as relações de alto peso (ESTABLISHED_BY,
APPLIED_IN, REFERENCES_STATUTE etc) na ablação A/B/C/V5.

Saída: dois arquivos CSV ranqueados por frequência:
  - referenced_statutes.csv   (estatutos a baixar de EUR-Lex / govinfo / etc)
  - referenced_cases.csv      (casos a baixar de CAP / EUR-Lex / etc)

Mais um JSON com estatísticas e um relatório markdown legível.

Uso:
    # Inspeção rápida do schema (faça primeiro!)
    python extract_referenced_entities.py --triples path/to/triples.jsonl --inspect

    # Extração completa
    python extract_referenced_entities.py \
        --triples data/processed/triples.jsonl \
        --out-dir data/processed/external_refs

Adaptação de schema:
    Se o seu triples.jsonl tiver formato diferente do esperado, ajuste
    `parse_triple()` no topo deste arquivo. O resto é agnóstico.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

# ---------------------------------------------------------------------------
# Adaptador de schema — AJUSTE AQUI se necessário
# ---------------------------------------------------------------------------

# Relações que apontam para entidades EXTERNAS ao corpus (referências).
# Pesos baseados no scoring documentado em 02_graph_retriever.md.
REL_TO_STATUTE = {"REFERENCES_STATUTE", "INTERPRETS"}
REL_TO_CASE = {
    "APPLIED_IN", "ESTABLISHED_BY",
    "OVERRULED_BY", "DISTINGUISHED_FROM", "CITES",
    "MODIFIED_BY", "ABROGATED_BY",
}

# Tipos de entidade que indicam recurso externo (no `entity_key = type:name`)
STATUTE_TYPES = {"Statute", "Treaty", "Constitution", "Regulation", "Directive", "Act"}
CASE_TYPES = {"Case", "Decision", "Judgment"}


@dataclass
class Triple:
    subject_type: str
    subject_name: str
    relation: str
    object_type: str
    object_name: str
    source_chunk_ids: tuple[str, ...] = ()


def parse_triple(record: dict) -> Triple | None:
    """
    Adapte esta função se o schema do seu triples.jsonl divergir.

    Schema assumido (inferido da documentação):
      {
        "subject": {"type": "Case", "name": "korematsu"},
        "relation": "ESTABLISHED_BY",
        "object":  {"type": "StandardOfReview", "name": "strict scrutiny"},
        "source_chunk_id": "4f82a..."
      }

    Schema alternativo plausível (com entity_key string):
      {
        "subject": "Case:korematsu",
        "relation": "ESTABLISHED_BY",
        "object":  "StandardOfReview:strict scrutiny",
        ...
      }
    """
    subj = record.get("subject")
    obj = record.get("object")
    rel = record.get("relation") or record.get("predicate")

    if not (subj and obj and rel):
        return None

    def split_endpoint(ep, role: str) -> tuple[str, str] | None:
        if isinstance(ep, dict):
            t = ep.get("type") or ""
            n = ep.get("name") or ep.get("text") or ""
            if not n:
                return None
            return (t, n)
        if isinstance(ep, str):
            if ":" in ep:
                t, n = ep.split(":", 1)
                return (t, n)
            return (record.get(f"{role}_type") or "", ep)
        return None

    s = split_endpoint(subj, "subject")
    o = split_endpoint(obj, "object")
    if not (s and o):
        return None

    src_ids: list[str] = []
    if isinstance(record.get("source_chunk_ids"), list):
        src_ids.extend(str(x) for x in record["source_chunk_ids"] if x)
    elif record.get("source_chunk_id"):
        src_ids.append(str(record["source_chunk_id"]))
    elif record.get("chunk_id"):
        src_ids.append(str(record["chunk_id"]))

    return Triple(
        subject_type=s[0],
        subject_name=s[1],
        relation=str(rel).strip().upper(),
        object_type=o[0],
        object_name=o[1],
        source_chunk_ids=tuple(src_ids),
    )


# ---------------------------------------------------------------------------
# Normalização de nomes de estatutos e casos
# ---------------------------------------------------------------------------

# Padrões usados para reconhecer e normalizar referências jurisdicionais.
# Não pretendem ser exaustivos — servem para agregar variantes óbvias do
# mesmo recurso (ex: "art 6 ECHR" ~ "Article 6 ECHR" ~ "Art. 6 of the ECHR").

ARTICLE_RE = re.compile(
    r"\b(?:art|article|artigo)\.?\s*(\d+[a-zA-Z]?)\b", re.IGNORECASE
)

CASE_CITATION_PATTERNS = [
    # US Reports: "410 U.S. 113"
    re.compile(r"\b(\d+)\s+U\.?\s*S\.?\s+(\d+)\b"),
    # CJEU: "Case C-123/45" or "C-123/45" or "T-201/99"
    re.compile(r"\b(?:case\s+)?([CT])[-–—]?\s*(\d+)\s*/\s*(\d{2,4})\b",
               re.IGNORECASE),
    # ECHR: "App. no. 12345/67"
    re.compile(r"\bApp\.?\s*no\.?\s*(\d+)\s*/\s*(\d+)\b", re.IGNORECASE),
    # Padrão "v." entre partes (Smith v. Jones)
    re.compile(r"\b([A-Za-z][A-Za-z.\-]+(?:\s+[A-Za-z][A-Za-z.\-]+)*)\s+v\.?\s+"
               r"([A-Za-z][A-Za-z.\-]+(?:\s+[A-Za-z][A-Za-z.\-]+)*)\b",
               re.IGNORECASE),
]


def normalize_name(name: str) -> str:
    """Whitespace, lowercase, dropping leading articles/punctuation."""
    n = (
        name.replace("ﬁ", "fi")
        .replace("ﬂ", "fl")
        .replace("–", "-")
        .replace("—", "-")
    )
    n = re.sub(r"\s+", " ", n).strip().lower()
    n = re.sub(r"^(the|a|an)\s+", "", n)
    n = n.strip(".,;:")
    return n


def detect_jurisdiction(name: str) -> str:
    """Heurística leve: classifica jurisdição provável da referência."""
    n = normalize_name(name)
    if any(k in n for k in ["echr", "european convention", "strasbourg"]):
        return "ECHR"
    if (
        any(k in n for k in ["cjeu", "ecj", "european court of justice",
                             "tfeu", "teu", " ec ", "case c-", "case t-",
                             "ec treaty", "eu treaty", "eec treaty",
                             "treaty of amsterdam", "treaty of maastricht",
                             "treaty of nice", "single european act",
                             "regulation (e", "directive 20", "directive 19"])
        or re.search(r"\b(?:art|article)\.?\s*\d+[a-z]?(?:\([^)]+\))*\s+"
                     r"(?:ec|teu|tfeu|eec|eu)\b", n)
    ):
        return "EU"
    if any(k in n for k in ["u.s.", "us code", "u.s.c", "constitution of the united",
                            "first amendment", "second amendment", "third amendment",
                            "fourth amendment", "fifth amendment", "sixth amendment",
                            "seventh amendment", "eighth amendment", "ninth amendment",
                            "fourteenth amendment", "supreme court of the united"]):
        return "US"
    if any(k in n for k in ["uk ", "united kingdom", "house of lords", "queen's bench",
                            "king's bench", "act 19", "act 20"]):
        return "UK"
    return "UNKNOWN"


def detect_case_citation(name: str) -> str | None:
    """Retorna a primeira citação canônica detectada, ou None."""
    for pat in CASE_CITATION_PATTERNS:
        m = pat.search(name)
        if m:
            return m.group(0)
    return None


def suggest_source(kind: str, jurisdiction: str) -> str:
    if kind == "statute":
        return {
            "EU":   "EUR-Lex (https://eur-lex.europa.eu/) — bulk via Cellar",
            "ECHR": "ECHR text on coe.int (public)",
            "US":   "govinfo.gov / uscode.house.gov (USLM XML bulk)",
            "UK":   "legislation.gov.uk (Open Government Licence v3)",
            "UNKNOWN": "verificar manualmente — pode ser doutrinário, não estatuto",
        }.get(jurisdiction, "verificar")
    if kind == "case":
        return {
            "EU":   "EUR-Lex CELEX (case-law section)",
            "ECHR": "HUDOC (https://hudoc.echr.coe.int/)",
            "US":   "Caselaw Access Project (case.law) — bulk via API",
            "UK":   "BAILII (https://www.bailii.org/)",
            "UNKNOWN": "verificar — Google Scholar Cases ou CourtListener",
        }.get(jurisdiction, "verificar")
    return ""


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------


def iter_triples(path: Path) -> Iterator[Triple]:
    n_total = 0
    n_parsed = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_total += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = parse_triple(rec)
            if t:
                n_parsed += 1
                yield t
    print(f"[parse] linhas no arquivo: {n_total}  triples parseados: {n_parsed}",
          file=sys.stderr)


def inspect_schema(path: Path, n: int = 5) -> None:
    """Mostra os primeiros N records crus + relações + tipos vistos."""
    print(f"\n=== Inspeção: primeiras {n} linhas de {path} ===\n")
    relations = Counter()
    subj_types = Counter()
    obj_types = Counter()
    shown = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if shown < n:
                print(json.dumps(rec, indent=2, ensure_ascii=False))
                print("---")
                shown += 1
            t = parse_triple(rec)
            if t:
                relations[t.relation] += 1
                subj_types[t.subject_type] += 1
                obj_types[t.object_type] += 1

    print("\n=== Relações vistas (top 30) ===")
    for r, c in relations.most_common(30):
        marker = ""
        if r in REL_TO_STATUTE:
            marker = "  [-> STATUTE]"
        if r in REL_TO_CASE:
            marker += "  [-> CASE]"
        print(f"  {c:6d}  {r}{marker}")

    print("\n=== Tipos de subject (top 20) ===")
    for t, c in subj_types.most_common(20):
        print(f"  {c:6d}  {t}")

    print("\n=== Tipos de object (top 20) ===")
    for t, c in obj_types.most_common(20):
        marker = ""
        if t in STATUTE_TYPES:
            marker = "  [-> STATUTE TYPE]"
        if t in CASE_TYPES:
            marker += "  [-> CASE TYPE]"
        print(f"  {c:6d}  {t}{marker}")

    print("\nSe alguma relação ou tipo importante não aparece marcado,")
    print("ajuste REL_TO_STATUTE / REL_TO_CASE / STATUTE_TYPES / CASE_TYPES")
    print("no topo deste arquivo.")


def extract(path: Path) -> tuple[dict, dict]:
    """
    Retorna ({statutes_index}, {cases_index}) onde cada index é
    {normalized_name: {variants, count, jurisdiction, sources, sample_subjects}}
    """
    statutes: dict[str, dict] = {}
    cases: dict[str, dict] = {}

    for t in iter_triples(path):
        # Critério: relação aponta para externo, OU tipo do object é externo.
        # Quando o extractor forneceu object_type, ele prevalece para evitar
        # contaminar casos/estatutos com Courts ou conceitos mal-relacionados.
        known_object_type = bool(t.object_type)
        is_statute = (
            t.object_type in STATUTE_TYPES
            or (not known_object_type and t.relation in REL_TO_STATUTE)
        )
        is_case = (
            t.object_type in CASE_TYPES
            or (not known_object_type and t.relation in REL_TO_CASE)
        )

        if known_object_type and t.relation in REL_TO_STATUTE:
            is_statute = t.object_type in STATUTE_TYPES
        if known_object_type and t.relation in REL_TO_CASE:
            is_case = t.object_type in CASE_TYPES

        if (
            not is_statute
            and not is_case
            and not known_object_type
            and (
                t.relation in REL_TO_STATUTE
                or t.relation in REL_TO_CASE
            )
        ):
            # Fallback para schemas antigos sem *_type.
            is_statute = (
                t.relation in REL_TO_STATUTE
                and not t.relation in REL_TO_CASE
            )
            is_case = (
                t.relation in REL_TO_CASE
                and not t.relation in REL_TO_STATUTE
            )

        if is_statute and not is_case:
            target_idx = statutes
            kind = "statute"
        elif is_case and not is_statute:
            target_idx = cases
            kind = "case"
        elif is_case and is_statute:
            # Ambíguo (ex: ESTABLISHED_BY com object Statute) — manda pros dois
            for idx, k in [(statutes, "statute"), (cases, "case")]:
                _add(idx, t, k)
            continue
        else:
            continue

        _add(target_idx, t, kind)

    return statutes, cases


def _add(index: dict, t: Triple, kind: str) -> None:
    norm = normalize_name(t.object_name)
    if not norm or len(norm) < 2:
        return
    bucket = index.setdefault(norm, {
        "normalized": norm,
        "variants": Counter(),
        "count": 0,
        "object_types": Counter(),
        "relations_in": Counter(),
        "sample_subjects": [],
        "jurisdiction": None,
        "citation": None,
        "sources_seen": set(),
    })
    bucket["variants"][t.object_name] += 1
    bucket["count"] += 1
    bucket["object_types"][t.object_type] += 1
    bucket["relations_in"][t.relation] += 1
    for cid in t.source_chunk_ids:
        bucket["sources_seen"].add(cid)
    if len(bucket["sample_subjects"]) < 5:
        sample = f"{t.subject_type}:{t.subject_name} --{t.relation}-->"
        if sample not in bucket["sample_subjects"]:
            bucket["sample_subjects"].append(sample)
    if bucket["jurisdiction"] is None:
        bucket["jurisdiction"] = detect_jurisdiction(t.object_name)
    if bucket["citation"] is None and kind == "case":
        bucket["citation"] = detect_case_citation(t.object_name)


def write_csv(path: Path, index: dict, kind: str) -> None:
    rows = sorted(index.values(), key=lambda r: -r["count"])
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "rank", "normalized_name", "most_common_variant", "count",
            "jurisdiction", "detected_citation", "object_types",
            "relations_in", "n_distinct_source_chunks",
            "suggested_source", "sample_subjects",
        ])
        for i, r in enumerate(rows, 1):
            best_variant = r["variants"].most_common(1)[0][0]
            jur = r["jurisdiction"] or "UNKNOWN"
            w.writerow([
                i,
                r["normalized"],
                best_variant,
                r["count"],
                jur,
                r["citation"] or "",
                "|".join(f"{k}:{v}" for k, v in r["object_types"].most_common()),
                "|".join(f"{k}:{v}" for k, v in r["relations_in"].most_common()),
                len(r["sources_seen"]),
                suggest_source(kind, jur),
                " ; ".join(r["sample_subjects"]),
            ])
    print(f"[write] {path}  ({len(rows)} entradas)", file=sys.stderr)


def write_summary(path: Path, statutes: dict, cases: dict) -> None:
    """Markdown legível com top-50 de cada e estatísticas agregadas."""
    lines: list[str] = []
    lines.append("# Referências externas extraídas do KG\n")
    lines.append(f"Geradas a partir de `triples.jsonl`. Estes são os recursos\n"
                 f"que aparecem como nó-stub (referenciados sem text-source no\n"
                 f"corpus) e portanto candidatos prioritários para expansão.\n")

    def jurisdiction_breakdown(idx: dict) -> Counter:
        c = Counter()
        for r in idx.values():
            c[r["jurisdiction"] or "UNKNOWN"] += 1
        return c

    lines.append("## Estatísticas agregadas\n")
    lines.append(f"- Estatutos únicos referenciados: **{len(statutes)}**")
    lines.append(f"- Casos únicos referenciados:     **{len(cases)}**")
    lines.append(f"- Total de menções (estatutos):   **{sum(r['count'] for r in statutes.values())}**")
    lines.append(f"- Total de menções (casos):       **{sum(r['count'] for r in cases.values())}**\n")

    lines.append("### Distribuição por jurisdição\n")
    lines.append("| Jurisdição | Estatutos | Casos |")
    lines.append("|---|---|---|")
    s_jur = jurisdiction_breakdown(statutes)
    c_jur = jurisdiction_breakdown(cases)
    all_juris = sorted(set(s_jur) | set(c_jur))
    for j in all_juris:
        lines.append(f"| {j} | {s_jur.get(j, 0)} | {c_jur.get(j, 0)} |")
    lines.append("")

    lines.append("## Top 50 estatutos por frequência\n")
    lines.append("| # | Estatuto | Menções | Jurisdição | Fonte sugerida |")
    lines.append("|---|---|---|---|---|")
    for i, r in enumerate(sorted(statutes.values(),
                                  key=lambda x: -x["count"])[:50], 1):
        best = r["variants"].most_common(1)[0][0][:80]
        lines.append(f"| {i} | {best} | {r['count']} | "
                     f"{r['jurisdiction'] or '?'} | "
                     f"{suggest_source('statute', r['jurisdiction'] or 'UNKNOWN')} |")
    lines.append("")

    lines.append("## Top 50 casos por frequência\n")
    lines.append("| # | Caso | Menções | Jurisdição | Citação | Fonte sugerida |")
    lines.append("|---|---|---|---|---|---|")
    for i, r in enumerate(sorted(cases.values(),
                                  key=lambda x: -x["count"])[:50], 1):
        best = r["variants"].most_common(1)[0][0][:80]
        lines.append(f"| {i} | {best} | {r['count']} | "
                     f"{r['jurisdiction'] or '?'} | "
                     f"{r['citation'] or ''} | "
                     f"{suggest_source('case', r['jurisdiction'] or 'UNKNOWN')} |")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[write] {path}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--triples", type=Path, required=True,
                    help="Caminho do triples.jsonl")
    ap.add_argument("--out-dir", type=Path, default=Path("external_refs"))
    ap.add_argument("--inspect", action="store_true",
                    help="Imprime amostra do schema e sai")
    ap.add_argument("--inspect-n", type=int, default=5)
    args = ap.parse_args()

    if args.inspect:
        inspect_schema(args.triples, args.inspect_n)
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)

    statutes, cases = extract(args.triples)

    write_csv(args.out_dir / "referenced_statutes.csv", statutes, "statute")
    write_csv(args.out_dir / "referenced_cases.csv", cases, "case")
    write_summary(args.out_dir / "external_refs_report.md", statutes, cases)

    # JSON para consumo programático
    def serialize(idx: dict) -> list[dict]:
        out = []
        for r in sorted(idx.values(), key=lambda x: -x["count"]):
            d = {
                "normalized": r["normalized"],
                "best_variant": r["variants"].most_common(1)[0][0],
                "all_variants": dict(r["variants"]),
                "count": r["count"],
                "jurisdiction": r["jurisdiction"],
                "citation": r["citation"],
                "object_types": dict(r["object_types"]),
                "relations_in": dict(r["relations_in"]),
                "n_source_chunks": len(r["sources_seen"]),
            }
            out.append(d)
        return out

    payload = {
        "statutes": serialize(statutes),
        "cases": serialize(cases),
    }
    (args.out_dir / "external_refs.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[write] {args.out_dir / 'external_refs.json'}", file=sys.stderr)

    print(f"\nResumo:")
    print(f"  estatutos únicos: {len(statutes)}")
    print(f"  casos únicos:     {len(cases)}")
    print(f"\nLeia primeiro: {args.out_dir / 'external_refs_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
