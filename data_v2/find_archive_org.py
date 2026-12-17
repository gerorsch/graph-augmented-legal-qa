"""
Helper para descobrir identifiers do Internet Archive a partir de
título + autor. Útil para preencher as entradas com `skip: true` no
corpus_manifest.yaml.

Uso:
    python find_archive_org.py "The Common Law" "Holmes"
    python find_archive_org.py "Commentaries on American Law" "Kent" --max 10

A API usada é a "Advanced Search" pública do archive.org
(https://archive.org/advancedsearch.php), não exige autenticação.
"""

from __future__ import annotations

import argparse
import json
import sys
from urllib.parse import urlencode

import httpx

USER_AGENT = "LegalCorpusDownloader/1.0 (academic GraphRAG research)"
SEARCH_URL = "https://archive.org/advancedsearch.php"


def search(title: str, author: str | None, max_results: int = 5) -> list[dict]:
    parts = [f'title:"{title}"']
    if author:
        parts.append(f'creator:"{author}"')
    parts.append('mediatype:texts')
    # Filtra para domínio público / livre acesso quando possível
    parts.append('(licenseurl:"*publicdomain*" OR collection:opensource)')

    q = " AND ".join(parts)
    params = {
        "q": q,
        "fl[]": ["identifier", "title", "creator", "year", "publisher",
                 "language", "downloads", "format"],
        "sort[]": "downloads desc",
        "rows": max_results,
        "page": 1,
        "output": "json",
    }
    url = f"{SEARCH_URL}?{urlencode(params, doseq=True)}"

    with httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=30.0) as client:
        r = client.get(url)
        r.raise_for_status()
        data = r.json()
    return data.get("response", {}).get("docs", [])


def format_hit(doc: dict) -> str:
    ident = doc["identifier"]
    title = doc.get("title", "?")
    creator = doc.get("creator")
    if isinstance(creator, list):
        creator = "; ".join(creator)
    year = doc.get("year", "?")
    dls = doc.get("downloads", 0)
    formats = doc.get("format", [])
    if isinstance(formats, str):
        formats = [formats]
    has_pdf = any("pdf" in f.lower() for f in formats)
    pdf_url = (
        f"https://archive.org/download/{ident}/{ident}.pdf" if has_pdf else "(sem PDF)"
    )
    return (
        f"  identifier : {ident}\n"
        f"  title      : {title}\n"
        f"  creator    : {creator}\n"
        f"  year       : {year}    downloads: {dls}\n"
        f"  pdf        : {pdf_url}\n"
        f"  details    : https://archive.org/details/{ident}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("title")
    ap.add_argument("author", nargs="?", default=None)
    ap.add_argument("--max", type=int, default=5)
    ap.add_argument("--json", action="store_true", help="saída crua em JSON")
    args = ap.parse_args()

    hits = search(args.title, args.author, args.max)
    if args.json:
        json.dump(hits, sys.stdout, indent=2, ensure_ascii=False)
        return 0

    if not hits:
        print("Nenhum resultado.")
        return 1

    print(f"=== {len(hits)} resultado(s) para '{args.title}'"
          + (f" por '{args.author}'" if args.author else "") + " ===\n")
    for i, doc in enumerate(hits, 1):
        print(f"[{i}]")
        print(format_hit(doc))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
