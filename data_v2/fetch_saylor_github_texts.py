"""Fetch Saylor open textbooks from their GitHub Pages mirrors.

Open Textbook Library still lists PDF endpoints for several Saylor books, but
those endpoints currently redirect to the generic Saylor landing page. This
script preserves the usable public text by crawling the official GitHub Pages
mirrors and converting each section page to plain text for the corpus pipeline.
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable
from urllib.parse import urljoin, urldefrag
from urllib.request import Request, urlopen

import html2text


USER_AGENT = (
    "LegalCorpusDownloader/1.0 (academic research; "
    "GraphRAG study; Saylor GitHub Pages text mirror)"
)


@dataclass(frozen=True)
class SaylorBook:
    title: str
    authors: str
    catalog_url: str
    base_url: str
    output_name: str


BOOKS = [
    SaylorBook(
        title="Introduction to Contracts, Sales and Product Liability",
        authors="Don Mayer; Daniel Warner; George J. Siedel; Jethro K. Lieberman",
        catalog_url="https://open.umn.edu/opentextbooks/textbooks/277",
        base_url="https://saylordotorg.github.io/text_introduction-to-contracts-sales-and-product-liability/",
        output_name="saylor_introduction_contracts_sales_product_liability.txt",
    ),
    SaylorBook(
        title="Business Law and the Legal Environment",
        authors="Don Mayer; Daniel M. Warner; George J. Siedel",
        catalog_url="https://open.umn.edu/opentextbooks/textbooks/business-law-and-the-legal-environment",
        base_url="https://saylordotorg.github.io/text_business-law-and-the-legal-environment-v1.0-a/index.html",
        output_name="saylor_business_law_legal_environment.txt",
    ),
    SaylorBook(
        title="Advanced Business Law and the Legal Environment",
        authors=(
            "Don Mayer; Daniel Warner; George J. Siedel; "
            "Jethro K. Lieberman; Alyssa Rose Martina"
        ),
        catalog_url=(
            "https://open.umn.edu/opentextbooks/textbooks/"
            "advanced-business-law-and-the-legal-environment"
        ),
        base_url="https://saylordotorg.github.io/text_advanced-business-law-and-the-legal-environment/",
        output_name="saylor_advanced_business_law_legal_environment.txt",
    ),
]


def fetch(url: str) -> str:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8", errors="replace")


def html_links(index_html: str, base_url: str) -> list[str]:
    links: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(r'href=["\']([^"\']+\.html(?:#[^"\']*)?)["\']', index_html):
        raw_href = match.group(1)
        absolute = urldefrag(urljoin(base_url, raw_href))[0]
        if absolute.endswith("/index.html") or absolute in seen:
            continue
        if not absolute.startswith(base_url.rsplit("/", 1)[0]):
            continue
        seen.add(absolute)
        links.append(absolute)
    return links


def book_content(html: str) -> str:
    match = re.search(
        r'<div id="book-content">\s*(.*?)\s*</div>\s*<div id=navbar-bottom',
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if match:
        return match.group(1)
    return html


def to_text(html_fragments: Iterable[str]) -> str:
    converter = html2text.HTML2Text()
    converter.body_width = 0
    converter.ignore_images = True
    converter.ignore_links = True
    converter.mark_code = False

    parts = []
    for fragment in html_fragments:
        text = converter.handle(fragment)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def fetch_book(book: SaylorBook, out_dir: Path, delay: float) -> Path:
    base_url = book.base_url
    index_url = base_url if base_url.endswith("index.html") else urljoin(base_url, "index.html")
    index_html = fetch(index_url)
    links = html_links(index_html, index_url)
    if not links:
        raise RuntimeError(f"No HTML section links found for {book.title}")

    fragments = []
    for idx, link in enumerate(links, start=1):
        html = fetch(link)
        fragments.append(book_content(html))
        print(f"[{book.output_name}] {idx:03d}/{len(links):03d} {link}")
        if delay:
            time.sleep(delay)

    header = "\n".join(
        [
            f"Title: {book.title}",
            f"Authors: {book.authors}",
            "Publisher: Saylor Foundation",
            "License: CC BY-NC-SA (per Open Textbook Library catalog)",
            f"Catalog: {book.catalog_url}",
            f"Source mirror: {index_url}",
            f"Retrieved: {date.today().isoformat()}",
            "Corpus note: OTL/Saylor PDF endpoint returned the Saylor landing page; "
            "this text was converted from the official Saylor GitHub Pages mirror.",
            "",
            "=" * 80,
            "",
        ]
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    output_path = out_dir / book.output_name
    output_path.write_text(header + to_text(fragments) + "\n", encoding="utf-8")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/corpus_new/treatises"),
        help="Directory where consolidated .txt files will be written.",
    )
    parser.add_argument("--delay", type=float, default=0.05)
    args = parser.parse_args()

    for book in BOOKS:
        output_path = fetch_book(book, args.out_dir, args.delay)
        print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
