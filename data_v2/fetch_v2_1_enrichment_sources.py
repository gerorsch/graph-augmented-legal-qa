"""Fetch candidate enrichment sources for Legal-KG-Bench v2.1.

This script deliberately writes into a separate candidate corpus directory so
the v2 Phase 1 release remains reproducible. The first enrichment pass focuses
on high-yield ECHR and UK official guidance sources:

  - ECHR Case-Law Guides as PDFs.
  - ECHR thematic factsheets discovered from the factsheets page.
  - ICO UK GDPR guidance pages converted to plain text.

Outputs:
  - data/corpus_v2_1/{echr,uk_guidance}/...
  - data/corpus_v2_1/logs/download_manifest.json
  - data/corpus_v2_1/logs/download_manifest.md
  - data/corpus_v2_1/source_registry.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Iterable
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.request import Request, urlopen

import html2text


USER_AGENT = (
    "LegalKGBenchEnrichment/0.1 "
    "(academic legal KG/RAG research; source audit and reproducibility)"
)


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    title: str
    jurisdiction: str
    source_family: str
    corpus_role: str
    url: str
    license_category: str
    redistribution_status: str
    expected_relation_gain: str
    output_folder: str
    output_name: str
    content_type: str  # pdf | html_text
    notes: str = ""


@dataclass
class FetchRecord:
    source_id: str
    title: str
    jurisdiction: str
    source_family: str
    corpus_role: str
    url: str
    access_date: str
    license_category: str
    redistribution_status: str
    expected_relation_gain: str
    output_folder: str
    output_name: str
    local_path: str
    content_type: str
    sha256: str
    bytes: int
    status: str
    error: str = ""
    notes: str = ""


ECHR_GUIDES = [
    SourceSpec(
        source_id="echr_guide_art_2",
        title="ECHR Case-Law Guide: Article 2 - Right to life",
        jurisdiction="ECHR",
        source_family="ECHR Case-Law Guides",
        corpus_role="doctrinal_case_law_synthesis",
        url="https://ks.echr.coe.int/documents/d/echr-ks/guide_art_2_eng-pdf",
        license_category="ECHR website reuse terms",
        redistribution_status="needs_license_review",
        expected_relation_gain="high",
        output_folder="echr",
        output_name="echr_guide_article_2_right_to_life.pdf",
        content_type="pdf",
    ),
    SourceSpec(
        source_id="echr_guide_art_3",
        title="ECHR Case-Law Guide: Article 3 - Prohibition of torture",
        jurisdiction="ECHR",
        source_family="ECHR Case-Law Guides",
        corpus_role="doctrinal_case_law_synthesis",
        url="https://ks.echr.coe.int/documents/d/echr-ks/guide_art_3_eng-pdf",
        license_category="ECHR website reuse terms",
        redistribution_status="needs_license_review",
        expected_relation_gain="high",
        output_folder="echr",
        output_name="echr_guide_article_3_prohibition_of_torture.pdf",
        content_type="pdf",
    ),
    SourceSpec(
        source_id="echr_guide_art_5",
        title="ECHR Case-Law Guide: Article 5 - Liberty and security",
        jurisdiction="ECHR",
        source_family="ECHR Case-Law Guides",
        corpus_role="doctrinal_case_law_synthesis",
        url="https://ks.echr.coe.int/documents/d/echr-ks/guide_art_5_eng-pdf",
        license_category="ECHR website reuse terms",
        redistribution_status="needs_license_review",
        expected_relation_gain="high",
        output_folder="echr",
        output_name="echr_guide_article_5_liberty_security.pdf",
        content_type="pdf",
    ),
    SourceSpec(
        source_id="echr_guide_art_6_civil",
        title="ECHR Case-Law Guide: Article 6 - Fair trial (civil limb)",
        jurisdiction="ECHR",
        source_family="ECHR Case-Law Guides",
        corpus_role="doctrinal_case_law_synthesis",
        url="https://ks.echr.coe.int/documents/d/echr-ks/guide_art_6_eng-pdf",
        license_category="ECHR website reuse terms",
        redistribution_status="needs_license_review",
        expected_relation_gain="high",
        output_folder="echr",
        output_name="echr_guide_article_6_civil_fair_trial.pdf",
        content_type="pdf",
    ),
    SourceSpec(
        source_id="echr_guide_art_6_criminal",
        title="ECHR Case-Law Guide: Article 6 - Fair trial (criminal limb)",
        jurisdiction="ECHR",
        source_family="ECHR Case-Law Guides",
        corpus_role="doctrinal_case_law_synthesis",
        url="https://ks.echr.coe.int/documents/d/echr-ks/guide_art_6_criminal_eng-pdf",
        license_category="ECHR website reuse terms",
        redistribution_status="needs_license_review",
        expected_relation_gain="high",
        output_folder="echr",
        output_name="echr_guide_article_6_criminal_fair_trial.pdf",
        content_type="pdf",
    ),
    SourceSpec(
        source_id="echr_guide_art_8",
        title="ECHR Case-Law Guide: Article 8 - Private and family life",
        jurisdiction="ECHR",
        source_family="ECHR Case-Law Guides",
        corpus_role="doctrinal_case_law_synthesis",
        url="https://ks.echr.coe.int/documents/d/echr-ks/guide_art_8_eng-pdf",
        license_category="ECHR website reuse terms",
        redistribution_status="needs_license_review",
        expected_relation_gain="high",
        output_folder="echr",
        output_name="echr_guide_article_8_private_family_life.pdf",
        content_type="pdf",
    ),
    SourceSpec(
        source_id="echr_guide_art_10",
        title="ECHR Case-Law Guide: Article 10 - Freedom of expression",
        jurisdiction="ECHR",
        source_family="ECHR Case-Law Guides",
        corpus_role="doctrinal_case_law_synthesis",
        url="https://ks.echr.coe.int/documents/d/echr-ks/guide_art_10_eng-pdf",
        license_category="ECHR website reuse terms",
        redistribution_status="needs_license_review",
        expected_relation_gain="high",
        output_folder="echr",
        output_name="echr_guide_article_10_expression.pdf",
        content_type="pdf",
    ),
    SourceSpec(
        source_id="echr_guide_art_14_p12",
        title="ECHR Case-Law Guide: Article 14 and Protocol 12 - Non-discrimination",
        jurisdiction="ECHR",
        source_family="ECHR Case-Law Guides",
        corpus_role="doctrinal_case_law_synthesis",
        url="https://ks.echr.coe.int/documents/d/echr-ks/guide_art_14_art_1_protocol_12_eng-pdf",
        license_category="ECHR website reuse terms",
        redistribution_status="needs_license_review",
        expected_relation_gain="high",
        output_folder="echr",
        output_name="echr_guide_article_14_protocol_12_discrimination.pdf",
        content_type="pdf",
    ),
    SourceSpec(
        source_id="echr_guide_p1_1",
        title="ECHR Case-Law Guide: Article 1 Protocol 1 - Protection of property",
        jurisdiction="ECHR",
        source_family="ECHR Case-Law Guides",
        corpus_role="doctrinal_case_law_synthesis",
        url="https://ks.echr.coe.int/documents/d/echr-ks/guide_art_1_protocol_1_eng-pdf",
        license_category="ECHR website reuse terms",
        redistribution_status="needs_license_review",
        expected_relation_gain="high",
        output_folder="echr",
        output_name="echr_guide_protocol_1_article_1_property.pdf",
        content_type="pdf",
    ),
]


ICO_SEED_URLS = [
    "https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/",
    "https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/data-protection-principles/a-guide-to-the-data-protection-principles/",
    "https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/lawful-basis/",
    "https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/individual-rights/",
    "https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/accountability-and-governance/",
    "https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/controllers-and-processors/",
]

ICO_INCLUDE_PATTERNS = (
    "/uk-gdpr-guidance-and-resources/data-protection-principles/",
    "/uk-gdpr-guidance-and-resources/lawful-basis/",
    "/uk-gdpr-guidance-and-resources/individual-rights/",
    "/uk-gdpr-guidance-and-resources/accountability-and-governance/",
    "/uk-gdpr-guidance-and-resources/controllers-and-processors/",
)

FACTSHEET_KEYWORDS = (
    "data protection",
    "fair trial",
    "freedom of expression",
    "hate speech",
    "legal professional privilege",
    "mass surveillance",
    "detention",
    "domestic violence",
    "migration",
    "private life",
    "right to life",
    "terrorism",
    "whistleblowers",
)


def slugify(value: str, max_len: int = 90) -> str:
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value[:max_len].strip("_") or "untitled"


def request_bytes(url: str, timeout: int = 90) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def request_text(url: str) -> str:
    raw = request_bytes(url)
    return raw.decode("utf-8", errors="replace")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def html_to_text(html: str) -> str:
    converter = html2text.HTML2Text()
    converter.body_width = 0
    converter.ignore_images = True
    converter.ignore_links = False
    converter.mark_code = False
    text = converter.handle(html)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def extract_links(html: str, base_url: str) -> list[tuple[str, str]]:
    links: list[tuple[str, str]] = []
    for match in re.finditer(
        r'<a\b[^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
        html,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        href = match.group(1)
        label_html = match.group(2)
        label = re.sub(r"<[^>]+>", " ", label_html)
        label = re.sub(r"\s+", " ", label).strip()
        absolute = urldefrag(urljoin(base_url, href))[0]
        links.append((absolute, label))
    return links


def same_site(url: str, base_host: str) -> bool:
    return (urlparse(url).hostname or "") == base_host


def discover_ico_pages(max_pages: int) -> list[str]:
    queue = list(ICO_SEED_URLS)
    seen: set[str] = set()
    selected: list[str] = []
    host = "ico.org.uk"

    while queue and len(selected) < max_pages:
        url = queue.pop(0)
        if url in seen or not same_site(url, host):
            continue
        seen.add(url)
        try:
            html = request_text(url)
        except Exception as exc:  # noqa: BLE001
            print(f"[ico] failed to inspect {url}: {exc}", file=sys.stderr)
            continue
        selected.append(url)
        for href, _label in extract_links(html, url):
            path = urlparse(href).path
            if not any(pattern in path for pattern in ICO_INCLUDE_PATTERNS):
                continue
            if href not in seen and href not in queue:
                queue.append(href)
        time.sleep(0.05)
    return selected


def discover_echr_factsheets(max_factsheets: int) -> list[SourceSpec]:
    index_url = "https://www.echr.coe.int/factsheets"
    html = request_text(index_url)
    specs: list[SourceSpec] = []
    seen: set[str] = set()

    for href, label in extract_links(html, index_url):
        haystack = f"{label} {href}".lower()
        if not any(keyword in haystack for keyword in FACTSHEET_KEYWORDS):
            continue
        if ".pdf" not in href.lower() and "/documents/" not in href.lower():
            continue
        if href in seen:
            continue
        seen.add(href)
        clean_label = label or Path(urlparse(href).path).stem.replace("-", " ").replace("_", " ")
        specs.append(SourceSpec(
            source_id=f"echr_factsheet_{slugify(clean_label, 40)}",
            title=f"ECHR Factsheet: {clean_label}",
            jurisdiction="ECHR",
            source_family="ECHR Factsheets",
            corpus_role="case_law_topic_summary",
            url=href,
            license_category="ECHR website reuse terms",
            redistribution_status="needs_license_review",
            expected_relation_gain="high",
            output_folder="echr",
            output_name=f"echr_factsheet_{slugify(clean_label)}.pdf",
            content_type="pdf",
            notes="Discovered from ECHR factsheets page; verify update date in PDF.",
        ))
        if len(specs) >= max_factsheets:
            break
    return specs


def header_for_text(spec: SourceSpec) -> str:
    return "\n".join([
        f"Title: {spec.title}",
        f"Source URL: {spec.url}",
        f"Jurisdiction: {spec.jurisdiction}",
        f"Source family: {spec.source_family}",
        f"Corpus role: {spec.corpus_role}",
        f"License category: {spec.license_category}",
        f"Redistribution status: {spec.redistribution_status}",
        f"Retrieved: {date.today().isoformat()}",
        f"Notes: {spec.notes}",
        "",
        "=" * 80,
        "",
    ])


def fetch_spec(spec: SourceSpec, out_dir: Path, force: bool = False) -> FetchRecord:
    target_dir = out_dir / spec.output_folder
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / spec.output_name
    rel_target = target.relative_to(out_dir)

    if target.exists() and not force:
        payload = target.read_bytes()
        return FetchRecord(
            **{k: getattr(spec, k) for k in (
                "source_id", "title", "jurisdiction", "source_family",
                "corpus_role", "url", "license_category",
                "redistribution_status", "expected_relation_gain",
                "output_folder", "output_name", "content_type", "notes",
            )},
            access_date=date.today().isoformat(),
            local_path=str(rel_target),
            sha256=sha256_bytes(payload),
            bytes=len(payload),
            status="already_present",
        )

    try:
        if spec.content_type == "pdf":
            payload = request_bytes(spec.url)
        elif spec.content_type == "html_text":
            html = request_text(spec.url)
            payload = (header_for_text(spec) + html_to_text(html)).encode("utf-8")
        else:
            raise ValueError(f"Unsupported content type: {spec.content_type}")
        target.write_bytes(payload)
        status = "downloaded"
        error = ""
    except Exception as exc:  # noqa: BLE001 - becomes structured log data.
        payload = b""
        status = "error"
        error = repr(exc)

    return FetchRecord(
        **{k: getattr(spec, k) for k in (
            "source_id", "title", "jurisdiction", "source_family",
            "corpus_role", "url", "license_category",
            "redistribution_status", "expected_relation_gain",
            "output_folder", "output_name", "content_type", "notes",
        )},
        access_date=date.today().isoformat(),
        local_path=str(rel_target),
        sha256=sha256_bytes(payload) if payload else "",
        bytes=len(payload),
        status=status,
        error=error,
    )


def ico_specs(max_pages: int) -> list[SourceSpec]:
    urls = discover_ico_pages(max_pages)
    specs = []
    for idx, url in enumerate(urls, start=1):
        path = urlparse(url).path.strip("/")
        slug = slugify(path.split("/")[-1] or path.split("/")[-2])
        specs.append(SourceSpec(
            source_id=f"ico_uk_gdpr_{idx:03d}_{slug}",
            title=f"ICO UK GDPR guidance: {slug.replace('_', ' ')}",
            jurisdiction="UK",
            source_family="ICO",
            corpus_role="official_guidance",
            url=url,
            license_category="Open Government Licence v3.0",
            redistribution_status="likely_reusable",
            expected_relation_gain="high",
            output_folder="uk_guidance",
            output_name=f"ico_uk_gdpr_{idx:03d}_{slug}.txt",
            content_type="html_text",
            notes="Converted from ICO HTML guidance. Preserve source URL and retrieval date.",
        ))
    return specs


def write_manifest(out_dir: Path, records: list[FetchRecord]) -> None:
    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": date.today().isoformat(),
        "records": [asdict(record) for record in records],
    }
    (logs / "download_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    fieldnames = list(asdict(records[0]).keys()) if records else list(FetchRecord.__dataclass_fields__)
    with (out_dir / "source_registry.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(asdict(record))

    lines = [
        "# Legal-KG-Bench v2.1 Enrichment Download Manifest",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        "| status | source_id | local_path | bytes | url |",
        "|---|---|---|---:|---|",
    ]
    for record in records:
        lines.append(
            f"| {record.status} | `{record.source_id}` | `{record.local_path}` | "
            f"{record.bytes} | {record.url} |"
        )
    lines.append("")
    (logs / "download_manifest.md").write_text("\n".join(lines), encoding="utf-8")


def selected_specs(args: argparse.Namespace) -> list[SourceSpec]:
    batches = {item.strip() for item in args.batches.split(",") if item.strip()}
    specs: list[SourceSpec] = []
    if "echr_guides" in batches:
        specs.extend(ECHR_GUIDES)
    if "echr_factsheets" in batches:
        specs.extend(discover_echr_factsheets(args.max_factsheets))
    if "ico" in batches:
        specs.extend(ico_specs(args.max_ico_pages))
    return specs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/corpus_v2_1"))
    parser.add_argument(
        "--batches",
        default="echr_guides,ico",
        help="Comma-separated: echr_guides, echr_factsheets, ico",
    )
    parser.add_argument("--max-ico-pages", type=int, default=40)
    parser.add_argument("--max-factsheets", type=int, default=20)
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    specs = selected_specs(args)
    if args.dry_run:
        for spec in specs:
            print(f"{spec.source_id}\t{spec.output_folder}/{spec.output_name}\t{spec.url}")
        return 0

    records: list[FetchRecord] = []
    for idx, spec in enumerate(specs, start=1):
        print(f"[{idx}/{len(specs)}] {spec.source_id} -> {spec.output_folder}/{spec.output_name}")
        record = fetch_spec(spec, args.out_dir, force=args.force)
        records.append(record)
        if record.status == "error":
            print(f"  error: {record.error}", file=sys.stderr)
        else:
            print(f"  {record.status}: {record.bytes} bytes")
        if args.delay:
            time.sleep(args.delay)

    write_manifest(args.out_dir, records)
    errors = sum(1 for record in records if record.status == "error")
    print(f"\nrecords: {len(records)} | errors: {errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

