"""
Legal corpus downloader for GraphRAG research.

Baixa livros do manifesto YAML (Tiers A e B: CC e domínio público).
Não baixa material com copyright comercial — para Tier C, use as alternativas
listadas no README (biblioteca da universidade, COMUT/BDTD, contato direto
com editoras para fins de pesquisa, HeinOnline via TJPE, etc.).

Recursos:
  - Download assíncrono com limite de concorrência por domínio (cortesia)
  - Retomada automática via arquivos .part
  - Verificação SHA-256 (opcional, quando informado no manifesto)
  - Deduplicação por SHA-256 contra a pasta de destino
  - Retry exponencial em falhas transitórias
  - Filtros por tier, área, e dry-run
  - Log estruturado em JSONL para reprodutibilidade
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import httpx
import yaml
from tqdm.asyncio import tqdm

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------

USER_AGENT = (
    "LegalCorpusDownloader/1.0 (academic research; "
    "GraphRAG study at TJPE / mestrado; contact: <seu-email>)"
)

# Limite de conexões simultâneas por host. Sites como Gutenberg e
# archive.org pedem cortesia; CALI, Wikimedia e GitHub aguentam mais.
PER_HOST_CONCURRENCY = {
    "www.gutenberg.org": 2,
    "gutenberg.org": 2,
    "archive.org": 2,
    "ia801.us.archive.org": 2,
    "ia802.us.archive.org": 2,
    "commons.wikimedia.org": 4,
    "upload.wikimedia.org": 4,
    "www.cali.org": 3,
    "opencasebook.org": 3,
    "open.umn.edu": 3,
    "default": 4,
}

# Timeout generoso porque alguns PDFs de tratados antigos passam de 100 MB.
HTTP_TIMEOUT = httpx.Timeout(connect=30.0, read=180.0, write=60.0, pool=60.0)

CHUNK_SIZE = 1 << 16  # 64 KiB


# ---------------------------------------------------------------------------
# Modelo do manifesto
# ---------------------------------------------------------------------------


@dataclass
class BookEntry:
    id: str
    title: str
    authors: list[str]
    url: str
    fmt: str  # 'pdf', 'epub', 'docx', 'txt'
    license: str  # 'public-domain', 'CC-BY', 'CC-BY-NC-SA', etc.
    tier: str  # 'A' | 'B'
    area: list[str] = field(default_factory=list)
    source: str | None = None  # 'gutenberg' | 'archive.org' | 'cali' | ...
    expected_sha256: str | None = None
    notes: str | None = None
    skip: bool = False  # marque true para entradas ainda sem URL final

    @property
    def filename(self) -> str:
        safe_id = re.sub(r"[^A-Za-z0-9._-]+", "_", self.id)
        return f"{safe_id}.{self.fmt}"


def load_manifest(path: Path) -> list[BookEntry]:
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    entries: list[BookEntry] = []
    seen_ids: set[str] = set()
    for item in raw["books"]:
        entry = BookEntry(**item)
        if entry.id in seen_ids:
            raise ValueError(f"ID duplicado no manifesto: {entry.id}")
        seen_ids.add(entry.id)
        entries.append(entry)
    return entries


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def host_of(url: str) -> str:
    return urlparse(url).hostname or "default"


def existing_hashes(out_dir: Path) -> dict[str, Path]:
    """Mapeia SHA-256 -> caminho para deduplicação, igual ao seu pipeline atual."""
    index: dict[str, Path] = {}
    for pdf in out_dir.glob("*"):
        if pdf.is_file() and not pdf.name.endswith(".part"):
            try:
                index[sha256_file(pdf)] = pdf
            except OSError:
                continue
    return index


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


class Downloader:
    def __init__(
        self,
        out_dir: Path,
        log_path: Path,
        max_retries: int = 4,
        global_concurrency: int = 8,
    ) -> None:
        self.out_dir = out_dir
        self.log_path = log_path
        self.max_retries = max_retries
        self.host_locks: dict[str, asyncio.Semaphore] = {}
        self.global_sem = asyncio.Semaphore(global_concurrency)

    def host_sem(self, url: str) -> asyncio.Semaphore:
        host = host_of(url)
        if host not in self.host_locks:
            limit = PER_HOST_CONCURRENCY.get(host, PER_HOST_CONCURRENCY["default"])
            self.host_locks[host] = asyncio.Semaphore(limit)
        return self.host_locks[host]

    def log(self, record: dict) -> None:
        record["ts"] = time.time()
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    async def fetch_one(
        self,
        client: httpx.AsyncClient,
        entry: BookEntry,
        existing_by_hash: dict[str, Path],
    ) -> dict:
        target = self.out_dir / entry.filename
        part = target.with_suffix(target.suffix + ".part")

        if target.exists() and entry.expected_sha256:
            actual = sha256_file(target)
            if actual == entry.expected_sha256:
                return {"id": entry.id, "status": "already_ok", "path": str(target)}
            else:
                logging.warning("Hash divergente em %s, refazendo download", target)
                target.unlink()

        if target.exists() and target.stat().st_size == 0:
            logging.warning("Arquivo vazio em %s, refazendo download", target)
            target.unlink()

        if target.exists() and not entry.expected_sha256:
            return {"id": entry.id, "status": "already_present", "path": str(target)}

        async with self.global_sem, self.host_sem(entry.url):
            for attempt in range(1, self.max_retries + 1):
                try:
                    headers = {}
                    resume_from = part.stat().st_size if part.exists() else 0
                    if resume_from > 0:
                        headers["Range"] = f"bytes={resume_from}-"

                    async with client.stream(
                        "GET", entry.url, headers=headers, follow_redirects=True
                    ) as resp:
                        # Se o servidor não suporta Range, recomeça do zero.
                        if resume_from > 0 and resp.status_code == 200:
                            part.unlink(missing_ok=True)
                            resume_from = 0
                        if resp.status_code not in (200, 206):
                            raise httpx.HTTPStatusError(
                                f"Unexpected status {resp.status_code}",
                                request=resp.request,
                                response=resp,
                            )
                        resp.raise_for_status()

                        total = int(resp.headers.get("content-length", 0))
                        if total and resume_from:
                            total += resume_from

                        mode = "ab" if resume_from else "wb"
                        with part.open(mode) as fh:
                            with tqdm(
                                total=total or None,
                                initial=resume_from,
                                unit="B",
                                unit_scale=True,
                                desc=entry.id[:40],
                                leave=False,
                            ) as pbar:
                                async for chunk in resp.aiter_bytes(CHUNK_SIZE):
                                    fh.write(chunk)
                                    pbar.update(len(chunk))

                    if part.stat().st_size == 0:
                        part.unlink(missing_ok=True)
                        raise ValueError("download retornou arquivo vazio")

                    # Verificação opcional de hash
                    digest = sha256_file(part)
                    if entry.expected_sha256 and digest != entry.expected_sha256:
                        part.unlink(missing_ok=True)
                        raise ValueError(
                            f"SHA-256 divergente: esperado "
                            f"{entry.expected_sha256}, obtido {digest}"
                        )

                    # Dedup contra o que já existe no destino
                    if digest in existing_by_hash:
                        part.unlink(missing_ok=True)
                        return {
                            "id": entry.id,
                            "status": "duplicate_of",
                            "duplicate_of": str(existing_by_hash[digest]),
                            "sha256": digest,
                        }

                    part.rename(target)
                    existing_by_hash[digest] = target
                    return {
                        "id": entry.id,
                        "status": "ok",
                        "path": str(target),
                        "sha256": digest,
                        "bytes": target.stat().st_size,
                    }

                except (httpx.HTTPError, OSError, ValueError) as exc:
                    wait = min(60, 2 ** attempt)
                    logging.warning(
                        "Tentativa %d/%d falhou para %s (%s) — retry em %ds",
                        attempt, self.max_retries, entry.id, exc, wait,
                    )
                    if attempt == self.max_retries:
                        return {
                            "id": entry.id,
                            "status": "failed",
                            "error": str(exc),
                            "url": entry.url,
                        }
                    await asyncio.sleep(wait)

        return {"id": entry.id, "status": "failed", "error": "esgotou retries"}

    async def run(self, entries: list[BookEntry]) -> list[dict]:
        existing_by_hash = existing_hashes(self.out_dir)
        results: list[dict] = []

        # Limites por domínio:
        limits = httpx.Limits(max_connections=20, max_keepalive_connections=10)
        try:
            import h2  # noqa: F401
            http2_enabled = True
        except ImportError:
            http2_enabled = False
            logging.warning(
                "Pacote opcional 'h2' não instalado; usando HTTP/1.1. "
                "Para HTTP/2, instale as dependências de requirements.txt."
            )
        async with httpx.AsyncClient(
            timeout=HTTP_TIMEOUT,
            limits=limits,
            headers={"User-Agent": USER_AGENT},
            http2=http2_enabled,
        ) as client:
            tasks = [
                asyncio.create_task(self.fetch_one(client, e, existing_by_hash))
                for e in entries
            ]
            for coro in asyncio.as_completed(tasks):
                res = await coro
                self.log(res)
                results.append(res)
                status = res["status"]
                if status in ("ok", "already_ok", "already_present"):
                    logging.info("OK   %s -> %s", res["id"], res.get("path", ""))
                elif status == "duplicate_of":
                    logging.info(
                        "DUP  %s == %s", res["id"], res["duplicate_of"]
                    )
                else:
                    logging.error("FAIL %s: %s", res["id"], res.get("error"))
        return results


# ---------------------------------------------------------------------------
# Filtros e CLI
# ---------------------------------------------------------------------------


def filter_entries(
    entries: Iterable[BookEntry],
    tiers: set[str] | None,
    areas: set[str] | None,
    only_ids: set[str] | None,
) -> list[BookEntry]:
    out: list[BookEntry] = []
    for e in entries:
        if e.skip:
            continue
        if tiers and e.tier not in tiers:
            continue
        if areas and not (set(a.lower() for a in e.area) & {a.lower() for a in areas}):
            continue
        if only_ids and e.id not in only_ids:
            continue
        out.append(e)
    return out


def summarize(results: list[dict]) -> None:
    counts: dict[str, int] = defaultdict(int)
    total_bytes = 0
    for r in results:
        counts[r["status"]] += 1
        total_bytes += r.get("bytes", 0) or 0
    print("\n=== Resumo ===")
    for status, n in sorted(counts.items()):
        print(f"  {status:18s} {n}")
    print(f"  total_bytes        {total_bytes / (1024**2):.1f} MiB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--manifest", type=Path, default=Path("corpus_manifest.yaml"))
    ap.add_argument("--out", type=Path, default=Path("data/corpus_new"))
    ap.add_argument("--log", type=Path, default=Path("download.jsonl"))
    ap.add_argument("--tier", action="append", help="A, B (pode repetir)")
    ap.add_argument("--area", action="append", help="contracts, torts, ... (pode repetir)")
    ap.add_argument("--id", action="append", help="ID exato; pode repetir")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    entries = load_manifest(args.manifest)
    selected = filter_entries(
        entries,
        tiers=set(args.tier) if args.tier else None,
        areas=set(args.area) if args.area else None,
        only_ids=set(args.id) if args.id else None,
    )

    if not selected:
        print("Nenhuma entrada selecionada com esses filtros.")
        return 1

    print(f"Selecionados: {len(selected)} / {len(entries)} no manifesto")
    for e in selected:
        print(f"  [{e.tier}] {e.id:40s} {e.fmt:5s} {e.url}")

    if args.dry_run:
        return 0

    args.out.mkdir(parents=True, exist_ok=True)

    downloader = Downloader(
        out_dir=args.out,
        log_path=args.log,
        max_retries=args.max_retries,
        global_concurrency=args.concurrency,
    )
    results = asyncio.run(downloader.run(selected))
    summarize(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
