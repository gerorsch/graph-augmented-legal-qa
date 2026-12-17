"""
Extração de triples via OpenAI Batch API (50% mais barato, assíncrono).

Reaproveita EXATAMENTE o mesmo prompt híbrido, parsing e merge do caminho
síncrono (triple_extractor.build_chunk_prompt / assemble_chunk_triples), então
os triples resultantes são idênticos em formato aos da extração síncrona e
alimentam o mesmo pipeline de build (build_layer1..5).

Fluxo (assíncrono):
    1. submit  — Fase 1 determinística + monta requests, faz upload e cria os
                 batches no OpenAI; grava batch_manifest.json.
    2. status  — consulta o estado de cada batch (validating/in_progress/
                 finalizing/completed/failed/expired).
    3. ingest  — baixa as saídas dos batches concluídos, faz parse+merge e grava
                 triples.jsonl / extraction_results.jsonl / extraction_stats.json
                 + chunks.jsonl (igual ao caminho síncrono).

Uso:
    python -m src.extraction.batch_extractor submit \
        --chunks-file data/corpus_new/extraction_splits/phase1_current_primary_chunks.jsonl \
        --output-dir data/processed/triples_v3_primary --llm-model gpt-4o-mini
    python -m src.extraction.batch_extractor status --output-dir data/processed/triples_v3_primary
    python -m src.extraction.batch_extractor ingest --output-dir data/processed/triples_v3_primary

Limites do Batch API respeitados: <=50.000 requests por batch e <=200MB por
arquivo de input (split automático). Janela de conclusão: 24h.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")  # garante OPENAI_API_KEY carregado do .env

from src.extraction.triple_extractor import (  # noqa: E402
    ChunkTriples,
    assemble_chunk_triples,
    build_chunk_prompt,
    load_chunks_jsonl,
    _print_stats,
    _save_all_chunks,
    _save_progress,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Limites do OpenAI Batch API (conservadores).
MAX_REQUESTS_PER_BATCH = 45_000
MAX_BYTES_PER_FILE = 180 * 1024 * 1024  # 180MB (limite é 200MB)
MAX_TOKENS = 2000
COMPLETION_WINDOW = "24h"


def _get_client():
    from openai import OpenAI
    return OpenAI()  # lê OPENAI_API_KEY do ambiente


def _manifest_path(output_dir: Path) -> Path:
    return output_dir / "batch_manifest.json"


# ─────────────────────────────────────────────────────────────────────────
# submit
# ─────────────────────────────────────────────────────────────────────────

def _build_request_line(chunk: dict, model: str) -> str:
    prompt, _, _ = build_chunk_prompt(chunk)
    req = {
        "custom_id": chunk["chunk_id"],
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model,
            "max_tokens": MAX_TOKENS,
            "messages": [{"role": "user", "content": prompt}],
        },
    }
    return json.dumps(req, ensure_ascii=False)


def _write_input_files(chunks: list, model: str, output_dir: Path) -> list:
    """Escreve os JSONL de input, fazendo split por contagem e por tamanho."""
    batch_dir = output_dir / "batch_input"
    batch_dir.mkdir(parents=True, exist_ok=True)
    files = []
    part = 0
    fh = None
    count = 0
    nbytes = 0

    def _open_new():
        nonlocal fh, part, count, nbytes
        if fh is not None:
            fh.close()
        path = batch_dir / f"requests_part{part:03d}.jsonl"
        files.append({"part": part, "path": str(path), "n_requests": 0})
        fh = open(path, "w")
        count = 0
        nbytes = 0
        part += 1
        return fh

    fh = _open_new()
    seen = set()
    for chunk in chunks:
        cid = chunk["chunk_id"]
        if cid in seen:  # custom_id deve ser único dentro do batch
            continue
        seen.add(cid)
        line = _build_request_line(chunk, model)
        lb = len(line.encode()) + 1
        if count >= MAX_REQUESTS_PER_BATCH or (nbytes + lb) > MAX_BYTES_PER_FILE:
            fh = _open_new()
        fh.write(line + "\n")
        count += 1
        nbytes += lb
        files[-1]["n_requests"] = count
    if fh is not None:
        fh.close()
    files = [f for f in files if f["n_requests"] > 0]
    logger.info(f"Input em {len(files)} arquivo(s): "
                f"{sum(f['n_requests'] for f in files)} requests no total")
    return files


def submit(chunks_file: Path, output_dir: Path, model: str) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = _manifest_path(output_dir)
    if manifest_path.exists():
        logger.warning(f"{manifest_path} já existe — abortando para não duplicar custo. "
                       f"Remova-o se quiser resubmeter.")
        return json.loads(manifest_path.read_text())

    chunks = load_chunks_jsonl(chunks_file)
    # Preserva TODOS os chunks (benchmark + retrieval fallback), igual ao síncrono.
    _save_all_chunks(chunks, output_dir)

    input_files = _write_input_files(chunks, model, output_dir)
    client = _get_client()

    batches = []
    for f in input_files:
        logger.info(f"Upload {f['path']} ({f['n_requests']} requests)...")
        with open(f["path"], "rb") as fh:
            uploaded = client.files.create(file=fh, purpose="batch")
        batch = client.batches.create(
            input_file_id=uploaded.id,
            endpoint="/v1/chat/completions",
            completion_window=COMPLETION_WINDOW,
            metadata={"part": str(f["part"]), "output_dir": str(output_dir)},
        )
        logger.info(f"  batch {batch.id} criado (status={batch.status})")
        batches.append({
            "part": f["part"],
            "input_file": f["path"],
            "input_file_id": uploaded.id,
            "batch_id": batch.id,
            "n_requests": f["n_requests"],
        })

    manifest = {
        "model": model,
        "chunks_file": str(chunks_file),
        "output_dir": str(output_dir),
        "completion_window": COMPLETION_WINDOW,
        "n_requests_total": sum(b["n_requests"] for b in batches),
        "batches": batches,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    logger.info(f"Manifest salvo em {manifest_path}. "
                f"Acompanhe com: status; depois: ingest.")
    return manifest


# ─────────────────────────────────────────────────────────────────────────
# status
# ─────────────────────────────────────────────────────────────────────────

def status(output_dir: Path) -> dict:
    manifest = json.loads(_manifest_path(output_dir).read_text())
    client = _get_client()
    all_done = True
    summary = []
    for b in manifest["batches"]:
        batch = client.batches.retrieve(b["batch_id"])
        rc = getattr(batch, "request_counts", None)
        done = getattr(rc, "completed", 0) if rc else 0
        failed = getattr(rc, "failed", 0) if rc else 0
        total = getattr(rc, "total", b["n_requests"]) if rc else b["n_requests"]
        logger.info(f"part {b['part']}: {batch.status}  "
                    f"({done}/{total} done, {failed} failed)  batch={b['batch_id']}")
        summary.append({"part": b["part"], "status": batch.status,
                        "completed": done, "failed": failed, "total": total,
                        "output_file_id": getattr(batch, "output_file_id", None),
                        "error_file_id": getattr(batch, "error_file_id", None)})
        if batch.status != "completed":
            all_done = False
    logger.info("TODOS concluídos ✓ — rode `ingest`." if all_done
                else "Ainda processando — rode `status` novamente mais tarde.")
    return {"all_done": all_done, "batches": summary}


# ─────────────────────────────────────────────────────────────────────────
# ingest
# ─────────────────────────────────────────────────────────────────────────

def ingest(output_dir: Path, allow_partial: bool = False) -> dict:
    manifest = json.loads(_manifest_path(output_dir).read_text())
    client = _get_client()

    # 1) Baixa todas as respostas: custom_id -> texto da resposta
    responses = {}
    errors = {}
    for b in manifest["batches"]:
        batch = client.batches.retrieve(b["batch_id"])
        if batch.status != "completed":
            msg = f"part {b['part']} status={batch.status} (não concluído)"
            if not allow_partial:
                raise RuntimeError(f"{msg}. Use status até todos completarem, "
                                   f"ou --allow-partial para ingerir o que houver.")
            logger.warning(msg + " — pulando")
            continue
        if not batch.output_file_id:
            logger.warning(f"part {b['part']} sem output_file_id — pulando")
            continue
        content = client.files.content(batch.output_file_id).text
        for line in content.splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            cid = rec.get("custom_id")
            resp = rec.get("response") or {}
            if resp.get("status_code") == 200:
                try:
                    responses[cid] = resp["body"]["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError):
                    errors[cid] = "malformed response body"
            else:
                errors[cid] = f"status_code={resp.get('status_code')}"

    logger.info(f"Respostas OK: {len(responses)}  |  com erro: {len(errors)}")

    # 2) Reconstrói pre_entities/source_context (determinístico) e faz parse+merge
    chunks = load_chunks_jsonl(Path(manifest["chunks_file"]))
    by_id = {c["chunk_id"]: c for c in chunks}

    all_triples = []
    all_results = []
    relation_counts = {}
    entity_counts = {}
    for cid, chunk in by_id.items():
        result = ChunkTriples(chunk_id=cid, chunk_text=chunk["text"][:500],
                              source_doc=chunk["doc_name"])
        if cid in responses:
            _, pre_entities, source_context = build_chunk_prompt(chunk)
            assemble_chunk_triples(result, responses[cid], chunk,
                                   pre_entities, source_context)
        elif cid in errors:
            result.error = errors[cid]
        else:
            result.error = "missing in batch output"
        all_results.append(result)
        for t in result.triples:
            all_triples.append(t)
            relation_counts[t.relation] = relation_counts.get(t.relation, 0) + 1
            for ent, etype in [(t.subject, t.subject_type), (t.object, t.object_type)]:
                entity_counts[f"{etype}:{ent}"] = entity_counts.get(f"{etype}:{ent}", 0) + 1

    triples_file = output_dir / "triples.jsonl"
    results_file = output_dir / "extraction_results.jsonl"
    _save_progress(triples_file, results_file, all_triples, all_results)

    stats = {
        "extraction_mode": "openai_batch",
        "model": manifest["model"],
        "total_chunks_target": len(by_id),
        "chunks_processed": len(all_results),
        "chunks_with_triples": sum(1 for r in all_results if r.triples),
        "chunks_with_errors": sum(1 for r in all_results if r.error),
        "total_triples": len(all_triples),
        "avg_triples_per_chunk": len(all_triples) / max(len(all_results), 1),
        "unique_entities": len(entity_counts),
        "relation_distribution": dict(sorted(
            relation_counts.items(), key=lambda x: x[1], reverse=True)),
        "top_entities": sorted(
            entity_counts.items(), key=lambda x: x[1], reverse=True)[:30],
    }
    (output_dir / "extraction_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False))
    _print_stats(stats)
    logger.info(f"Triples salvos em {triples_file}")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Extração de triples via OpenAI Batch API")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sub = sub.add_parser("submit", help="prepara, faz upload e cria os batches")
    p_sub.add_argument("--chunks-file", required=True)
    p_sub.add_argument("--output-dir", required=True)
    p_sub.add_argument("--llm-model", default="gpt-4o-mini")

    p_st = sub.add_parser("status", help="consulta o estado dos batches")
    p_st.add_argument("--output-dir", required=True)

    p_in = sub.add_parser("ingest", help="baixa e processa as saídas concluídas")
    p_in.add_argument("--output-dir", required=True)
    p_in.add_argument("--allow-partial", action="store_true",
                      help="ingere apenas os batches já concluídos")

    args = parser.parse_args()
    if args.cmd == "submit":
        submit(Path(args.chunks_file), Path(args.output_dir), args.llm_model)
    elif args.cmd == "status":
        status(Path(args.output_dir))
    elif args.cmd == "ingest":
        ingest(Path(args.output_dir), allow_partial=getattr(args, "allow_partial", False))


if __name__ == "__main__":
    main()
