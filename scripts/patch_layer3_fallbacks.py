"""
Patch para Layer 3 Step 3 — re-processa entidades cujo description caiu em fallback
(formato: 'A {Type} entity referring to ...').

Causa do fallback: entidade não tem evidence em entity-to-entity edges (só aparece
em chunk_mentions). O Step 3 original consultou só evidence.jsonl, perdendo essas.

Estratégia do patch: amplia o pool de evidências para incluir:
1. evidence.jsonl (já usado, mas vai ter zero pra esses casos)
2. chunk_mentions.jsonl (DocChunk → entity, traz o contexto da menção)
3. chunks.jsonl text snippets (top-3 chunks que mencionam, truncados)

Re-roda apenas os fallbacks. Cache é mantido pelos sucessos anteriores.

Uso:
    python scripts/patch_layer3_fallbacks.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

DATASET_VERSION = "legal_kg_v1"
RELEASE_DIR = config.PROJECT_ROOT / "data" / "releases" / DATASET_VERSION
LAYER3 = RELEASE_DIR / "layer3_enriched"
CACHE_DIR = config.PROCESSED_DIR / "layer3_cache"
NODE_CACHE = CACHE_DIR / "node_descriptions.json"

DESCRIPTION_PROMPT = """You are a legal AI assistant. For each of the following legal entities, write a concise 1-2 sentence description suitable for a knowledge graph. Base the description on the provided context excerpts. Do not invent facts.

Output format: one line per entity, EXACTLY in this format:
ENTITY_ID: description

Entities:
{entities_block}

Descriptions:"""


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().strip().split("\n") if l]


def main():
    print(f"=== Patching Layer 3 fallback descriptions ===\n")

    # Load
    nc = json.loads(NODE_CACHE.read_text())
    nodes = load_jsonl(LAYER3 / "nodes_enriched.jsonl")
    chunk_mentions = load_jsonl(LAYER3 / "chunk_mentions.jsonl")
    entity_to_chunks = load_jsonl(LAYER3 / "entity_to_chunks.jsonl")
    chunks = load_jsonl(RELEASE_DIR / "layer1_raw" / "chunks.jsonl")
    chunks_by_id = {c["chunk_id"]: c for c in chunks}

    # Identify fallbacks
    fallback_pat = " entity referring to "
    fallback_node_ids = [n["node_id"] for n in nodes
                          if fallback_pat in nc.get(n["node_id"], "")]
    print(f"Fallback nodes to reprocess: {len(fallback_node_ids)}")

    # Build evidence pool: chunk_mentions + chunk text via entity_to_chunks
    e2c = {row["entity_id"]: row["chunk_ids"] for row in entity_to_chunks}
    mentions_by_entity: dict[str, list] = defaultdict(list)
    for cm in chunk_mentions:
        for m in cm["mentions"]:
            mentions_by_entity[m["entity_id"]].append({
                "chunk_id": cm["chunk_id"],
                "evidence": m.get("evidence", ""),
                "relation": m["relation"],
            })

    # Re-process in batches of 10
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv(config.PROJECT_ROOT / ".env")
    # Timeout 30s + max 2 retries pra evitar travar em uma única request
    client = OpenAI(timeout=30.0, max_retries=2)

    nodes_by_id = {n["node_id"]: n for n in nodes}
    batch_size = 10
    t0 = time.time()
    n_recovered = 0
    n_still_fallback = 0

    for i in range(0, len(fallback_node_ids), batch_size):
        batch_ids = fallback_node_ids[i:i + batch_size]
        block_lines = []
        for nid in batch_ids:
            n = nodes_by_id[nid]
            evidences = []
            # 1. chunk_mentions evidence
            for m in mentions_by_entity.get(nid, [])[:3]:
                if m["evidence"]:
                    evidences.append(m["evidence"])
            # 2. chunk text snippets (top-3 chunks)
            for cid in (e2c.get(nid) or [])[:3]:
                if cid in chunks_by_id:
                    txt = chunks_by_id[cid]["text"][:300]
                    evidences.append(txt)
            ev = " | ".join(e for e in evidences if e)[:800]
            ev = ev or "(no context available)"
            block_lines.append(
                f"- {nid} (type={n['type']}, name=\"{n['name']}\")\n"
                f"  Context: {ev}"
            )
        block = "\n\n".join(block_lines)

        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user",
                           "content": DESCRIPTION_PROMPT.format(entities_block=block)}],
                max_tokens=batch_size * 80,
                temperature=0.2,
            )
            answer = resp.choices[0].message.content.strip()
            for nid in batch_ids:
                desc = ""
                for line in answer.split("\n"):
                    if line.startswith(nid + ":"):
                        desc = line[len(nid) + 1:].strip()
                        break
                if desc and "entity referring to" not in desc.lower():
                    nc[nid] = desc
                    n_recovered += 1
                else:
                    n_still_fallback += 1
        except Exception as ex:
            print(f"  [warn] batch {i//batch_size} failed: {ex}")
            n_still_fallback += len(batch_ids)

        # Persist cache periodicamente
        if (i // batch_size) % 30 == 0:
            NODE_CACHE.write_text(json.dumps(nc, ensure_ascii=False))
            elapsed = time.time() - t0
            done = i + len(batch_ids)
            rate = done / max(elapsed, 1) * 60
            eta = (len(fallback_node_ids) - done) / max(rate / 60, 0.001)
            print(f"  {done}/{len(fallback_node_ids)} "
                  f"({rate:.0f}/min, ETA {eta/60:.1f}min, recovered={n_recovered})")

    NODE_CACHE.write_text(json.dumps(nc, ensure_ascii=False))

    # Re-inject in nodes_enriched.jsonl
    print(f"\nRecovered: {n_recovered}, still-fallback: {n_still_fallback}")
    print("Re-injecting descriptions into nodes_enriched.jsonl...")
    for n in nodes:
        n["description"] = nc.get(n["node_id"], "")
    out_path = LAYER3 / "nodes_enriched.jsonl"
    with out_path.open("w") as f:
        for n in nodes:
            f.write(json.dumps(n, ensure_ascii=False) + "\n")
    print(f"Done. Updated {out_path}")


if __name__ == "__main__":
    main()
