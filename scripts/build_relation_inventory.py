"""
Gera o inventário de relações (docs/07) a partir de uma release.

Lê `ontology.json` (relações declaradas + categorias) e
`layer3_enriched/edges_enriched.jsonl` (grafo entity-only) e emite o markdown:
resumo + distribuição por relação (edges, %, chunks/edge, multi-chunk) +
catálogo por categoria com exemplos reais.

Uso:
    python scripts/build_relation_inventory.py \
        --release-dir data/releases/legal_kg_v3 --out docs/07_inventario_relacoes.md
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--examples-per-relation", type=int, default=2)
    args = ap.parse_args()

    rel_dir = Path(args.release_dir)
    onto = json.loads((rel_dir / "ontology.json").read_text())
    rel_meta = onto["relation_types"]
    declared = list(rel_meta)
    edges = load_jsonl(rel_dir / "layer3_enriched" / "edges_enriched.jsonl")
    version = onto.get("dataset_version", rel_dir.name)

    by_rel = defaultdict(list)
    for e in edges:
        by_rel[e["relation"]].append(e)

    total = len(edges)
    present = [r for r in declared if by_rel.get(r)]
    absent = [r for r in declared if not by_rel.get(r)]
    multi = sum(1 for e in edges if e.get("n_distinct_chunks", 1) > 1)

    cat_order = {"normative": 0, "doctrinal": 1, "argumentative": 2}
    cat_pt = {"normative": "normativa", "doctrinal": "doutrinaria",
              "argumentative": "argumentativa"}

    def cat(r):
        return rel_meta[r].get("category", "?")

    L = []
    L.append("# Inventário de relações do Legal KG")
    L.append("")
    L.append(f"Gerado automaticamente de `{rel_dir}` "
             f"(`scripts/build_relation_inventory.py`). Dataset: `{version}`.")
    L.append("")
    L.append("Fontes: `ontology.json` + `layer3_enriched/edges_enriched.jsonl` "
             "(grafo entity-only — exclui CITES/REFERENCES_STATUTE com origem "
             "DocChunk, que vivem em `chunk_mentions`).")
    L.append("")
    L.append("## Resumo")
    L.append("")
    L.append(f"- Tipos de relação declarados na ontologia: **{len(declared)}**.")
    L.append(f"- Tipos presentes no grafo enriquecido: **{len(present)}**.")
    L.append(f"- Total de arestas entity-only: **{total:,}**.")
    pct_multi = 100 * multi / total if total else 0
    L.append(f"- Arestas com mais de um chunk de evidência: **{multi}** ({pct_multi:.2f}%).")
    L.append(f"- Declaradas mas sem arestas: {', '.join(f'`{r}`' for r in absent) or '—'}.")
    L.append("")
    L.append("## Distribuição por relação")
    L.append("")
    L.append("| Relação | Categoria | Arestas | % do grafo | Chunks/aresta média | Max chunks | Arestas multi-chunk |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    rows = sorted(present, key=lambda r: (cat_order.get(cat(r), 9), -len(by_rel[r])))
    for r in rows:
        es = by_rel[r]
        nc = [e.get("n_distinct_chunks", 1) for e in es]
        avg = sum(nc) / len(nc)
        mc = sum(1 for x in nc if x > 1)
        L.append(f"| `{r}` | {cat_pt.get(cat(r), cat(r))} | {len(es)} | "
                 f"{100*len(es)/total:.2f}% | {avg:.2f} | {max(nc)} | {mc} |")
    L.append("")
    L.append("## Catálogo das relações")
    for c in ("normative", "doctrinal", "argumentative"):
        L.append("")
        L.append(f"### Categoria {cat_pt[c]}")
        for r in [r for r in present if cat(r) == c]:
            es = by_rel[r]
            L.append("")
            L.append(f"#### `{r}`")
            L.append("")
            L.append(rel_meta[r].get("description", "").strip() or "_(sem descrição)_")
            L.append("")
            L.append(f"- Arestas: {len(es)} · domínio {rel_meta[r].get('domain')} → "
                     f"range {rel_meta[r].get('range')}")
            for e in es[:args.examples_per_relation]:
                ch = (e.get("source_chunks") or ["—"])[0]
                L.append(f"  - `{e['source']}` --{r}--> `{e['target']}` (chunk `{ch}`)")
    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"Wrote {args.out}: {len(declared)} declared / {len(present)} present, "
          f"{total:,} edges")


if __name__ == "__main__":
    main()
