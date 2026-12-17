"""
Visualização interativa do grafo via pyvis.

Gera um HTML self-contained com um subgrafo representativo:
- Top-N entidades mais conectadas por tipo
- Todas as arestas entre elas (+ opcional: DocChunks conectados)
- Cores distintas por tipo de nó
- Cores distintas por tipo de aresta (agrupadas por camada: normativa,
  doutrinária, argumentativa)

Uso:
    python scripts/visualize_graph.py
    python scripts/visualize_graph.py --top 80 --with-chunks 30
    python scripts/visualize_graph.py --output graph.html
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


# ═══════════════════════════════════════════════════════════════
# Paleta por tipo de nó (camadas semânticas)
# ═══════════════════════════════════════════════════════════════

NODE_COLORS = {
    # Documental — amarelo
    "DocChunk": "#fbbf24",
    # Normativa — azul
    "Case": "#3b82f6",
    "Statute": "#1e40af",
    "Court": "#0ea5e9",
    # Doutrinária — verde
    "LegalPrinciple": "#10b981",
    "LegalTest": "#059669",
    "LegalDoctrine": "#047857",
    "StandardOfReview": "#065f46",
    "SuspectClassification": "#14532d",
    "LegalRight": "#34d399",
    "LegalConcept": "#86efac",
    # Estrutural — rosa
    "LegalElement": "#ec4899",
    "LegalException": "#f472b6",
}

# Tamanho do nó (hierarquia visual: mais importante = maior)
NODE_SIZES = {
    "DocChunk": 10,
    "Case": 22,
    "Statute": 22,
    "Court": 26,
    "LegalPrinciple": 20,
    "LegalDoctrine": 20,
    "LegalTest": 20,
    "StandardOfReview": 18,
    "SuspectClassification": 16,
    "LegalRight": 18,
    "LegalConcept": 14,
    "LegalElement": 14,
    "LegalException": 14,
}


# ═══════════════════════════════════════════════════════════════
# Paleta por tipo de relação
# ═══════════════════════════════════════════════════════════════

EDGE_COLORS = {
    # Normativas — azul
    "CITES": "#2563eb",
    "REFERENCES_STATUTE": "#1e3a8a",
    "DECIDED_BY": "#0284c7",
    # Doutrinárias — verde
    "DEFINES": "#059669",
    "HAS_ELEMENT": "#16a34a",
    "HAS_EXCEPTION": "#84cc16",
    "IS_TYPE_OF": "#4d7c0f",
    "APPLIES_WHEN": "#15803d",
    "CONTRASTS_WITH": "#ca8a04",
    "INTERPRETS": "#166534",
    "TRIGGERS_STANDARD": "#14532d",
    "HAS_RATIO": "#0891b2",
    # Argumentativas — laranja/vermelho
    "ESTABLISHED_BY": "#ea580c",
    "ESTABLISHES_STANDARD": "#c2410c",
    "APPLIED_IN": "#f59e0b",
    "SURVIVES_STANDARD": "#d97706",
    "FAILS_STANDARD": "#92400e",
    "RELYING_ON": "#b45309",
    "OVERRULED_BY": "#dc2626",
    "DISTINGUISHED_FROM": "#e11d48",
    "CONFLICTS_WITH": "#991b1b",
    "MODIFIED_BY": "#be123c",
    "ABROGATED_BY": "#7f1d1d",
}


def load_triples(path: Path):
    return [json.loads(l) for l in path.read_text().strip().split("\n") if l]


def select_subgraph(
    triples: list,
    top_per_type: int = 15,
    include_chunks: int = 20,
    exclude_types: set = None,
):
    """
    Seleciona um subgrafo representativo:
    - Para cada tipo de nó não excluído, pega as top-N entidades por grau
    - Mantém todas as arestas entre os nós selecionados
    - Opcionalmente inclui alguns DocChunks densamente conectados
    """
    exclude_types = exclude_types or set()

    # Grau por entidade (contando menções como subject ou object)
    degree = defaultdict(int)
    by_type = defaultdict(set)

    for t in triples:
        for role in ("subject", "object"):
            name = t[role]
            typ = t[f"{role}_type"]
            if typ in exclude_types:
                continue
            key = (typ, name)
            degree[key] += 1
            by_type[typ].add(name)

    # Selecionar top-N por tipo
    selected = set()  # set of (type, name)
    for typ, entities in by_type.items():
        scored = sorted(entities, key=lambda n: -degree[(typ, n)])
        pick = top_per_type
        if typ == "DocChunk":
            pick = include_chunks
        selected.update((typ, n) for n in scored[:pick])

    # Filtrar triples onde ambos endpoints estão selecionados
    sub_triples = []
    for t in triples:
        s_key = (t["subject_type"], t["subject"])
        o_key = (t["object_type"], t["object"])
        if s_key in selected and o_key in selected:
            sub_triples.append(t)

    return sub_triples, selected, degree


def build_pyvis(
    triples: list,
    selected: set,
    degree: dict,
    output_html: Path,
    height: str = "900px",
    full_mode: bool = False,
):
    from pyvis.network import Network

    net = Network(
        height=height,
        width="100%",
        bgcolor="#ffffff",
        font_color="#0f172a",
        directed=True,
        notebook=False,
        cdn_resources="in_line",
    )

    # Física — settle automaticamente, boa pra 50-300 nós
    if full_mode:
        # Para grafos grandes: layout ForceAtlas2 com stabilization limitada,
        # depois physics OFF pra browser não travar
        net.set_options('''
        {
          "nodes": {"borderWidth": 1, "shape": "dot", "font": {"size": 0}},
          "edges": {
            "smooth": false,
            "arrows": {"to": {"enabled": true, "scaleFactor": 0.3}},
            "font": {"size": 0},
            "width": 0.5
          },
          "physics": {
            "forceAtlas2Based": {
              "gravitationalConstant": -30,
              "centralGravity": 0.002,
              "springLength": 60,
              "springConstant": 0.02,
              "damping": 0.5
            },
            "solver": "forceAtlas2Based",
            "stabilization": {"iterations": 150, "updateInterval": 50},
            "minVelocity": 5
          },
          "interaction": {"hover": true, "tooltipDelay": 120}
        }
        ''')
    else:
        net.set_options('''
        {
          "nodes": {"borderWidth": 2, "shape": "dot"},
          "edges": {
            "smooth": {"enabled": true, "type": "dynamic"},
            "arrows": {"to": {"enabled": true, "scaleFactor": 0.6}},
            "font": {"size": 9, "color": "#475569"}
          },
          "physics": {
            "forceAtlas2Based": {
              "gravitationalConstant": -80,
              "centralGravity": 0.005,
              "springLength": 180,
              "springConstant": 0.05,
              "damping": 0.6
            },
            "solver": "forceAtlas2Based",
            "stabilization": {"iterations": 200}
          },
          "interaction": {"hover": true, "tooltipDelay": 120, "navigationButtons": true}
        }
        ''')

    # Adicionar nós
    for (typ, name) in selected:
        color = NODE_COLORS.get(typ, "#94a3b8")
        base_size = NODE_SIZES.get(typ, 14)
        deg = degree.get((typ, name), 1)
        if full_mode:
            # Tamanho reduzido pro browser aguentar
            size = min(max(3, 3 + deg * 0.1), 12)
            label = ""  # sem label visível — hover mostra
        else:
            size = min(base_size + deg * 0.3, base_size * 1.8)
            label = name[:30] + ("…" if len(name) > 30 else "")
        title = f"<b>{typ}</b>\n{name}\nGrau (menções): {deg}"
        node_id = f"{typ}::{name}"
        net.add_node(
            node_id, label=label, title=title, color=color, size=size,
            borderWidth=1 if full_mode else 2, borderWidthSelected=3,
        )

    # Adicionar arestas (dedup)
    added_edges = set()
    for t in triples:
        src = f"{t['subject_type']}::{t['subject']}"
        dst = f"{t['object_type']}::{t['object']}"
        rel = t["relation"]
        edge_key = (src, dst, rel)
        if edge_key in added_edges:
            continue
        added_edges.add(edge_key)

        color = EDGE_COLORS.get(rel, "#64748b")
        title = f"<b>{rel}</b>\n{t.get('evidence','')[:100]}"
        if full_mode:
            net.add_edge(src, dst, title=title, color=color, width=0.3)
        else:
            net.add_edge(
                src, dst,
                title=title, label=rel, color=color,
                width=1.5, font={"size": 7, "color": color},
            )

    # Gerar HTML
    output_html.parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(str(output_html))

    # Injetar legenda
    _inject_legend(output_html, selected, added_edges)


def _inject_legend(html_path: Path, selected: set, added_edges: set):
    """Injeta legenda de cores no HTML gerado."""
    types_in_viz = Counter(t for (t, _) in selected)
    rels_in_viz = Counter(rel for (_, _, rel) in added_edges)

    node_legend = "".join(
        f'<div class="item"><span class="dot" style="background:{NODE_COLORS.get(t,"#94a3b8")}"></span>'
        f'{t} <small>({n})</small></div>'
        for t, n in sorted(types_in_viz.items(), key=lambda x: -x[1])
    )
    edge_legend = "".join(
        f'<div class="item"><span class="bar" style="background:{EDGE_COLORS.get(r,"#64748b")}"></span>'
        f'{r} <small>({n})</small></div>'
        for r, n in sorted(rels_in_viz.items(), key=lambda x: -x[1])
    )

    legend_html = f'''
    <style>
      .legend {{
        position: fixed; top: 10px; right: 10px;
        max-height: 90vh; overflow-y: auto;
        width: 300px; padding: 12px 14px;
        background: #fff; border: 1px solid #e2e8f0; border-radius: 8px;
        font-family: system-ui, sans-serif; font-size: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        z-index: 999;
      }}
      .legend h3 {{ font-size: 13px; margin: 8px 0 4px; color: #334155; }}
      .legend h3:first-child {{ margin-top: 0; }}
      .legend .item {{ display: flex; align-items: center; margin: 3px 0; color: #475569; }}
      .legend .dot {{
        width: 12px; height: 12px; border-radius: 50%;
        margin-right: 8px; display: inline-block; flex-shrink: 0;
      }}
      .legend .bar {{
        width: 16px; height: 3px; margin-right: 8px;
        display: inline-block; flex-shrink: 0;
      }}
      .legend small {{ color: #94a3b8; margin-left: auto; }}
    </style>
    <div class="legend">
      <h3>🟢 Tipos de Nó ({sum(types_in_viz.values())})</h3>
      {node_legend}
      <h3>➜ Tipos de Relação ({sum(rels_in_viz.values())})</h3>
      {edge_legend}
    </div>
    '''

    html = html_path.read_text()
    html = html.replace("</body>", legend_html + "</body>")
    html_path.write_text(html)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import config

    parser = argparse.ArgumentParser(description="Visualização interativa do grafo")
    parser.add_argument("--triples", default=str(config.TRIPLES_DIR / "triples.jsonl"))
    parser.add_argument("--output", default=str(config.PROCESSED_DIR / "graph_visualization.html"))
    parser.add_argument("--top", type=int, default=15,
                        help="Top N entidades por tipo (exceto DocChunk)")
    parser.add_argument("--with-chunks", type=int, default=15,
                        help="Nº de DocChunks mais conectados a incluir")
    parser.add_argument("--skip-types", nargs="*", default=[],
                        help="Tipos a excluir (ex: LegalConcept)")
    parser.add_argument("--all", action="store_true",
                        help="Renderiza TODOS os nós/arestas.")
    parser.add_argument("--sample-pct", type=float, default=None,
                        help="Amostra X%% dos nós mais conectados por tipo (ex: 10)")
    args = parser.parse_args()

    triples_path = Path(args.triples)
    output_path = Path(args.output)

    print(f"Carregando triples de {triples_path}...")
    triples = load_triples(triples_path)
    print(f"Total: {len(triples)} triples")

    exclude = set(args.skip_types)

    if args.all:
        # Todos os nós e arestas (sem amostragem)
        selected = set()
        degree = defaultdict(int)
        for t in triples:
            for role in ("subject", "object"):
                name = t[role]
                typ = t[f"{role}_type"]
                if typ in exclude:
                    continue
                selected.add((typ, name))
                degree[(typ, name)] += 1
        sub_triples = [
            t for t in triples
            if (t["subject_type"], t["subject"]) in selected
            and (t["object_type"], t["object"]) in selected
        ]
    elif args.sample_pct is not None:
        # Amostragem estratificada: top X% por tipo, ranqueado por grau
        degree = defaultdict(int)
        by_type = defaultdict(set)
        for t in triples:
            for role in ("subject", "object"):
                name = t[role]
                typ = t[f"{role}_type"]
                if typ in exclude:
                    continue
                degree[(typ, name)] += 1
                by_type[typ].add(name)

        selected = set()
        pct = args.sample_pct / 100.0
        for typ, entities in by_type.items():
            n_pick = max(1, int(len(entities) * pct))
            top_ents = sorted(entities, key=lambda n: -degree[(typ, n)])[:n_pick]
            selected.update((typ, n) for n in top_ents)

        sub_triples = [
            t for t in triples
            if (t["subject_type"], t["subject"]) in selected
            and (t["object_type"], t["object"]) in selected
        ]
    else:
        sub_triples, selected, degree = select_subgraph(
            triples,
            top_per_type=args.top,
            include_chunks=args.with_chunks,
            exclude_types=exclude,
        )

    print(f"\nSubgrafo selecionado:")
    print(f"  Nós: {len(selected)}")
    print(f"  Arestas: {len(sub_triples)}")

    by_type = Counter(t for (t, _) in selected)
    print(f"\nPor tipo de nó:")
    for t, n in by_type.most_common():
        print(f"  {t:<25s} {n:>5d}")

    if args.all and len(selected) > 5000:
        est_mb = (len(selected) * 0.3 + len(sub_triples) * 0.3) / 1024
        print(f"\n⚠  Modo --all: HTML final ~{est_mb:.1f}MB. "
              f"Browser demora 1-3 min pra estabilizar.")

    print(f"\nGerando HTML interativo...")
    build_pyvis(sub_triples, selected, degree, output_path, full_mode=args.all)
    print(f"✓ Salvo em: {output_path}")
    print(f"  Abra no browser: file://{output_path.resolve()}")
