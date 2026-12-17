"""
GraphRetriever: retrieval simbólico sobre o knowledge graph.

Pipeline:
1. Seed detection — match lexical normalizado contra nomes de entidades.
2. Graph expansion — 1-2 hops a partir das seeds, via triples.
3. Scoring — combina score por relação, distância e co-occurrence.
4. Fact extraction — facts textuais que conectam seeds aos chunks retornados.

Não depende do LLM nem de Neo4j — tudo em memória com acesso O(1)
por entidade. Latência esperada <100ms por query sobre dataset atual
(14k entidades, 17k triples).

Uso:
    store = GraphStore(chunks_file, triples_file)
    retriever = GraphRetriever(store)
    result = retriever.retrieve("How does strict scrutiny apply?")
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from src.rag.graph_store import GraphStore, RetrievedChunk

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# Pesos por tipo de relação
# ═══════════════════════════════════════════════════════════════

RELATION_WEIGHTS = {
    # Doutrinárias — alto valor semântico
    "DEFINES":              1.00,
    "HAS_ELEMENT":          0.95,
    "APPLIES_WHEN":         0.90,
    "TRIGGERS_STANDARD":    0.90,
    "INTERPRETS":           0.90,
    # Argumentativas — conectam caso a conceito/principle
    "ESTABLISHED_BY":       0.85,
    "ESTABLISHES_STANDARD": 0.85,
    "APPLIED_IN":           0.80,
    "SURVIVES_STANDARD":    0.75,
    "FAILS_STANDARD":       0.75,
    "RELYING_ON":           0.70,
    # Normativas — mais genéricas
    "REFERENCES_STATUTE":   0.75,
    "HAS_RATIO":            0.85,
    "CITES":                0.70,
    "DECIDED_BY":           0.60,
    # Estruturais
    "HAS_EXCEPTION":        0.65,
    "IS_TYPE_OF":           0.70,
    # Conflitos / modificações
    "CONTRASTS_WITH":       0.55,
    "CONFLICTS_WITH":       0.50,
    "OVERRULED_BY":         0.50,
    "DISTINGUISHED_FROM":   0.50,
    "MODIFIED_BY":          0.60,
    "ABROGATED_BY":         0.50,
}
DEFAULT_RELATION_WEIGHT = 0.50

DISTANCE_WEIGHTS = {0: 1.00, 1: 0.70, 2: 0.40}


@dataclass
class GraphFact:
    """Fato extraído do grafo, formato human-readable."""
    subject: str
    subject_type: str
    relation: str
    object: str
    object_type: str
    chunk_id: str = ""
    evidence: str = ""

    def to_text(self) -> str:
        s_label = f"{self.subject_type}:{self.subject}"
        o_label = f"{self.object_type}:{self.object}"
        return f"{s_label} --[{self.relation}]--> {o_label}"

    def to_human(self) -> str:
        """Versão legível para LLM: "X {relation_verb} Y"."""
        return f"{self.subject} [{self.relation}] {self.object}"


@dataclass
class GraphRetrievalResult:
    """Saída estruturada do GraphRetriever."""
    query: str
    seeds: list[str] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)
    facts: list[GraphFact] = field(default_factory=list)
    # Diagnóstico
    num_candidates_before_cap: int = 0
    seed_matches: dict = field(default_factory=dict)  # seed_key → raw_span no query


class GraphRetriever:
    """Retriever simbólico sobre o knowledge graph em memória."""

    def __init__(
        self,
        store: GraphStore,
        max_seeds: int = 8,
        max_hops: int = 2,
        max_chunks: int = 30,
        max_chunks_per_seed: int = 8,
        cooccurrence_bonus_weight: float = 0.15,
        num_paths_weight: float = 0.10,
        entity_frequency_weight: float = 0.05,
    ):
        self.store = store
        self.max_seeds = max_seeds
        self.max_hops = max_hops
        self.max_chunks = max_chunks
        self.max_chunks_per_seed = max_chunks_per_seed
        self.cooccurrence_bonus_weight = cooccurrence_bonus_weight
        self.num_paths_weight = num_paths_weight
        self.entity_frequency_weight = entity_frequency_weight

    # ═══════════════════════════════════════════════════════════════
    # API pública
    # ═══════════════════════════════════════════════════════════════

    def retrieve(self, query: str) -> GraphRetrievalResult:
        result = GraphRetrievalResult(query=query)

        # 1. Seed detection
        seeds, seed_spans = self._find_seeds(query)
        result.seeds = seeds
        result.seed_matches = seed_spans

        if not seeds:
            return result  # Sem seeds → nada a expandir

        # 2. Graph expansion (BFS até max_hops, retornando paths)
        chunk_paths = self._expand(seeds)  # chunk_id → list[Path]

        # 3. Scoring
        scored_chunks = self._score_chunks(chunk_paths, seeds)
        result.num_candidates_before_cap = len(scored_chunks)

        # 4. Cap por seed (evita hubs dominarem)
        scored_chunks = self._apply_per_seed_cap(scored_chunks)

        # 5. Global top-K
        scored_chunks.sort(key=lambda c: -c.score)
        result.chunks = scored_chunks[: self.max_chunks]

        # 6. Extrair facts dos paths usados
        result.facts = self._extract_facts(seeds, chunk_paths, result.chunks)

        return result

    # ═══════════════════════════════════════════════════════════════
    # Seed detection (match lexical longest-first)
    # ═══════════════════════════════════════════════════════════════

    def _find_seeds(self, query: str) -> tuple[list[str], dict]:
        """Match lexical normalizado. Retorna (entity_keys, seed → span)."""
        normalized = self._normalize_text(query)

        matches = {}  # entity_key → (span_start, span_end, matched_name)
        occupied = []  # lista de (start, end) de matches já aceitos

        for name in self.store._sorted_names:
            # Procurar ocorrência de `name` em `normalized`
            # Usar word boundaries pra evitar substring cruzado (ex: "law" em "flaw")
            # mas permitir multi-word matches (ex: "equal protection")
            if len(name) < 3:
                continue
            pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
            for m in re.finditer(pattern, normalized):
                start, end = m.span()
                # Evitar sobreposição com match mais longo já aceito
                if any(not (end <= s or start >= e) for s, e in occupied):
                    continue
                # Aceitar match para TODAS as entidades com esse nome
                keys = self.store.name_to_keys.get(name, [])
                for key in keys:
                    if key not in matches:
                        matches[key] = (start, end, name)
                occupied.append((start, end))

        # Ordenar matches: priorizar os de nomes mais longos
        seeds = sorted(
            matches.keys(),
            key=lambda k: -len(matches[k][2]),
        )[: self.max_seeds]

        seed_spans = {k: matches[k][2] for k in seeds}
        return seeds, seed_spans

    @staticmethod
    def _normalize_text(text: str) -> str:
        text = text.lower().strip()
        # Remove pontuação que pode quebrar matches ("strict-scrutiny" → "strict scrutiny")
        text = re.sub(r"[-–—_]", " ", text)
        # Colapsa whitespace
        text = re.sub(r"\s+", " ", text)
        return text

    # ═══════════════════════════════════════════════════════════════
    # Graph expansion
    # ═══════════════════════════════════════════════════════════════

    def _expand(self, seeds: list[str]) -> dict:
        """
        Expande do conjunto de seeds. Retorna mapa:
          chunk_id → list[Path]
        onde Path = (seed_key, distance, relation_chain, via_entity)
        """
        chunk_paths: dict[str, list[dict]] = {}

        for seed in seeds:
            # distance=0: chunks que mencionam o próprio seed diretamente
            for cid in self.store.chunks_mentioning(seed):
                chunk_paths.setdefault(cid, []).append({
                    "seed": seed, "distance": 0,
                    "rel_chain": [], "via": seed,
                })

            # BFS até max_hops
            frontier = [(seed, 0)]  # (entity_key, hop_count)
            visited = {seed}

            while frontier:
                next_frontier = []
                for entity, hop in frontier:
                    if hop >= self.max_hops:
                        continue
                    neighbors = self.store.neighbors(entity)
                    for nb_key, rel, triple in neighbors:
                        if nb_key in visited:
                            continue
                        visited.add(nb_key)
                        new_hop = hop + 1
                        # Chunks que mencionam o vizinho
                        for cid in self.store.chunks_mentioning(nb_key):
                            chunk_paths.setdefault(cid, []).append({
                                "seed": seed, "distance": new_hop,
                                "rel_chain": [rel], "via": nb_key,
                            })
                        next_frontier.append((nb_key, new_hop))
                frontier = next_frontier

        return chunk_paths

    # ═══════════════════════════════════════════════════════════════
    # Scoring
    # ═══════════════════════════════════════════════════════════════

    def _score_chunks(
        self, chunk_paths: dict, seeds: list[str],
    ) -> list[RetrievedChunk]:
        results = []
        seeds_set = set(seeds)

        for cid, paths in chunk_paths.items():
            chunk_text = self.store.chunk_text(cid)
            if not chunk_text:
                continue

            # Path com melhor score
            best = 0.0
            best_path = None
            path_scores = []
            for p in paths:
                rel_w = max(
                    (RELATION_WEIGHTS.get(r, DEFAULT_RELATION_WEIGHT) for r in p["rel_chain"]),
                    default=1.0,  # distance=0: sem relação, peso máximo
                )
                dist_w = DISTANCE_WEIGHTS.get(p["distance"], 0.2)
                s = rel_w * dist_w
                path_scores.append(s)
                if s > best:
                    best = s
                    best_path = p

            # Co-occurrence bonus (seeds distintos mencionados no chunk)
            seeds_in_chunk = {p["seed"] for p in paths} & seeds_set
            n_seeds_matched = len(seeds_in_chunk)
            cooc = self.cooccurrence_bonus_weight * (
                n_seeds_matched / max(len(seeds), 1)
            )

            # Número de paths suporta (multiplica confiança)
            n_paths = len(paths)
            path_bonus = self.num_paths_weight * min(n_paths / 5, 1.0)

            # Frequência das entidades do chunk no dataset (entidade rara = sinal alto)
            chunk_entities = self.store.chunk_to_entities.get(cid, set())
            freq_bonus = self.entity_frequency_weight * min(
                len(chunk_entities) / 10, 1.0
            )

            score = min(1.0, best + cooc + path_bonus + freq_bonus)

            rc = RetrievedChunk(
                chunk_id=cid,
                text=chunk_text,
                doc_name=self.store.chunk_doc(cid),
                score=score,
                source="graph",
                seed_hits=sorted(seeds_in_chunk),
                path_distance=best_path["distance"] if best_path else -1,
            )
            results.append(rc)

        return results

    def _apply_per_seed_cap(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """
        Limita `max_chunks_per_seed` chunks por seed primária.
        Evita que um seed-hub (ex: "european court of justice" com 458 menções)
        inunde o resultado.
        """
        chunks.sort(key=lambda c: -c.score)
        seed_counts = {}
        kept = []
        for c in chunks:
            primary_seed = c.seed_hits[0] if c.seed_hits else "__none__"
            if seed_counts.get(primary_seed, 0) >= self.max_chunks_per_seed:
                continue
            seed_counts[primary_seed] = seed_counts.get(primary_seed, 0) + 1
            kept.append(c)
        return kept

    # ═══════════════════════════════════════════════════════════════
    # Fact extraction
    # ═══════════════════════════════════════════════════════════════

    def _extract_facts(
        self, seeds: list[str], chunk_paths: dict, retrieved: list[RetrievedChunk],
    ) -> list[GraphFact]:
        """
        Extrai facts únicos (triples) que conectam seeds aos chunks retornados.
        Foca nas relações de alto valor (pesos ≥ 0.7) para não poluir contexto.
        """
        kept_chunk_ids = {c.chunk_id for c in retrieved}
        seen = set()
        facts = []
        seeds_set = set(seeds)

        for seed in seeds:
            # 1-hop triples onde seed é subject ou object
            candidate_triples = (
                self.store.entity_outgoing.get(seed, [])
                + self.store.entity_incoming.get(seed, [])
            )
            for t in candidate_triples:
                rel = t["relation"]
                if RELATION_WEIGHTS.get(rel, DEFAULT_RELATION_WEIGHT) < 0.7:
                    continue
                # Só facts cujo chunk origem está no retrieved
                cid = t.get("source_chunk_id", "")
                if cid and cid not in kept_chunk_ids:
                    continue

                key = (
                    t["subject_type"], t["subject"],
                    rel,
                    t["object_type"], t["object"],
                )
                if key in seen:
                    continue
                seen.add(key)

                facts.append(GraphFact(
                    subject=t["subject"],
                    subject_type=t["subject_type"],
                    relation=rel,
                    object=t["object"],
                    object_type=t["object_type"],
                    chunk_id=cid,
                    evidence=t.get("evidence", "")[:120],
                ))

        # Ordenar facts: os envolvendo 2+ seeds primeiro (conecta conceitos)
        def fact_priority(f):
            s_key = self.store.entity_key(f.subject_type, f.subject)
            o_key = self.store.entity_key(f.object_type, f.object)
            both_seeds = int(s_key in seeds_set and o_key in seeds_set)
            rel_w = RELATION_WEIGHTS.get(f.relation, DEFAULT_RELATION_WEIGHT)
            return (-both_seeds, -rel_w)

        facts.sort(key=fact_priority)
        return facts[:20]  # Cap p/ não explodir contexto
