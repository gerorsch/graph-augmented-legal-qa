"""
GraphStore: knowledge graph em memória construído a partir de chunks.jsonl
e triples.jsonl.

Índices construídos:
  chunks              : chunk_id → {text, doc_name, metadata}
  triples             : lista completa de triples
  entity_to_chunks    : entity_key → set[chunk_id] (chunks que mencionam)
  chunk_to_entities   : chunk_id → set[entity_key] (entidades no chunk)
  entity_outgoing     : entity_key → list[triple] (triples onde é subject)
  entity_incoming     : entity_key → list[triple] (triples onde é object)
  name_to_keys        : nome normalizado → list[entity_key] (p/ seed detection)

`entity_key` = f"{entity_type}:{entity_name}" (ex: "Case:brown v. board").

Entidades ambíguas (stopwords jurídicas como "commission", "council" sozinhos)
são excluídas de `name_to_keys` — permanecem no grafo mas não aparecem como
seed via match lexical. Evita ruído na retrieval.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


# Entidades cujos nomes são palavras genéricas — não devem ser seeds lexicais
# (continuam no grafo pra expansão, mas não respondem a match de nome)
AMBIGUOUS_ENTITY_NAMES = {
    # Instituições EU sem defendant próprio (Case:commission etc.)
    "commission", "council", "parliament", "government", "state",
    "union", "member states", "central bank", "court",
    # Pronomes/artigos que viraram entidades por erro LLM
    "the", "a", "an", "it", "they", "them", "this", "that", "these", "those",
    "one", "some", "any", "such", "all", "each",
    # Conceitos muito vagos (single-word sem discriminação)
    "law", "case", "statute", "act", "provision", "rule", "right", "rights",
    "exception", "exceptions", "concept", "principle", "doctrine", "test",
    "standard", "element", "elements",
}


@dataclass
class RetrievedChunk:
    """Chunk retornado pelo GraphRetriever."""
    chunk_id: str
    text: str
    doc_name: str
    score: float
    source: str = "graph"
    # Explicação do score
    seed_hits: list = None          # [entity_key] — seeds que este chunk menciona
    path_distance: int = 0          # 0=seed chunk, 1=1-hop, 2=2-hop
    supporting_facts: list = None   # [str] facts textuais que conectam

    def __post_init__(self):
        if self.seed_hits is None:
            self.seed_hits = []
        if self.supporting_facts is None:
            self.supporting_facts = []


class GraphStore:
    """Knowledge graph em memória + índices auxiliares pra retrieval."""

    def __init__(
        self,
        chunks_file: Path,
        triples_file: Path,
        ambiguous_names: set = None,
    ):
        self.chunks_file = Path(chunks_file)
        self.triples_file = Path(triples_file)
        self.ambiguous_names = ambiguous_names or AMBIGUOUS_ENTITY_NAMES

        # Dados principais
        self.chunks: dict[str, dict] = {}
        self.triples: list[dict] = []

        # Índices
        self.entity_to_chunks: dict[str, set] = defaultdict(set)
        self.chunk_to_entities: dict[str, set] = defaultdict(set)
        self.entity_outgoing: dict[str, list] = defaultdict(list)
        self.entity_incoming: dict[str, list] = defaultdict(list)
        # name_to_keys: só entidades NÃO ambíguas podem ser seeds lexicais
        self.name_to_keys: dict[str, list[str]] = defaultdict(list)
        # Catálogo de nomes únicos ordenado por comprimento (pra longest-match)
        self._sorted_names: list[str] = []

        self._load()
        self._build_indexes()
        self._ambiguous_skipped = 0

    @staticmethod
    def entity_key(entity_type: str, entity_name: str) -> str:
        """Key canônica de uma entidade no grafo."""
        return f"{entity_type}:{entity_name}"

    @staticmethod
    def split_key(key: str) -> tuple:
        """Separa 'Type:name' → (type, name)."""
        typ, _, name = key.partition(":")
        return typ, name

    # ═══════════════════════════════════════════════════════════════
    # Loading
    # ═══════════════════════════════════════════════════════════════

    def _load(self):
        logger.info(f"Carregando chunks de {self.chunks_file}...")
        with open(self.chunks_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                c = json.loads(line)
                self.chunks[c["chunk_id"]] = c
        logger.info(f"  {len(self.chunks)} chunks")

        logger.info(f"Carregando triples de {self.triples_file}...")
        with open(self.triples_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.triples.append(json.loads(line))
        logger.info(f"  {len(self.triples)} triples")

    # ═══════════════════════════════════════════════════════════════
    # Index building
    # ═══════════════════════════════════════════════════════════════

    def _build_indexes(self):
        logger.info("Construindo índices...")
        skipped = 0
        unique_names: set[str] = set()

        for t in self.triples:
            s_key = self.entity_key(t["subject_type"], t["subject"])
            o_key = self.entity_key(t["object_type"], t["object"])
            chunk_id = t.get("source_chunk_id", "")

            # Adjacency
            self.entity_outgoing[s_key].append(t)
            self.entity_incoming[o_key].append(t)

            # Mentions (chunk → entity, e inverso)
            # Se DocChunk aparece como subject, o chunk_id está na subject
            # (determinístico CITES/REFERENCES_STATUTE). Caso contrário,
            # o chunk que originou é source_chunk_id.
            for role_key, role_type in ((s_key, t["subject_type"]), (o_key, t["object_type"])):
                if role_type == "DocChunk":
                    continue  # DocChunk aparece como key dele mesmo
                if chunk_id:
                    self.entity_to_chunks[role_key].add(chunk_id)
                    self.chunk_to_entities[chunk_id].add(role_key)

            # Seed catalog (exceto DocChunk e ambíguos)
            for key, typ, name in (
                (s_key, t["subject_type"], t["subject"]),
                (o_key, t["object_type"], t["object"]),
            ):
                if typ == "DocChunk":
                    continue
                name_clean = name.strip().lower()
                if len(name_clean) < 3 or name_clean in self.ambiguous_names:
                    skipped += 1
                    continue
                if key not in self.name_to_keys.get(name_clean, []):
                    self.name_to_keys[name_clean].append(key)
                unique_names.add(name_clean)

        # Ordenar nomes por comprimento decrescente — longest-match primeiro
        self._sorted_names = sorted(unique_names, key=lambda n: -len(n))
        self._ambiguous_skipped = skipped

        logger.info(f"  entity_to_chunks:   {len(self.entity_to_chunks)}")
        logger.info(f"  chunk_to_entities:  {len(self.chunk_to_entities)}")
        logger.info(f"  entity_outgoing:    {len(self.entity_outgoing)}")
        logger.info(f"  entity_incoming:    {len(self.entity_incoming)}")
        logger.info(
            f"  name_to_keys:       {len(self.name_to_keys)} nomes únicos "
            f"(ambíguos/curtos ignorados: {skipped} menções)"
        )

    # ═══════════════════════════════════════════════════════════════
    # Utilitários públicos
    # ═══════════════════════════════════════════════════════════════

    def chunks_mentioning(self, entity_key: str) -> set[str]:
        return self.entity_to_chunks.get(entity_key, set())

    def neighbors(self, entity_key: str) -> list[tuple[str, str, dict]]:
        """
        Retorna lista de (neighbor_key, relation, triple_dict).
        Inclui vizinhos outgoing e incoming (grafo não-direcionado para expansão).
        """
        neighbors = []
        for t in self.entity_outgoing.get(entity_key, []):
            other_key = self.entity_key(t["object_type"], t["object"])
            neighbors.append((other_key, t["relation"], t))
        for t in self.entity_incoming.get(entity_key, []):
            other_key = self.entity_key(t["subject_type"], t["subject"])
            neighbors.append((other_key, t["relation"], t))
        return neighbors

    def chunk_text(self, chunk_id: str) -> str:
        return self.chunks.get(chunk_id, {}).get("text", "")

    def chunk_doc(self, chunk_id: str) -> str:
        return self.chunks.get(chunk_id, {}).get("doc_name", "")

    def num_entities(self) -> int:
        seen = set(self.entity_outgoing.keys()) | set(self.entity_incoming.keys())
        return len(seen)
