"""
Extração de triples jurídicos via LLM.

Para cada chunk de texto dos livros jurídicos (mesmo chunking do LQ-RAG —
SentenceSplitter com chunk_size=512), extrai relações estruturadas
seguindo a ontologia legal definida abaixo.

Pipeline:
1. Ler PDFs e chunkar
2. Para cada chunk, LLM extrai triples (sujeito, relação, objeto)
3. Parsear resposta JSON e validar
4. Salvar triples + construir grafo (opcional)

Uso:
    python -m src.extraction.triple_extractor --limit 5 --llm-backend mock
    python -m src.extraction.triple_extractor --llm-backend openai --llm-model gpt-4o-mini
    python -m src.extraction.triple_extractor --build-graph
"""
import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Silenciar warnings cosméticos do pypdf (referências de objeto mal-apontadas
# em PDFs antigos; parsing continua normalmente)
logging.getLogger("pypdf").setLevel(logging.ERROR)


class _SuppressEyeciteOverlapWarning(logging.Filter):
    """Hide noisy eyecite overlap warnings while keeping other warnings visible."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not (
            record.name == "eyecite.helpers"
            and str(record.msg).startswith("Unknown overlap case.")
        )


logging.getLogger("eyecite.helpers").addFilter(_SuppressEyeciteOverlapWarning())


# ═══════════════════════════════════════════════════════════════════
# Ontologia
# ═══════════════════════════════════════════════════════════════════

VALID_NODE_TYPES = {
    "Case", "Statute", "Court",  # Court adicionado no pipeline híbrido
    "LegalPrinciple", "LegalTest",
    "LegalDoctrine", "LegalElement", "LegalException",
    "LegalRight", "LegalConcept",
    "StandardOfReview", "SuspectClassification",
    "RatioDecidendi",  # holding/ratio decidendi de um Case (vs obiter dicta)
    "DocChunk",  # DocChunk como source de CITES/REFERENCES_STATUTE determinísticos
}

VALID_RELATION_TYPES = {
    # Normativas
    "CITES", "REFERENCES_STATUTE",
    "DECIDED_BY",  # Case → Court (adicionado)
    "HAS_RATIO",  # Case → RatioDecidendi (holding estruturado)
    # Doutrinárias
    "DEFINES", "HAS_ELEMENT", "HAS_EXCEPTION",
    "IS_TYPE_OF", "APPLIES_WHEN", "CONTRASTS_WITH",
    "INTERPRETS", "TRIGGERS_STANDARD",
    # Argumentativas
    "ESTABLISHED_BY", "ESTABLISHES_STANDARD",
    "APPLIED_IN", "SURVIVES_STANDARD", "FAILS_STANDARD", "RELYING_ON",
    "OVERRULED_BY", "DISTINGUISHED_FROM",
    "CONFLICTS_WITH", "MODIFIED_BY", "ABROGATED_BY",
}


EXTRACTION_PROMPT_HYBRID = """You are a legal knowledge extraction system. Your task is to extract RELATIONSHIPS between legal entities in a text passage.

## PRE-IDENTIFIED ENTITIES

The following entities have been automatically identified in the text with high confidence. Use these EXACT names when building triples — DO NOT create alternate spellings or add citation details.

{pre_extracted_entities}

## YOUR TASK

1. Identify RELATIONSHIPS between the pre-identified entities above.
2. Identify DOCTRINAL ENTITIES not captured above: LegalPrinciple, LegalTest, LegalDoctrine, StandardOfReview, SuspectClassification, LegalElement, LegalException, LegalRight, LegalConcept, RatioDecidendi.
3. For each relationship, create a triple (subject, relation, object).

## CRITICAL RULES

- For Case, Statute, Court: use the EXACT name from the pre-identified list above.
- DO NOT create new entities of type Case, Statute, or Court.
- Objects must be NAMED ENTITIES, not descriptive phrases. BAD: "do not carry with them a duty to implement". GOOD: "non-binding effect". EXCEPTION: a RatioDecidendi object IS a short holding sentence (that is its whole point) — write it as a concise statement of the rule (<=15 words).
- CITES: source is the CITING case (later), target is the CITED case (earlier precedent).
- DECIDED_BY: source is the Case, target is the Court that decided it.
- HOLDINGS → HAS_RATIO: when the text states what a court HELD (the rule it decided), emit a RatioDecidendi entity and connect it as `Case -[HAS_RATIO]-> RatioDecidendi`. NEVER attach a holding via ESTABLISHED_BY or DEFINES, and the subject of HAS_RATIO MUST be the Case (not a Court). ESTABLISHED_BY is only for named principles/doctrines/tests, NOT for holding sentences.
- SCRUTINY OUTCOME → SURVIVES_/FAILS_STANDARD: when a court applies a standard of review and UPHOLDS the law, emit `Case -[SURVIVES_STANDARD]-> StandardOfReview`; when it STRIKES DOWN the law, emit `Case -[FAILS_STANDARD]-> StandardOfReview`. Do not use a single ambiguous "satisfies" relation.
- If no relationships found, return [].

## WORKED EXAMPLE
Text: "In Brown v. Board, the Supreme Court held that separate educational facilities are inherently unequal, applying strict scrutiny to strike down the segregation statute. The Court relied on Sweatt v. Painter."
Triples:
[{{"subject":"Brown v. Board","subject_type":"Case","relation":"HAS_RATIO","object":"separate educational facilities are inherently unequal","object_type":"RatioDecidendi","evidence":"held that separate educational facilities are inherently unequal"}},
{{"subject":"Brown v. Board","subject_type":"Case","relation":"FAILS_STANDARD","object":"strict scrutiny","object_type":"StandardOfReview","evidence":"applying strict scrutiny to strike down the segregation statute"}},
{{"subject":"Brown v. Board","subject_type":"Case","relation":"RELYING_ON","object":"Sweatt v. Painter","object_type":"Case","evidence":"The Court relied on Sweatt v. Painter","citation_type":"holding"}}]

## ENTITY TYPES (new doctrinal entities ONLY)
- StandardOfReview: level of judicial scrutiny (e.g., "strict scrutiny"). Different from LegalTest.
- SuspectClassification: classification triggering scrutiny (e.g., "race")
- LegalPrinciple: abstract principle (e.g., "due process")
- LegalTest: analytical framework (e.g., "Lemon test")
- LegalDoctrine: composite doctrine (e.g., "exclusionary rule")
- LegalElement: prong of a test (e.g., "compelling interest")
- LegalException: exception to a rule (e.g., "good faith exception")
- LegalRight: fundamental right (e.g., "right to counsel")
- LegalConcept: any other legal concept
- RatioDecidendi: the holding / ratio decidendi — the rule of law the court ACTUALLY decided (signaled by "held that", "we hold", "the holding is"). NOT obiter dicta, background, or hypotheticals. Write a concise statement of the rule (<=15 words).

## RELATION TYPES
Normative:
- CITES: citing case → cited case. Optionally tag with citation_type = holding | dicta | persuasive when the text makes the citation's role explicit.
- REFERENCES_STATUTE: text → statute
- DECIDED_BY: case → court
- HAS_RATIO: case → its RatioDecidendi (the holding rule the case actually decided)
Doctrinal:
- DEFINES: text defines a concept
- HAS_ELEMENT: test/doctrine has an element
- HAS_EXCEPTION: rule has an exception
- IS_TYPE_OF: concept is subcategory of another
- APPLIES_WHEN: a LegalTest applies under a non-classification condition expressed as a LegalPrinciple/LegalConcept (for a SuspectClassification trigger use TRIGGERS_STANDARD instead)
- CONTRASTS_WITH: concepts contrasted
- INTERPRETS: case interprets a statute
- TRIGGERS_STANDARD: classification triggers a standard
Argumentative:
- ESTABLISHED_BY: principle established by a case
- ESTABLISHES_STANDARD: case creates a test/standard
- APPLIED_IN: principle applied in a case
- SURVIVES_STANDARD: case (subject) UPHOLDS the challenged law/action under a standard of review (object) — it passes scrutiny
- FAILS_STANDARD: case (subject) STRIKES DOWN the challenged law/action under a standard of review (object) — it fails scrutiny
- RELYING_ON: use ONLY when the citing case explicitly APPLIES THE HOLDING of the cited case to its own facts to reach its result. For any other reference (mention, list, background), use CITES instead.
- OVERRULED_BY: case overruled by another
- DISTINGUISHED_FROM: case distinguished from another
- CONFLICTS_WITH: cases have incompatible holdings
- MODIFIED_BY: doctrine expanded/narrowed by a case
- ABROGATED_BY: doctrine/right nullified by legislation

## OUTPUT FORMAT
Return ONLY a JSON array. No other text. Each object has:
{{"subject": "name", "subject_type": "Type", "relation": "RELATION", "object": "name", "object_type": "Type", "evidence": "max 15 words from text"}}
For CITES you MAY add an optional "citation_type" key ("holding" | "dicta" | "persuasive").

## TEXT

{text}

## TRIPLES (JSON)
"""


# Prompt legado (LLM-only) — mantido como fallback se preextractor falhar
EXTRACTION_PROMPT = """You are a legal knowledge extraction system. Your task is to read a passage from a legal textbook and extract structured relationships (triples) from it.

## INSTRUCTIONS

1. Read the text carefully.
2. Identify legal entities: cases, statutes, legal principles, tests, doctrines, rights, exceptions, and elements.
3. For each relationship you find, create a triple: (subject, relation, object).
4. Use ONLY the entity types and relation types listed below.
5. Normalize entity names: use the standard legal name (e.g., "strict scrutiny" not "the strict scrutiny standard").
6. If a chunk defines or explains a concept, that is a DEFINES relation.
7. If a test has numbered elements/prongs, each is a HAS_ELEMENT relation.
8. Cases should include the citation if present (e.g., "Miranda v. Arizona, 384 U.S. 436 (1966)").

## ENTITY TYPES
- Case: A judicial decision (e.g., "Brown v. Board of Education, 347 U.S. 483 (1954)")
- Statute: A law, amendment, code section, or regulation (e.g., "Fourteenth Amendment", "42 U.S.C. § 1983", "26 C.F.R. § 1.61-1")
- StandardOfReview: A level of judicial scrutiny (e.g., "strict scrutiny", "intermediate scrutiny", "rational basis review"). NOT the same as LegalTest — StandardOfReview carries burden-of-proof allocation and presumption of constitutionality.
- SuspectClassification: A classification that triggers a specific level of judicial scrutiny (e.g., "race", "gender", "national origin")
- LegalPrinciple: An abstract legal principle (e.g., "due process", "equal protection")
- LegalTest: A specific analytical framework or test (e.g., "Lemon test", "Central Hudson test", "Chevron deference"). Different from StandardOfReview.
- LegalDoctrine: A composite legal doctrine (e.g., "exclusionary rule", "fruit of the poisonous tree")
- LegalElement: An element or prong of a test (e.g., "compelling government interest")
- LegalException: An exception to a rule (e.g., "good faith exception", "exigent circumstances")
- LegalRight: A fundamental right (e.g., "right to counsel", "right to privacy")
- LegalConcept: Any other legal concept not fitting above categories
- RatioDecidendi: The holding / ratio decidendi — the rule of law the court ACTUALLY decided (signaled by "held that", "we hold", "the holding is"). NOT obiter dicta. Write a concise statement of the rule.

## RELATION TYPES
Normative:
- CITES: The text cites or mentions a case. Optionally tag citation_type = holding | dicta | persuasive when explicit.
- REFERENCES_STATUTE: The text references a law, amendment, or regulation
- HAS_RATIO: A case → its RatioDecidendi (the holding rule the case actually decided)
Doctrinal:
- DEFINES: The text defines or explains a concept
- HAS_ELEMENT: A test, doctrine, or standard has a constitutive element/prong
- HAS_EXCEPTION: A rule or principle has a recognized exception
- IS_TYPE_OF: A concept is a subcategory of another
- APPLIES_WHEN: A LegalTest applies under a non-classification condition (a LegalPrinciple/LegalConcept). For a SuspectClassification trigger use TRIGGERS_STANDARD instead.
- CONTRASTS_WITH: Two concepts are contrasted or distinguished
- INTERPRETS: A case defines the meaning of an ambiguous statutory provision
- TRIGGERS_STANDARD: A classification or right triggers a specific standard of review
Argumentative:
- ESTABLISHED_BY: A principle/doctrine was established by a case
- ESTABLISHES_STANDARD: A case creates or formulates a specific test or standard
- APPLIED_IN: A principle/test/standard was applied in a case
- SURVIVES_STANDARD: A case upholds the challenged law/action under a standard of review (passes scrutiny)
- FAILS_STANDARD: A case strikes down the challenged law/action under a standard of review (fails scrutiny)
- RELYING_ON: Use ONLY when the citing case explicitly applies the HOLDING of the cited case to its own facts. Otherwise use CITES.
- OVERRULED_BY: A case was expressly overruled by another
- DISTINGUISHED_FROM: A case is factually distinguished from another
- CONFLICTS_WITH: Two cases have incompatible holdings (circuit split)
- MODIFIED_BY: A doctrine was refined/expanded/narrowed by a case (judicial modification)
- ABROGATED_BY: A doctrine, right, or case was nullified by subsequent legislation

## OUTPUT FORMAT
Return a JSON array of objects. Each object has:
- "subject": the name of the source entity
- "subject_type": one of the entity types above
- "relation": one of the relation types above
- "object": the name of the target entity
- "object_type": one of the entity types above
- "evidence": a short quote (max 20 words) from the text supporting this triple
- "citation_type" (CITES only, optional): one of "holding" | "dicta" | "persuasive"

If no relationships are found, return an empty array: []

Return ONLY the JSON array, no other text.

## TEXT TO ANALYZE

{text}

## EXTRACTED TRIPLES (JSON)
"""


# ═══════════════════════════════════════════════════════════════════
# Dataclasses
# ═══════════════════════════════════════════════════════════════════

@dataclass
class Triple:
    subject: str
    subject_type: str
    relation: str
    object: str
    object_type: str
    evidence: str = ""
    source_chunk_id: str = ""
    source_doc: str = ""
    confidence: float = 1.0
    source_family: str = ""
    source_corpus_role: str = ""
    source_jurisdiction: str = ""
    source_historical: bool = False
    triple_era: str = "unspecified"
    citation_type: str = ""       # holding | dicta | persuasive (CITES only)
    standard_outcome: str = ""    # survives | fails (SURVIVES_/FAILS_STANDARD only)


@dataclass
class ChunkTriples:
    chunk_id: str
    chunk_text: str
    source_doc: str
    triples: list = field(default_factory=list)
    extraction_time: float = 0.0
    error: str = ""


def _chunk_source_context(chunk: dict) -> dict:
    """Extract Corpus v2 source metadata for propagation into triples."""
    metadata = chunk.get("metadata") or {}
    source_historical = bool(
        metadata.get("corpus_v2_historical", metadata.get("corpus_v2_1_historical", False))
    )
    corpus_role = (
        metadata.get("corpus_v2_corpus_role")
        or metadata.get("corpus_v2_1_corpus_role")
        or ""
    )
    if source_historical:
        triple_era = "historical"
    elif corpus_role == "primary_law":
        triple_era = "primary_law"
    elif corpus_role:
        triple_era = "modern"
    else:
        triple_era = "unspecified"

    return {
        "source_family": (
            metadata.get("corpus_v2_source_family")
            or metadata.get("corpus_v2_1_source_family")
            or ""
        ),
        "source_corpus_role": corpus_role,
        "source_jurisdiction": (
            metadata.get("corpus_v2_jurisdiction")
            or metadata.get("corpus_v2_1_jurisdiction")
            or ""
        ),
        "source_historical": source_historical,
        "triple_era": triple_era,
    }


def _attach_source_context(triples: list, source_context: dict) -> list:
    """Mutate triples in-place with source metadata and return them."""
    for triple in triples:
        for key, value in source_context.items():
            setattr(triple, key, value)
    return triples


class QuotaExceededError(Exception):
    """Erro específico quando o provider reporta cota/créditos esgotados."""


class APIUnavailableError(Exception):
    """API indisponível por falha transitória (conexão, timeout, 5xx, rate limit)
    que persistiu após todos os retries. Tratada como parada RETOMÁVEL: o chunk
    NÃO é marcado como processado, então a re-execução o reprocessa."""


_QUOTA_MARKERS = (
    "insufficient_quota",
    "exceeded your current quota",
    "quota exceeded",
    "billing",
    "insufficient funds",
    "credit balance is too low",
)

# Erros transitórios: vale a pena re-tentar e, se persistirem, PARAR de forma
# retomável (em vez de marcar o chunk como erro permanente e pulá-lo para sempre).
_TRANSIENT_MARKERS = (
    "connection",
    "timeout",
    "timed out",
    "rate limit",
    "rate_limit",
    "too many requests",
    "429",
    "500",
    "502",
    "503",
    "504",
    "overloaded",
    "service unavailable",
    "temporarily unavailable",
    "internal server error",
    "bad gateway",
    "apiconnectionerror",
    "apitimeouterror",
    "remote end closed",
    "connection reset",
    "connection aborted",
    "econnreset",
)


def _is_quota_error(err: Exception) -> bool:
    """Detecta erros de cota/créditos (OpenAI, Anthropic, etc)."""
    msg = str(err).lower()
    return any(marker in msg for marker in _QUOTA_MARKERS)


def _is_transient_error(err: Exception) -> bool:
    """Detecta falhas transitórias da API (rede caiu, timeout, 5xx, rate limit)."""
    msg = str(err).lower()
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


# ═══════════════════════════════════════════════════════════════════
# Chunking e extração
# ═══════════════════════════════════════════════════════════════════

def generate_chunk_id(text: str, doc_name: str) -> str:
    content = f"{doc_name}:{text[:200]}"
    return hashlib.md5(content.encode()).hexdigest()[:12]


def chunk_documents(
    data_dir: Path,
    chunk_size: int = 512,
    min_chunk_chars: int = 200,
) -> list:
    """Chunka os PDFs com SentenceSplitter (mesmo do LQ-RAG original).

    Args:
        min_chunk_chars: Pula chunks com menos de N caracteres (capa,
            ficha catalográfica, TOC, ISBN, páginas em branco).
    """
    logger.info(f"Carregando PDFs de {data_dir}...")
    reader = SimpleDirectoryReader(str(data_dir))
    documents = reader.load_data(num_workers=4)
    logger.info(f"Documentos carregados: {len(documents)}")

    splitter = SentenceSplitter(chunk_size=chunk_size)
    nodes = splitter.get_nodes_from_documents(documents)
    logger.info(f"Chunks brutos: {len(nodes)}")

    chunks = []
    filtered_short = 0
    for node in nodes:
        doc_name = node.metadata.get("file_name", "unknown")
        text = node.get_content().strip()
        if len(text) < min_chunk_chars:
            filtered_short += 1
            continue
        chunk_id = generate_chunk_id(text, doc_name)
        chunks.append({
            "chunk_id": chunk_id,
            "text": text,
            "doc_name": doc_name,
            "metadata": node.metadata,
        })
    if filtered_short:
        logger.info(f"Chunks filtrados (< {min_chunk_chars} chars): {filtered_short}")
    logger.info(f"Chunks úteis: {len(chunks)}")
    return chunks


def load_chunks_jsonl(path: Path) -> list:
    """Carrega chunks previamente materializados/amostrados em JSONL."""
    chunks = []
    required = {"chunk_id", "text", "doc_name"}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            missing = required - set(record)
            if missing:
                raise ValueError(
                    f"{path}:{line_no} sem campos obrigatórios: {sorted(missing)}"
                )
            record.setdefault("metadata", {})
            chunks.append(record)
    logger.info(f"Chunks carregados de {path}: {len(chunks)}")
    return chunks


def resolve_cli_path(value: str | None, default: Path | None) -> Path | None:
    """Resolve CLI paths from cwd, falling back to the project root."""
    if value is None:
        return default
    path = Path(value).expanduser()
    if path.is_absolute() or path.exists():
        return path
    return PROJECT_ROOT / path


def extract_triples_from_chunk(chunk: dict, llm_client, max_retries: int = 4) -> ChunkTriples:
    """
    Pipeline híbrido:
    - Fase 1: pré-extração determinística (eyecite + regex + courts)
    - Fase 2: LLM extrai apenas relações + entidades doutrinárias
    - Fase 3: merge + dedup
    """
    from src.extraction.entity_preextractor import (
        format_entities_for_prompt,
        preextract_entities,
    )

    result = ChunkTriples(
        chunk_id=chunk["chunk_id"],
        chunk_text=chunk["text"][:500],
        source_doc=chunk["doc_name"],
    )
    text = chunk["text"]
    source_context = _chunk_source_context(chunk)

    # Fase 1: determinístico
    pre_entities = preextract_entities(text)
    entities_prompt = format_entities_for_prompt(pre_entities)

    # Fase 2: LLM pra relações
    prompt = EXTRACTION_PROMPT_HYBRID.format(
        pre_extracted_entities=entities_prompt,
        text=text,
    )

    response = None
    last_exc = None
    for attempt in range(max_retries):
        try:
            t_start = time.time()
            response = llm_client.generate(prompt, max_tokens=2000)
            result.extraction_time = time.time() - t_start
            result.error = ""
            break
        except Exception as e:  # noqa: BLE001
            if _is_quota_error(e):
                # Propaga pra parar o pipeline — não retry, não consumir créditos
                raise QuotaExceededError(str(e)) from e
            last_exc = e
            result.error = str(e)
            if attempt < max_retries - 1:
                # Backoff exponencial (1, 2, 4, 8s) — dá tempo de a rede/serviço voltar
                time.sleep(2 ** attempt)

    if response is None:
        # Esgotou os retries. Se a causa é transitória (rede caiu, 5xx, rate limit),
        # PARAR de forma retomável em vez de marcar o chunk como erro e pulá-lo para
        # sempre — assim a re-execução reprocessa este chunk.
        if last_exc is not None and _is_transient_error(last_exc):
            raise APIUnavailableError(str(last_exc)) from last_exc
        return result  # Erro não-transitório e específico do chunk → marca e segue

    # Parse + merge (sem chamada LLM; erros aqui são locais)
    assemble_chunk_triples(result, response, chunk, pre_entities, source_context)
    return result


def build_chunk_prompt(chunk: dict):
    """Fase 1 (determinística) + montagem do prompt híbrido para um chunk.

    Retorna (prompt, pre_entities, source_context). Compartilhado entre o caminho
    síncrono e o caminho via Batch API, garantindo prompts idênticos."""
    from src.extraction.entity_preextractor import (
        format_entities_for_prompt,
        preextract_entities,
    )

    text = chunk["text"]
    source_context = _chunk_source_context(chunk)
    pre_entities = preextract_entities(text)
    entities_prompt = format_entities_for_prompt(pre_entities)
    prompt = EXTRACTION_PROMPT_HYBRID.format(
        pre_extracted_entities=entities_prompt,
        text=text,
    )
    return prompt, pre_entities, source_context


def assemble_chunk_triples(result, response, chunk, pre_entities, source_context):
    """Parse da resposta do LLM + merge com triples determinísticos + dedup +
    filtro de alucinação. Preenche result.triples (e result.error em falha).

    Compartilhado entre o caminho síncrono (extract_triples_from_chunk) e o
    caminho via Batch API (batch_extractor.ingest), evitando divergência."""
    try:
        llm_triples = parse_llm_response(
            response, chunk["chunk_id"], chunk["doc_name"],
        )
        det_triples = _build_deterministic_triples(
            pre_entities, chunk["chunk_id"], chunk["doc_name"],
        )
        _attach_source_context(llm_triples, source_context)
        _attach_source_context(det_triples, source_context)

        # Correção B: rejeita triples que "inventam" Case/Court/Statute fora da lista pré-extraída
        structural_types = {"Case", "Court", "Statute"}
        preextracted_names = {e.name.lower().strip() for e in pre_entities}

        def _is_hallucinated(name: str, ntype: str) -> bool:
            if ntype not in structural_types:
                return False
            return name.lower().strip() not in preextracted_names

        llm_validated = []
        for t in llm_triples:
            if (_is_hallucinated(t.subject, t.subject_type)
                    or _is_hallucinated(t.object, t.object_type)):
                continue
            if t.relation in ("CITES", "REFERENCES_STATUTE") \
                    and _has_matching_deterministic(t, det_triples):
                continue
            llm_validated.append(t)

        result.triples = _deduplicate_triples(det_triples + llm_validated)
    except Exception as e:  # noqa: BLE001
        result.error = str(e)

    return result


def _deduplicate_triples(triples: list) -> list:
    """Remove repeated edges produced by repeated mentions inside one chunk."""
    deduped = []
    seen = set()
    for triple in triples:
        key = (
            triple.source_chunk_id,
            triple.subject_type,
            triple.subject,
            triple.relation,
            triple.object_type,
            triple.object,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(triple)
    return deduped


def _build_deterministic_triples(
    entities: list, chunk_id: str, doc_name: str,
) -> list:
    """
    CITES (chunk→Case) e REFERENCES_STATUTE (chunk→Statute) vindos direto
    do preextractor — alta confiança, sem passar pelo LLM.
    Courts não geram triples aqui; DECIDED_BY (case→court) vem do LLM
    que conhece qual caso foi decidido por qual corte no texto.
    """
    triples = []
    for e in entities:
        if e.entity_type == "Case":
            triples.append(Triple(
                subject=f"chunk:{chunk_id}",
                subject_type="DocChunk",
                relation="CITES",
                object=e.name,
                object_type="Case",
                evidence=e.raw_text[:80],
                source_chunk_id=chunk_id,
                source_doc=doc_name,
                confidence=0.95,
            ))
        elif e.entity_type == "Statute":
            triples.append(Triple(
                subject=f"chunk:{chunk_id}",
                subject_type="DocChunk",
                relation="REFERENCES_STATUTE",
                object=e.name,
                object_type="Statute",
                evidence=e.raw_text[:80],
                source_chunk_id=chunk_id,
                source_doc=doc_name,
                confidence=0.95,
            ))
    return triples


def _has_matching_deterministic(llm_triple, det_triples) -> bool:
    """Detecta se LLM já re-extraiu algo que o determinístico pegou."""
    for dt in det_triples:
        if dt.relation == llm_triple.relation and _fuzzy_match(dt.object, llm_triple.object):
            return True
    return False


def _fuzzy_match(a: str, b: str) -> bool:
    a = a.lower().strip()
    b = b.lower().strip()
    return a == b or (len(a) > 4 and a in b) or (len(b) > 4 and b in a)


# Vocabulário (aberto) de standards of review GENUÍNOS — inclui scrutiny tiers
# (constitucional) e standards administrativos/apelatórios. Usado para rejeitar
# objetos procedurais ("summary judgment", "motion to dismiss") que o LLM rotula
# erroneamente como StandardOfReview em SURVIVES_/FAILS_/TRIGGERS_STANDARD.
STANDARD_OF_REVIEW_RX = re.compile(
    r"scrutiny|rational[- ]basis|strict review|heightened|intermediate|exacting|"
    r"narrowly tailored|compelling .{0,15}interest|undue burden|chevron|deference|"
    r"tiers? of review|de novo|clear error|arbitrary and capricious|"
    r"reasonableness|proportionalit|margin of appreciation|substantial evidence",
    re.IGNORECASE,
)


def _looks_like_standard_of_review(name: str) -> bool:
    return bool(STANDARD_OF_REVIEW_RX.search(name or ""))


def _valid_relation_signature(
    relation: str,
    subject_type: str,
    object_type: str,
    object_name: str = "",
) -> bool:
    """Valida assinaturas mínimas para evitar triples ontologicamente tortos.

    object_name (opcional): quando fornecido, aplica checagem de CONTEÚDO do objeto
    para SURVIVES_/FAILS_/TRIGGERS_STANDARD — o objeto precisa parecer um standard of
    review de verdade, não uma postura processual mal-tipada como StandardOfReview."""
    # RatioDecidendi (holding) só pode aparecer como objeto de HAS_RATIO (Case → holding).
    # Bloqueia o erro observado no smoke: Court -[ESTABLISHED_BY]-> RatioDecidendi, etc.
    if "RatioDecidendi" in {subject_type, object_type} and relation != "HAS_RATIO":
        return False
    # Checagem de conteúdo: o objeto-standard precisa ser um standard of review real.
    if (relation in {"SURVIVES_STANDARD", "FAILS_STANDARD", "TRIGGERS_STANDARD"}
            and object_type == "StandardOfReview" and object_name
            and not _looks_like_standard_of_review(object_name)):
        return False
    if relation == "REFERENCES_STATUTE":
        return subject_type in {"DocChunk", "Case"} and object_type == "Statute"
    if relation == "CITES":
        return subject_type in {"DocChunk", "Case"} and object_type == "Case"
    if relation == "DECIDED_BY":
        return subject_type == "Case" and object_type == "Court"
    if relation == "INTERPRETS":
        return subject_type == "Case" and object_type == "Statute"
    if relation in {"OVERRULED_BY", "DISTINGUISHED_FROM", "CONFLICTS_WITH"}:
        return subject_type == "Case" and object_type == "Case"
    if relation == "TRIGGERS_STANDARD":
        return subject_type in {"SuspectClassification", "LegalRight"} and (
            object_type in {"StandardOfReview", "LegalTest"}
        )
    if relation == "ESTABLISHES_STANDARD":
        return subject_type == "Case" and object_type in {"StandardOfReview", "LegalTest"}
    if relation in {"SURVIVES_STANDARD", "FAILS_STANDARD"}:
        return subject_type == "Case" and object_type == "StandardOfReview"
    if relation == "HAS_RATIO":
        return subject_type == "Case" and object_type == "RatioDecidendi"
    if relation == "RELYING_ON":
        return subject_type == "Case" and object_type == "Case"
    return True


def parse_llm_response(response: str, chunk_id: str, doc_name: str) -> list:
    """Parseia JSON do LLM, valida contra ontologia."""
    text = response.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    text = text.strip()

    start = text.find("[")
    end = text.rfind("]") + 1
    if start == -1 or end == 0:
        return []

    json_str = text[start:end]
    try:
        raw_triples = json.loads(json_str)
    except json.JSONDecodeError:
        return []

    if not isinstance(raw_triples, list):
        return []

    valid = []
    for raw in raw_triples:
        if not isinstance(raw, dict):
            continue

        subject = str(raw.get("subject", "")).strip()
        subject_type = str(raw.get("subject_type", "")).strip()
        relation = str(raw.get("relation", "")).strip()
        obj = str(raw.get("object", "")).strip()
        object_type = str(raw.get("object_type", "")).strip()
        evidence = str(raw.get("evidence", "")).strip()
        citation_type = str(raw.get("citation_type", "")).strip().lower()

        if subject_type not in VALID_NODE_TYPES:
            subject_type = "LegalConcept"
        if object_type not in VALID_NODE_TYPES:
            object_type = "LegalConcept"
        if relation not in VALID_RELATION_TYPES:
            continue
        if not subject or not obj:
            continue
        if not _valid_relation_signature(relation, subject_type, object_type, obj):
            continue

        # citation_type só faz sentido em CITES, com valores controlados
        if relation != "CITES" or citation_type not in {"holding", "dicta", "persuasive"}:
            citation_type = ""

        # standard_outcome derivado da relação (SURVIVES/FAILS carregam o desfecho)
        standard_outcome = ""
        if relation == "SURVIVES_STANDARD":
            standard_outcome = "survives"
        elif relation == "FAILS_STANDARD":
            standard_outcome = "fails"

        # RatioDecidendi é uma sentença (holding) — não normalizar como entidade curta
        norm_object = obj if object_type == "RatioDecidendi" else normalize_entity(obj)

        valid.append(Triple(
            subject=normalize_entity(subject),
            subject_type=subject_type,
            relation=relation,
            object=norm_object,
            object_type=object_type,
            evidence=evidence[:100],
            source_chunk_id=chunk_id,
            source_doc=doc_name,
            citation_type=citation_type,
            standard_outcome=standard_outcome,
        ))

    return valid


def normalize_entity(name: str) -> str:
    """Normaliza nomes: lowercase, remove artigos, normaliza ordinais."""
    name = " ".join(name.strip().lower().split())

    # Remover artigos iniciais
    for prefix in ("the ", "a ", "an "):
        if name.startswith(prefix):
            name = name[len(prefix):]

    # Remover sufixos descritivos (com cuidado pra não destruir "exclusionary rule")
    for suffix in (" standard", " test", " rule", " principle",
                   " doctrine", " clause", " right"):
        if name.endswith(suffix) and len(name) > len(suffix) + 3:
            base = name[:-len(suffix)].strip()
            # Se base é muito curta, manter ex: "exclusionary rule"
            if suffix in (" rule", " doctrine") and len(base.split()) <= 1:
                pass
            elif len(base.split()) >= 2:
                name = base

    # Ordinais → palavras
    ordinals = {
        "1st": "first", "2nd": "second", "3rd": "third", "4th": "fourth",
        "5th": "fifth", "6th": "sixth", "7th": "seventh", "8th": "eighth",
        "9th": "ninth", "10th": "tenth", "11th": "eleventh", "12th": "twelfth",
        "13th": "thirteenth", "14th": "fourteenth", "15th": "fifteenth",
    }
    for num, word in ordinals.items():
        if name.startswith(num + " "):
            name = word + " " + name[len(num) + 1:]

    return " ".join(name.strip().split())


# ═══════════════════════════════════════════════════════════════════
# Pipeline principal
# ═══════════════════════════════════════════════════════════════════

def _save_all_chunks(chunks: list, output_dir: Path):
    """
    Salva TODOS os chunks (mesmo os sem triples) em chunks.jsonl.

    Essencial para:
    - Preservar o dataset como benchmark (texto completo reproduzível)
    - Incluir como nós DocChunk no grafo mesmo sem triples (FAISS retrieval ainda funciona)
    - Permitir análise retrospectiva de chunks rejeitados

    Idempotente: não sobrescreve se já existe com o mesmo número de chunks.
    """
    chunks_file = output_dir / "chunks.jsonl"
    if chunks_file.exists():
        existing = sum(1 for _ in chunks_file.open())
        if existing == len(chunks):
            logger.info(f"chunks.jsonl já existe com {existing} chunks — mantendo")
            return
        logger.info(f"chunks.jsonl existente ({existing}) difere do atual ({len(chunks)}) — regravando")

    with open(chunks_file, "w") as f:
        for c in chunks:
            record = {
                "chunk_id": c["chunk_id"],
                "text": c["text"],
                "doc_name": c["doc_name"],
                "metadata": c.get("metadata", {}),
            }
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    logger.info(f"Chunks preservados: {chunks_file} ({len(chunks)} chunks, texto completo)")


def _load_previous_progress(triples_file: Path, results_file: Path):
    """
    Carrega progresso anterior pra retomar sem reprocessar chunks.

    Retorna (all_triples, all_results, processed_chunk_ids).
    """
    all_triples = []
    all_results = []
    processed = set()

    if triples_file.exists():
        for line in triples_file.read_text().strip().split("\n"):
            if line:
                all_triples.append(Triple(**json.loads(line)))

    if results_file.exists():
        for line in results_file.read_text().strip().split("\n"):
            if line:
                r = json.loads(line)
                processed.add(r["chunk_id"])
                # Reconstrói o ChunkTriples mínimo só pra stats
                all_results.append(ChunkTriples(
                    chunk_id=r["chunk_id"],
                    chunk_text="",
                    source_doc=r.get("source_doc", ""),
                    extraction_time=r.get("extraction_time", 0.0),
                    error=r.get("error", ""),
                    triples=[],  # triples já estão em all_triples
                ))

    return all_triples, all_results, processed


def extract_all_triples(
    data_dir: Path,
    output_dir: Path,
    llm_backend: str = "openai",
    llm_model: str = None,
    chunk_size: int = 512,
    limit: int = None,
    skip: int = 0,
    batch_save_interval: int = 20,
    min_chunk_chars: int = 200,
    chunks_file: Path = None,
) -> dict:
    from src.rag.llm_client import get_llm

    output_dir.mkdir(parents=True, exist_ok=True)

    if chunks_file:
        chunks = load_chunks_jsonl(chunks_file)
    else:
        chunks = chunk_documents(data_dir, chunk_size, min_chunk_chars=min_chunk_chars)
    if skip:
        chunks = chunks[skip:]
    if limit:
        chunks = chunks[:limit]

    triples_file = output_dir / "triples.jsonl"
    results_file = output_dir / "extraction_results.jsonl"

    # Preservar TODOS os chunks (benchmark + retrieval fallback p/ sem-triples)
    _save_all_chunks(chunks, output_dir)

    # Retoma progresso anterior se existir
    all_triples, all_results, processed = _load_previous_progress(triples_file, results_file)
    if processed:
        logger.info(
            f"[RESUME] {len(processed)} chunks já processados. "
            f"Pulando os que já estão no arquivo."
        )

    to_process = [c for c in chunks if c["chunk_id"] not in processed]
    logger.info(f"Total alvo: {len(chunks)}  |  Ainda pendentes: {len(to_process)}")

    llm_kwargs = {"model": llm_model} if llm_model else {}
    llm = get_llm(llm_backend, **llm_kwargs)
    logger.info(f"LLM backend: {llm_backend}")

    # Recomputar contadores pra stats a partir do que já foi processado
    entity_counts = {}
    relation_counts = {}
    for t in all_triples:
        for ent, etype in [(t.subject, t.subject_type), (t.object, t.object_type)]:
            key = f"{etype}:{ent}"
            entity_counts[key] = entity_counts.get(key, 0) + 1
        relation_counts[t.relation] = relation_counts.get(t.relation, 0) + 1

    quota_stopped = False

    for i, chunk in enumerate(to_process):
        logger.info(f"[{i+1}/{len(to_process)}] {chunk['doc_name']} — chunk {chunk['chunk_id']}")

        try:
            result = extract_triples_from_chunk(chunk, llm)
        except (QuotaExceededError, APIUnavailableError) as e:
            # Parada RETOMÁVEL: salvar tudo antes de sair. O chunk atual NÃO é
            # adicionado a all_results, então a re-execução o reprocessa.
            is_quota = isinstance(e, QuotaExceededError)
            reason = "QUOTA EXCEEDED" if is_quota else "API INDISPONÍVEL (falha transitória)"
            logger.error(f"\n{'='*60}")
            logger.error(f"🛑 {reason} — parando extração de forma retomável")
            logger.error(f"{'='*60}")
            logger.error(f"Mensagem: {e}")
            logger.error(f"Chunks processados nesta sessão: {i}/{len(to_process)}")
            logger.error(f"Total já processado (todas as sessões): {len(all_results)}")
            logger.error(f"Chunks restantes: {len(to_process) - i}")
            logger.error(f"Para retomar, rode o mesmo comando — o script continua "
                         f"automaticamente de onde parou (lê {results_file.name}).")
            _save_progress(triples_file, results_file, all_triples, all_results)
            logger.error(f"Progresso salvo em {output_dir}")
            quota_stopped = True
            break

        all_results.append(result)

        for t in result.triples:
            all_triples.append(t)
            for ent, etype in [(t.subject, t.subject_type), (t.object, t.object_type)]:
                key = f"{etype}:{ent}"
                entity_counts[key] = entity_counts.get(key, 0) + 1
            relation_counts[t.relation] = relation_counts.get(t.relation, 0) + 1

        if result.triples:
            logger.info(f"  → {len(result.triples)} triples")
        elif result.error:
            logger.warning(f"  → Erro: {result.error}")
        else:
            logger.info(f"  → 0 triples")

        if (i + 1) % batch_save_interval == 0:
            _save_progress(triples_file, results_file, all_triples, all_results)
            logger.info(f"  [checkpoint] {len(all_triples)} triples salvos")

    _save_progress(triples_file, results_file, all_triples, all_results)

    stats = {
        "total_chunks_target": len(chunks),
        "chunks_processed": len(all_results),
        "chunks_remaining": len(chunks) - len(all_results),
        "chunks_with_triples": sum(1 for r in all_results if r.triples),
        "chunks_with_errors": sum(1 for r in all_results if r.error),
        "total_triples": len(all_triples),
        "avg_triples_per_chunk": len(all_triples) / max(len(all_results), 1),
        "unique_entities": len(entity_counts),
        "relation_distribution": dict(sorted(
            relation_counts.items(), key=lambda x: x[1], reverse=True,
        )),
        "top_entities": sorted(
            entity_counts.items(), key=lambda x: x[1], reverse=True,
        )[:30],
        "documents_processed": sorted(set(c["doc_name"] for c in chunks)),
        "stopped_due_to_quota": quota_stopped,
        "stopped_resumable": quota_stopped,
    }

    (output_dir / "extraction_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False)
    )
    _print_stats(stats)
    if quota_stopped:
        logger.warning(
            f"\n⚠ Execução interrompida (cota ou API indisponível). Pra retomar: "
            f"rode o MESMO comando — as {stats['chunks_remaining']} queries "
            f"pendentes serão processadas automaticamente."
        )
    return stats


def _atomic_write_lines(path: Path, lines) -> None:
    """Escreve linhas de forma atômica: grava em arquivo temporário no mesmo
    diretório e faz os.replace (rename atômico). Assim, um kill no meio do
    checkpoint não corrompe/trunca o arquivo de progresso existente."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        for line in lines:
            f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _save_progress(triples_file, results_file, triples, results):
    _atomic_write_lines(
        triples_file,
        (json.dumps(asdict(t), ensure_ascii=False) for t in triples),
    )

    def _result_records():
        for r in results:
            record = {
                "chunk_id": r.chunk_id,
                "source_doc": r.source_doc,
                "num_triples": len(r.triples),
                "extraction_time": r.extraction_time,
                "error": r.error,
                "triple_summaries": [
                    f"({t.subject}) -[{t.relation}]-> ({t.object})"
                    for t in r.triples
                ],
            }
            yield json.dumps(record, ensure_ascii=False)

    _atomic_write_lines(results_file, _result_records())


def _print_stats(stats):
    logger.info(f"\n{'='*60}")
    logger.info("EXTRAÇÃO DE TRIPLES — ESTATÍSTICAS")
    logger.info(f"{'='*60}")
    # Compat com stats antigos sem os novos campos
    total = stats.get("total_chunks_target", stats.get("total_chunks", 0))
    processed = stats.get("chunks_processed", stats.get("total_chunks", 0))
    remaining = stats.get("chunks_remaining", 0)
    logger.info(f"Chunks alvo:            {total}")
    logger.info(f"Chunks processados:     {processed}")
    if remaining:
        logger.info(f"Chunks pendentes:       {remaining}")
    cov = stats["chunks_with_triples"] / max(processed, 1)
    logger.info(f"Chunks com triples:     {stats['chunks_with_triples']} ({cov:.0%})")
    logger.info(f"Chunks com erro:        {stats['chunks_with_errors']}")
    logger.info(f"Total de triples:       {stats['total_triples']}")
    logger.info(f"Média por chunk:        {stats['avg_triples_per_chunk']:.1f}")
    logger.info(f"Entidades únicas:       {stats['unique_entities']}")
    logger.info(f"\nDistribuição de relações:")
    for rel, count in stats["relation_distribution"].items():
        logger.info(f"  {rel:<25s}: {count:>5d}")
    logger.info(f"\nTop 15 entidades:")
    for ent, count in stats["top_entities"][:15]:
        logger.info(f"  {ent:<50s}: {count:>3d}")


# ═══════════════════════════════════════════════════════════════════
# Construção do grafo
# ═══════════════════════════════════════════════════════════════════

def build_graph_from_triples(
    triples_file: Path,
    chunks: list,
    output_dir: Path,
) -> dict:
    """
    Converte triples em entity_nodes / chunk_nodes / entity_edges /
    chunk_entity_edges prontos para ingestão no Neo4j.
    """
    triples = [json.loads(l) for l in triples_file.read_text().strip().split("\n") if l]

    entities = {}  # "Type:name" → {entity_id, name, type, mention_count, source_chunks}
    edges = []
    chunk_entity_edges = []

    for t in triples:
        for role in ("subject", "object"):
            name = t[role]
            etype = t[f"{role}_type"]
            key = f"{etype}:{name}"
            if key not in entities:
                entities[key] = {
                    "entity_id": hashlib.md5(key.encode()).hexdigest()[:10],
                    "name": name,
                    "type": etype,
                    "mention_count": 0,
                    "source_chunks": set(),
                }
            entities[key]["mention_count"] += 1
            entities[key]["source_chunks"].add(t["source_chunk_id"])

        src_key = f"{t['subject_type']}:{t['subject']}"
        dst_key = f"{t['object_type']}:{t['object']}"
        edges.append({
            "source_id": entities[src_key]["entity_id"],
            "target_id": entities[dst_key]["entity_id"],
            "relation": t["relation"],
            "evidence": t.get("evidence", ""),
            "source_chunk_id": t["source_chunk_id"],
            "source_doc": t.get("source_doc", ""),
        })

        for key, target_type in ((src_key, t["subject_type"]), (dst_key, t["object_type"])):
            chunk_entity_edges.append({
                "source_id": t["source_chunk_id"],
                "source_type": "DocChunk",
                "target_id": entities[key]["entity_id"],
                "target_type": target_type,
                "relation": "MENTIONS",
            })

    for e in entities.values():
        e["source_chunks"] = sorted(e["source_chunks"])

    (output_dir / "entity_nodes.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in entities.values())
    )

    # Incluir TODOS os chunks como nós DocChunk (incluindo os sem triples):
    # - Chunks com triples: conectados ao grafo via arestas chunk→entity (MENTIONS)
    # - Chunks sem triples: nós "ilhados" — ainda recuperáveis via FAISS/BM25
    # Isso preserva o corpus completo para o benchmark.
    chunks_with_triples = {t["source_chunk_id"] for t in triples}
    chunk_map = {c["chunk_id"]: c for c in chunks}
    chunk_nodes = []
    for c in chunks:
        chunk_nodes.append({
            "node_id": c["chunk_id"],
            "type": "DocChunk",
            "text": c.get("text", "")[:2000],
            "doc_name": c.get("doc_name", ""),
            "has_triples": c["chunk_id"] in chunks_with_triples,
        })
    (output_dir / "chunk_nodes.jsonl").write_text(
        "\n".join(json.dumps(n, ensure_ascii=False) for n in chunk_nodes)
    )

    (output_dir / "entity_edges.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in edges)
    )

    # Deduplicar chunk→entity edges
    seen = set()
    deduped = []
    for edge in chunk_entity_edges:
        key = (edge["source_id"], edge["target_id"])
        if key not in seen:
            seen.add(key)
            deduped.append(edge)
    (output_dir / "chunk_entity_edges.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in deduped)
    )

    stats = {
        "total_entity_nodes": len(entities),
        "total_chunk_nodes": len(chunk_nodes),
        "total_entity_edges": len(edges),
        "total_chunk_entity_edges": len(deduped),
        "entity_type_distribution": {},
    }
    for e in entities.values():
        stats["entity_type_distribution"][e["type"]] = \
            stats["entity_type_distribution"].get(e["type"], 0) + 1

    (output_dir / "graph_build_stats.json").write_text(json.dumps(stats, indent=2))

    logger.info(f"\n{'='*60}\nGRAFO CONSTRUÍDO\n{'='*60}")
    logger.info(f"Nós entidade:           {stats['total_entity_nodes']}")
    logger.info(f"Nós chunk:              {stats['total_chunk_nodes']}")
    logger.info(f"Arestas entidade:       {stats['total_entity_edges']}")
    logger.info(f"Arestas chunk-entidade: {stats['total_chunk_entity_edges']}")
    logger.info(f"\nTipos de entidade:")
    for t, c in sorted(stats["entity_type_distribution"].items(),
                       key=lambda x: x[1], reverse=True):
        logger.info(f"  {t:<25s}: {c:>5d}")
    return stats


if __name__ == "__main__":
    import config

    parser = argparse.ArgumentParser(description="Extração de triples jurídicos")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="PDFs (default: config.DATA_DIR)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Saída (default: config.TRIPLES_DIR)")
    parser.add_argument("--llm-backend",
                        choices=["mock", "local", "api", "anthropic", "openai"],
                        default="openai")
    parser.add_argument("--llm-model", type=str, default=None,
                        help="Ex: gpt-4o-mini, claude-sonnet-4-20250514")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip", type=int, default=0,
                        help="Pula N chunks iniciais (úteis p/ pular boilerplate)")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--min-chunk-chars", type=int, default=200,
                        help="Filtra chunks menores que N chars (capa/TOC)")
    parser.add_argument("--chunks-file", type=str, default=None,
                        help="JSONL de chunks amostrados; se usado, ignora o chunking do data-dir")
    parser.add_argument("--build-graph", action="store_true")
    args = parser.parse_args()

    data_dir = resolve_cli_path(args.data_dir, config.DATA_DIR)
    output_dir = resolve_cli_path(args.output_dir, config.TRIPLES_DIR)
    chunks_file = resolve_cli_path(args.chunks_file, None) if args.chunks_file else None

    stats = extract_all_triples(
        data_dir=data_dir,
        output_dir=output_dir,
        llm_backend=args.llm_backend,
        llm_model=args.llm_model,
        chunk_size=args.chunk_size,
        limit=args.limit,
        skip=args.skip,
        min_chunk_chars=args.min_chunk_chars,
        chunks_file=chunks_file,
    )

    if args.build_graph:
        if chunks_file:
            chunks = load_chunks_jsonl(chunks_file)
        else:
            chunks = chunk_documents(data_dir, args.chunk_size)
        triples_file = output_dir / "triples.jsonl"
        build_graph_from_triples(triples_file, chunks, output_dir)
