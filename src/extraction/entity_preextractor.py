"""
Pré-extração determinística de entidades jurídicas.

Fase 1 do pipeline híbrido:
- eyecite: citações de caso US (formato reporter-based)
- regex: statutes (Amendments, U.S.C., CFR, Named Acts, EU Treaty articles)
- regex: citações EU (Case C-XXX/YY, Cases X/Y and Z/W)
- lista curada: Courts (SCOTUS, ECJ, Circuits, etc.)
- (opcional) spaCy NER complementar

Fase 2 (no triple_extractor.py): o LLM recebe o chunk + entidades
pré-identificadas e extrai apenas as RELAÇÕES entre elas + entidades
doutrinárias (LegalPrinciple, StandardOfReview, etc).
"""
import logging
import re
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# eyecite opcional — graceful fallback
try:
    from eyecite import get_citations
    from eyecite.models import FullCaseCitation
    EYECITE_AVAILABLE = True
except ImportError:
    EYECITE_AVAILABLE = False
    logger.warning("eyecite não instalado. Citações US via regex apenas.")

try:
    import spacy  # noqa
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False


@dataclass
class PreExtractedEntity:
    name: str
    entity_type: str         # Case, Statute, Court
    raw_text: str
    start: int = -1
    end: int = -1
    citation: str = ""
    authority_level: int = 0
    extraction_method: str = ""


# ═══════════════════════════════════════════════════════════════
# Courts — lista curada
# ═══════════════════════════════════════════════════════════════

KNOWN_COURTS = {
    # US Federal
    "supreme court of the united states": ("Supreme Court of the United States", 5),
    "supreme court": ("Supreme Court of the United States", 5),
    "scotus": ("Supreme Court of the United States", 5),
    "u.s. supreme court": ("Supreme Court of the United States", 5),
    # US Circuits
    "first circuit": ("U.S. Court of Appeals, First Circuit", 4),
    "second circuit": ("U.S. Court of Appeals, Second Circuit", 4),
    "third circuit": ("U.S. Court of Appeals, Third Circuit", 4),
    "fourth circuit": ("U.S. Court of Appeals, Fourth Circuit", 4),
    "fifth circuit": ("U.S. Court of Appeals, Fifth Circuit", 4),
    "sixth circuit": ("U.S. Court of Appeals, Sixth Circuit", 4),
    "seventh circuit": ("U.S. Court of Appeals, Seventh Circuit", 4),
    "eighth circuit": ("U.S. Court of Appeals, Eighth Circuit", 4),
    "ninth circuit": ("U.S. Court of Appeals, Ninth Circuit", 4),
    "tenth circuit": ("U.S. Court of Appeals, Tenth Circuit", 4),
    "eleventh circuit": ("U.S. Court of Appeals, Eleventh Circuit", 4),
    "d.c. circuit": ("U.S. Court of Appeals, D.C. Circuit", 4),
    "federal circuit": ("U.S. Court of Appeals, Federal Circuit", 4),
    # EU
    "european court of justice": ("Court of Justice of the European Union", 5),
    "court of justice of the european union": ("Court of Justice of the European Union", 5),
    "ecj": ("Court of Justice of the European Union", 5),
    "cjeu": ("Court of Justice of the European Union", 5),
    "court of justice": ("Court of Justice of the European Union", 5),
    "general court": ("General Court of the European Union", 4),
    "court of first instance": ("General Court of the European Union", 4),
    "european court of human rights": ("European Court of Human Rights", 5),
    "echr": ("European Court of Human Rights", 5),
    # UK
    "house of lords": ("House of Lords (Judicial)", 5),
    "uk supreme court": ("Supreme Court of the United Kingdom", 5),
    "privy council": ("Judicial Committee of the Privy Council", 4),
    "court of appeal": ("Court of Appeal of England and Wales", 4),
    "high court": ("High Court of Justice", 3),
    # International
    "international court of justice": ("International Court of Justice", 5),
    "icj": ("International Court of Justice", 5),
}

_court_patterns = sorted(KNOWN_COURTS.keys(), key=len, reverse=True)
_court_regex = re.compile(
    r"\b(" + "|".join(re.escape(c) for c in _court_patterns) + r")\b",
    re.IGNORECASE,
)


# ═══════════════════════════════════════════════════════════════
# Statutes — regex
# ═══════════════════════════════════════════════════════════════

STATUTE_PATTERNS = [
    # ECHR Convention / Protocol anchors
    re.compile(
        r"\b(Articles?\s+\d+(?:\s*,\s*\d+)*(?:\s+and\s+\d+)?\s+of\s+the\s+Convention)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(Article\s+\d+(?:\s*§\s*\d+)?(?:\s+of\s+the\s+Convention)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(Article\s+\d+\s+of\s+Protocol\s+No\.?\s+\d+)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(Protocol\s+No\.?\s+\d+)\b", re.IGNORECASE),
    # UK/EU data-protection anchors
    re.compile(r"\b(UK\s+GDPR|GDPR|General\s+Data\s+Protection\s+Regulation)\b", re.IGNORECASE),
    # US Amendments
    re.compile(
        r"\b((?:First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|"
        r"Tenth|Eleventh|Twelfth|Thirteenth|Fourteenth|Fifteenth|Sixteenth|"
        r"Seventeenth|Eighteenth|Nineteenth|Twentieth|Twenty-[Ff]irst|"
        r"Twenty-[Ss]econd|Twenty-[Tt]hird|Twenty-[Ff]ourth|Twenty-[Ff]ifth|"
        r"Twenty-[Ss]ixth|Twenty-[Ss]eventh|"
        r"1st|2nd|3rd|[4-9]th|1[0-9]th|2[0-7]th)\s+Amendment)\b",
        re.IGNORECASE,
    ),
    # US Code
    re.compile(r"\b(\d+\s+U\.?S\.?C\.?\s*§§?\s*[\d\w\-\.]+)\b"),
    # CFR
    re.compile(r"\b(\d+\s+C\.?F\.?R\.?\s*§§?\s*[\d\w\.\-]+)\b"),
    # Public Law
    re.compile(r"\b(Pub(?:lic)?\.?\s*L(?:aw)?\.?\s*(?:No\.?\s*)?\d[\d\-]+)\b"),
    # Statutes at Large
    re.compile(r"\b(\d+\s+Stat\.?\s*\d+)\b"),
    # Named Acts (conservador — requer 2+ palavras capitalizadas)
    re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\s+Act(?:\s+of\s+\d{4})?)\b"),
    # EU Treaty articles
    re.compile(r"\b(Art(?:icle)?\.?\s*\d+(?:\(\d+\))?(?:\([a-z]\))?\s*[A-Z]{2,}[\w\-]*)\b"),
    # EU Treaty refs
    re.compile(r"\b((?:ECSC|EEC|EC|EU|TEU|TFEU)\s+Treaty|Treaty\s+of\s+[A-Z]\w+)\b"),
    # EU secondary law
    re.compile(
        r"\b((?:Regulation|Directive|Decision)\s*\(?(?:EC|EU|EEC)?\)?\s*"
        r"(?:No\.?\s*)?\d+/\d+(?:/\w+)?)\b"
    ),
]


# ═══════════════════════════════════════════════════════════════
# EU/ECHR Cases — regex (eyecite não cobre)
# ═══════════════════════════════════════════════════════════════

EU_CASE_PATTERNS = [
    # "Case C-148/02 Garcia Avello [2003] ECR I-11613"
    re.compile(
        r"\b(Cases?\s+[CT][\-–]\d+/\d+"
        r"(?:\s+and\s+[CT]?[\-–]?\d[\d\-]*/\d+)*"
        r"(?:\s+[A-Z][\w\s\.\-]*?)?"
        r")(?=\s*[\[\(\s,\.]|\s*$)",
        re.IGNORECASE,
    ),
    # "Cases 7/56 and 3-7/57 Algera"
    re.compile(
        r"\b(Cases?\s+\d+/\d+(?:\s+and\s+\d[\d\-]*/\d+)*"
        r"(?:\s+[A-Z][\w\s\.\-]*?)?"
        r")(?=\s*[\[\(\s,\.]|\s*$)",
        re.IGNORECASE,
    ),
]

ECHR_CASE_PATTERNS = [
    # "Fuentes Bobo v. Spain, 2000, § 38"
    # "Konstantin Markin v. Russia [GC], 2012, § 127"
    # "The Sunday Times v. the United Kingdom (no. 2), 1991, § 50"
    re.compile(
        r"\b("
        r"[A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ'\.\-]*"
        r"(?:\s+(?:[A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ'\.\-]*|&|and|for|Others|the|of|no\.|\(no\.\s*\d+\))){0,12}"
        r"\s+v\.?\s+"
        r"(?:the\s+)?[A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ'\.\-]*"
        r"(?:\s+(?:[A-ZÀ-ÖØ-Þ][\wÀ-ÖØ-öø-ÿ'\.\-]*|&|and|for|Others|the|of|Republic|United|Kingdom|Netherlands|Moldova|States|\(no\.\s*\d+\))){0,12}"
        r")\s*(?:\[[A-Z]{2,}\])?,?\s*(\d{4})\b",
        re.UNICODE,
    ),
]


# ═══════════════════════════════════════════════════════════════
# Extração principal
# ═══════════════════════════════════════════════════════════════

def preextract_entities(text: str) -> list:
    """Extrai entidades via ferramentas determinísticas. Retorna ordenado por posição."""
    entities = []
    entities.extend(_extract_cases_eyecite(text))
    entities.extend(_extract_cases_eu(text))
    entities.extend(_extract_cases_echr(text))
    entities.extend(_extract_statutes(text))
    entities.extend(_extract_courts(text))
    entities = _deduplicate_by_span(entities)
    entities.sort(key=lambda e: e.start if e.start >= 0 else float("inf"))
    return entities


def _extract_cases_eyecite(text: str) -> list:
    if not EYECITE_AVAILABLE:
        return _extract_cases_us_regex(text)

    entities = []
    try:
        citations = get_citations(text)
        for cite in citations:
            if not isinstance(cite, FullCaseCitation):
                continue

            case_name = ""
            if hasattr(cite, "metadata") and cite.metadata:
                plaintiff = getattr(cite.metadata, "plaintiff", "") or ""
                defendant = getattr(cite.metadata, "defendant", "") or ""
                if plaintiff and defendant:
                    case_name = f"{plaintiff} v. {defendant}"

            if not case_name:
                case_name = _extract_case_name_from_context(text, cite)

            # Citação curta: "384 U.S. 436 (1966)" em vez do repr verboso
            citation_str = ""
            try:
                g = cite.groups
                volume = g.get("volume", "")
                reporter = g.get("reporter", "")
                page = g.get("page", "")
                year = getattr(cite.metadata, "year", "") if cite.metadata else ""
                citation_str = f"{volume} {reporter} {page}".strip()
                if year:
                    citation_str += f" ({year})"
            except Exception:
                citation_str = cite.corrected_citation() if hasattr(cite, "corrected_citation") else str(cite)

            raw = citation_str or str(cite)
            start = end = -1
            if hasattr(cite, "span") and callable(cite.span):
                try:
                    start, end = cite.span()
                except Exception:
                    pass

            normalized = _normalize_case_name(case_name or citation_str)
            if not normalized.strip():
                # Normalização destruiu tudo — usar a citação como nome de último recurso
                normalized = (citation_str or raw).lower().strip()
            if not normalized or len(normalized) < 2:
                continue  # Sem nome útil — pular

            entities.append(PreExtractedEntity(
                name=normalized,
                entity_type="Case",
                raw_text=raw,
                start=start,
                end=end,
                citation=citation_str,
                extraction_method="eyecite",
            ))
    except Exception as e:
        logger.debug(f"eyecite error: {e}")
    return entities


def _extract_case_name_from_context(text: str, cite) -> str:
    """Tenta achar 'X v. Y' imediatamente antes da citação."""
    if not hasattr(cite, "span") or not callable(cite.span):
        return ""
    try:
        start, _ = cite.span()
    except Exception:
        return ""
    prefix = text[max(0, start - 100):start].strip()
    match = re.search(r"([A-Z][\w\.\s]+\s+v\.?\s+[A-Z][\w\.\s]+?)\s*[,;]?\s*$", prefix)
    if match:
        return match.group(1).strip()
    return ""


def _extract_cases_us_regex(text: str) -> list:
    """Fallback pro caso eyecite estar indisponível."""
    entities = []
    pattern = re.compile(
        r"([A-Z][\w\.\s]+?\s+v\.?\s+[A-Z][\w\.\s]+?)"
        r",?\s*(\d+\s+(?:U\.S\.|S\.\s*Ct\.|L\.\s*Ed\.|F\.\d[a-z]*|F\.\s*Supp)"
        r"\s*\.?\s*\d+)"
        r"(?:\s*\((\d{4})\))?"
    )
    for m in pattern.finditer(text):
        name = m.group(1).strip()
        cite = m.group(2).strip()
        year = m.group(3) or ""
        entities.append(PreExtractedEntity(
            name=_normalize_case_name(name),
            entity_type="Case",
            raw_text=m.group(0),
            start=m.start(),
            end=m.end(),
            citation=f"{cite}" + (f" ({year})" if year else ""),
            extraction_method="regex_us",
        ))
    return entities


def _extract_cases_eu(text: str) -> list:
    entities = []
    for pattern in EU_CASE_PATTERNS:
        for m in pattern.finditer(text):
            raw = m.group(0).strip()
            name = m.group(1).strip() if m.lastindex and m.lastindex >= 1 else raw
            normalized = _normalize_case_name(name)
            if not normalized.strip():
                # Fallback: usar a citação raw (ex: "case c-376/98") como nome
                normalized = raw.lower().strip()
            if not normalized or len(normalized) < 2:
                continue
            entities.append(PreExtractedEntity(
                name=normalized,
                entity_type="Case",
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                citation=raw,
                extraction_method="regex_eu",
            ))
    return entities


def _extract_cases_echr(text: str) -> list:
    """Extract ECtHR-style case citations not covered by eyecite.

    The ECHR guides mostly cite cases as "Name v. State, YEAR, § N",
    without reporter citations. These are high-value anchors for the
    ECHR enrichment batch, so we treat the case name + year as a Case.
    """
    entities = []
    for pattern in ECHR_CASE_PATTERNS:
        for m in pattern.finditer(text):
            raw = m.group(0).strip()
            name = m.group(1).strip()
            year = m.group(2).strip() if m.lastindex and m.lastindex >= 2 else ""
            normalized = _normalize_case_name(name)
            if _is_suspicious_echr_case_name(normalized):
                continue
            entities.append(PreExtractedEntity(
                name=normalized,
                entity_type="Case",
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                citation=year,
                extraction_method="regex_echr",
            ))
    return entities


def _is_suspicious_echr_case_name(name: str) -> bool:
    """Reject common partial ECtHR case-name captures."""
    if not name or " v. " not in name:
        return True
    if re.match(r"^(?:in|see|see also|cf\.?|and|compare)\s+", name, flags=re.IGNORECASE):
        return True

    left_side = name.split(" v. ", 1)[0].strip(" .")
    # Usually caused by missing corporate prefixes in names such as
    # "News Verlags GmbH & Co.KG v. Austria".
    if re.fullmatch(
        r"(?:co\.?kg|co|kg|gmbh|ag|ltd|llc|b\.?v|s\.?a|oy|plc)",
        left_side,
        flags=re.IGNORECASE,
    ):
        return True
    return False


def _extract_statutes(text: str) -> list:
    entities = []
    for pattern in STATUTE_PATTERNS:
        for m in pattern.finditer(text):
            raw = m.group(1) if m.lastindex and m.lastindex >= 1 else m.group(0)
            # Correção A: lowercase normaliza duplicação "Art 11(3) CT-IGC" vs "art 11(3) ct-igc"
            normalized = re.sub(r"\s+", " ", raw).strip().lower()
            entities.append(PreExtractedEntity(
                name=normalized,
                entity_type="Statute",
                raw_text=m.group(0),
                start=m.start(),
                end=m.end(),
                extraction_method="regex_statute",
            ))
    return entities


def _extract_courts(text: str) -> list:
    entities = []
    for m in _court_regex.finditer(text):
        raw = m.group(0)
        key = raw.lower().strip()
        if key in KNOWN_COURTS:
            full_name, authority = KNOWN_COURTS[key]
            entities.append(PreExtractedEntity(
                name=full_name,
                entity_type="Court",
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                authority_level=authority,
                extraction_method="court_list",
            ))
    return entities


def _normalize_case_name(name: str) -> str:
    """Normaliza nome de caso removendo prefixos/sufixos de citação."""
    name = name.strip(" \t\n\r,;:()[]")
    if re.search(r"\s+v\.?\s+", name, flags=re.IGNORECASE):
        previous = None
        while previous != name:
            previous = name
            name = re.sub(
                r"^(?:in|see\s+also|see|cf\.?|compare|and|for\s+instance|by\s+contrast)\s+",
                "",
                name,
                flags=re.IGNORECASE,
            ).strip(" \t\n\r,;:()[]")
    # Prefixo "Case C-XXX/YY" ou "Cases X/Y and Z/W"
    name = re.sub(
        r"^Cases?\s+(?:[CT][\-–])?\d+(?:/\d+)+"
        r"(?:\s+and\s+(?:[CT][\-–])?\d[\d\-]*/\d+)*\s*",
        "",
        name,
        flags=re.IGNORECASE,
    ).strip()
    # Remover marcadores procedimentais EU: "P" (appeal), "(P)", "(I)", "(II)",
    # "DEP", "REV" vindo após citação. Ex: "Case C-50/00 P" → name="P" → ""
    name = re.sub(r"^\(?[IVX]+\)?$", "", name).strip()  # I, II, III solo
    name = re.sub(r"^\(?P\)?$", "", name).strip()       # "P" solo
    name = re.sub(r"\s+\(?P\)?$", "", name).strip()     # "...  P" no fim
    name = re.sub(r"\s+\(?DEP\)?$", "", name, flags=re.IGNORECASE).strip()
    name = re.sub(r"\s+\(?REV\)?$", "", name, flags=re.IGNORECASE).strip()
    # Sufixos de citação
    name = re.sub(r"\[\d{4}\]\s*ECR\s*[\w\-]+", "", name).strip()
    name = re.sub(r"\(\d{4}\)$", "", name).strip()
    name = re.sub(
        r",?\s*\d+\s+(?:U\.S\.|S\.\s*Ct\.|F\.\d|ECR)[\s\.\d\w\-]*$", "", name,
    ).strip()
    # "et al"
    name = re.sub(r"\s+et\s+al\.?", "", name, flags=re.IGNORECASE).strip()
    # "para XX", "at XX"
    name = re.sub(r",?\s*(?:para|at)\s+\d+.*$", "", name).strip()
    # Pontuação final — preserva "." em abreviações (K.B.) mas remove ,;:
    name = name.rstrip(",;: ")
    return re.sub(r"\s+", " ", name).strip().lower()


def _deduplicate_by_span(entities: list) -> list:
    """Remove entidades com spans sobrepostos — mantém a mais longa."""
    if not entities:
        return []
    with_pos = [e for e in entities if e.start >= 0]
    without_pos = [e for e in entities if e.start < 0]
    with_pos.sort(key=lambda e: -(e.end - e.start))

    kept = []
    occupied = set()
    for e in with_pos:
        span = set(range(e.start, e.end))
        if not span & occupied:
            kept.append(e)
            occupied |= span
    return kept + without_pos


def format_entities_for_prompt(entities: list) -> str:
    """Formata entidades pré-extraídas para o prompt do LLM."""
    if not entities:
        return "No structured entities were pre-identified in this text."
    lines = []
    for e in entities:
        cite = f" (citation: {e.citation})" if e.citation else ""
        lines.append(f"- [{e.entity_type}] {e.name}{cite}")
    return "\n".join(lines)
