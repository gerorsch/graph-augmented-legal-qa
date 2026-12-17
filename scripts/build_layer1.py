"""
Build Layer 1 (Raw Legal KG) — Semana 1 do plano de publicação do dataset.

Inputs:
    - data/*.pdf                             (16 PDFs do corpus)
    - data/processed/triples/chunks.jsonl    (chunks atuais)
    - data/processed/triples/triples.jsonl   (triples extraídas)

Outputs (em data/releases/legal_kg_v1/):
    - corpus_manifest.json    (16 PDFs com SHA256 + flag de duplicate)
    - checksums.json          (SHA256 de todos os artefatos publicados)
    - ontology.json           (machine-readable: 13 nodes × 21 relations)
    - ontology.md             (human-readable)
    - dataset_card.md         (skeleton HF dataset card)
    - LICENSE                 (placeholder + auditoria pendente)
    - license_audit.md        (skeleton de auditoria por PDF)
    - layer1_raw/
        - chunks.jsonl        (com text — modo reproducible_full)
        - chunks_meta.jsonl   (sem text — modo public_kg_only)
        - raw_triples.jsonl   (cópia direta de triples.jsonl atual)

Uso:
    python scripts/build_layer1.py
    python scripts/build_layer1.py --release-dir custom_path
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.extraction.triple_extractor import (
    VALID_NODE_TYPES,
    VALID_RELATION_TYPES,
)

DATASET_VERSION = "legal_kg_v3"
EXTRACTION_PIPELINE_VERSION = "v1"


# ═══════════════════════════════════════════════════════════════════
# Ontologia — descrições humanas por tipo
# ═══════════════════════════════════════════════════════════════════

NODE_TYPES = {
    "DocChunk": {
        "description": (
            "A text segment of ~512 tokens extracted from a source legal document via "
            "LlamaIndex SentenceSplitter. DocChunks are evidence sources — they carry "
            "deterministic citation/statute relations but do NOT participate in the "
            "entity-only graph used for community detection."
        ),
        "examples": ["chunk a6f2745c11eb (excerpt from Doc3.pdf)"],
        "extraction_source": ["LlamaIndex SentenceSplitter (chunk_size=512, default overlap)"],
        "role": (
            "Evidence and mention index. Subject of deterministic CITES and "
            "REFERENCES_STATUTE relations (chunk → entity). Excluded from Leiden community "
            "detection (Layer 4); kept in chunk_mentions.jsonl for retrieval."
        ),
    },
    "Case": {
        "description": (
            "Judicial decision or court ruling, identified by name and/or formal citation. "
            "Anchor entity for argumentative reasoning across precedents."
        ),
        "examples": [
            "Brown v. Board of Education",
            "Marbury v. Madison",
            "Case T-201/99 (EU)",
            "Roe v. Wade",
        ],
        "extraction_source": [
            "eyecite (US case citations)",
            "EU regex (Case T-XXX/YY, Case C-XXX/YY patterns)",
            "LLM (validation against pre-extracted candidates)",
        ],
        "role": (
            "Subject of CITES, RELYING_ON, OVERRULED_BY, DISTINGUISHED_FROM, "
            "ESTABLISHED_BY (incoming), DECIDED_BY (outgoing). Object of CITES, "
            "OVERRULED_BY, DISTINGUISHED_FROM."
        ),
    },
    "Statute": {
        "description": (
            "Statutory law, treaty article, regulation, constitutional amendment, code "
            "section, or any binding written legal instrument."
        ),
        "examples": [
            "U.S. Constitution Art. III",
            "art 6 eu",
            "14th amendment",
            "Code of Civil Procedure §337",
        ],
        "extraction_source": [
            "8 regex multi-patterns (Article N, §N, Art. N, etc.)",
            "LLM normalization for variant forms",
        ],
        "role": (
            "Object of REFERENCES_STATUTE (from DocChunk or Case). "
            "Subject of DEFINES, INTERPRETS (passive), MODIFIED_BY, ABROGATED_BY."
        ),
    },
    "Court": {
        "description": (
            "Judicial body, tribunal, or court of any jurisdiction. Resolved against a "
            "curated alias list to handle variants."
        ),
        "examples": [
            "U.S. Supreme Court",
            "European Court of Justice",
            "Court of Appeals (5th Cir.)",
            "Constitutional Court",
        ],
        "extraction_source": [
            "Curated list of 39 variants → 14 canonical courts",
            "LLM validation",
        ],
        "role": "Object of DECIDED_BY (Case → Court). Used for jurisdictional context.",
        "properties": {
            "authority_level": {
                "type": "int",
                "domain": "1–5 (higher = more authoritative)",
                "values": {
                    "5": "Court of last resort (U.S. Supreme Court, CJEU, ECtHR, UK Supreme Court)",
                    "4": "Intermediate appellate (U.S. Circuit Courts, EU General Court, Court of Appeal)",
                    "3": "High Court / national first-instance superior court",
                    "2": "Trial / district court",
                    "1": "Other / unresolved",
                },
                "source": (
                    "src/extraction/entity_preextractor.py (KNOWN_COURTS + authority_level "
                    "mapping). Vertical OVERRULED_BY relations are only meaningful between "
                    "courts of differing authority_level; CONFLICTS_WITH (circuit splits) is "
                    "horizontal (same level)."
                ),
            }
        },
    },
    "LegalPrinciple": {
        "description": (
            "Abstract principle of law — a foundational normative concept invoked in "
            "argument or doctrine. Distinct from a specific test or rule."
        ),
        "examples": ["due process", "equal protection", "rule of law", "separation of powers"],
        "extraction_source": ["LLM (post-deterministic extraction)"],
        "role": (
            "Subject and object of DEFINES, APPLIED_IN, ESTABLISHED_BY, "
            "MODIFIED_BY, CONFLICTS_WITH."
        ),
    },
    "LegalTest": {
        "description": (
            "Analytical framework or formal test used to evaluate a legal question. "
            "Composed of one or more elements/prongs."
        ),
        "examples": ["Lemon test", "rational basis test", "proportionality test", "Miller test"],
        "extraction_source": ["LLM"],
        "role": (
            "Subject of HAS_ELEMENT, APPLIES_WHEN, ESTABLISHES_STANDARD. "
            "Object of ESTABLISHED_BY, APPLIED_IN."
        ),
    },
    "LegalDoctrine": {
        "description": (
            "Composite legal doctrine — a body of established jurisprudential rules and "
            "principles applied in a specific area."
        ),
        "examples": [
            "exclusionary rule",
            "doctrine of separation of powers",
            "doctrine of unconscionability",
        ],
        "extraction_source": ["LLM"],
        "role": (
            "Subject of HAS_EXCEPTION, IS_TYPE_OF, APPLIED_IN, MODIFIED_BY, "
            "ABROGATED_BY. Object of ESTABLISHED_BY."
        ),
    },
    "LegalElement": {
        "description": (
            "An individual prong, factor, or constitutive element of a test or doctrine. "
            "Atomic component of a multi-part legal analysis."
        ),
        "examples": [
            "compelling interest",
            "narrow tailoring",
            "secular purpose (Lemon test prong 1)",
        ],
        "extraction_source": ["LLM"],
        "role": "Object of HAS_ELEMENT (Test/Doctrine → Element).",
    },
    "LegalException": {
        "description": "Recognized exception to a general legal rule, principle, or doctrine.",
        "examples": [
            "good faith exception (to exclusionary rule)",
            "exigent circumstances exception",
            "consent exception",
        ],
        "extraction_source": ["LLM"],
        "role": "Object of HAS_EXCEPTION (Rule/Doctrine → Exception).",
    },
    "LegalRight": {
        "description": (
            "Fundamental or substantive right held by individuals or entities, recognized "
            "by constitutional, statutory, or case law."
        ),
        "examples": [
            "right to counsel",
            "right to privacy",
            "freedom of speech",
            "right to due process",
        ],
        "extraction_source": ["LLM"],
        "role": (
            "Subject and object of DEFINES, IS_TYPE_OF, APPLIED_IN, "
            "TRIGGERS_STANDARD."
        ),
    },
    "LegalConcept": {
        "description": (
            "Generic legal concept that does not fit a more specific type. Catch-all "
            "category for abstract jurisprudential terms."
        ),
        "examples": [
            "stare decisis",
            "judicial review",
            "originalism",
            "natural law",
        ],
        "extraction_source": ["LLM"],
        "role": "Subject and object of DEFINES, IS_TYPE_OF, CONTRASTS_WITH, APPLIED_IN.",
    },
    "StandardOfReview": {
        "description": (
            "Level of judicial scrutiny applied when evaluating a law or government action. "
            "Distinct from LegalTest — it is the standard, not the analytical framework."
        ),
        "examples": ["strict scrutiny", "rational basis review", "intermediate scrutiny"],
        "extraction_source": ["LLM"],
        "role": (
            "Object of TRIGGERS_STANDARD (SuspectClass → Standard), ESTABLISHES_STANDARD "
            "(Case/Test → Standard), SURVIVES_STANDARD / FAILS_STANDARD (Case → Standard)."
        ),
    },
    "SuspectClassification": {
        "description": (
            "Classification (e.g., race, national origin, religion) that triggers a "
            "specific level of judicial scrutiny under equal protection analysis."
        ),
        "examples": ["race", "national origin", "religion", "alienage", "gender"],
        "extraction_source": ["LLM"],
        "role": "Subject of TRIGGERS_STANDARD (SuspectClass → Standard).",
        "future_work": (
            "DEFERRED granularity (not yet modeled): the tier system is currently flattened. "
            "A future revision could add a `classification_tier` property "
            "(suspect / quasi-suspect / non-suspect) — or a separate QuasiSuspectClassification "
            "node — so TRIGGERS_STANDARD maps race/national-origin → strict scrutiny vs. "
            "gender/legitimacy → intermediate scrutiny (Craig v. Boren, 1976) vs. "
            "age/wealth → rational basis. Until then, SuspectClassification is tier-agnostic "
            "and does not imply the level of scrutiny by itself."
        ),
    },
    "RatioDecidendi": {
        "description": (
            "The holding / ratio decidendi of a case — the rule of law the court actually "
            "decided, as distinct from obiter dicta (remarks in passing). Under stare decisis "
            "only the ratio is binding; this node lets citations and reasoning distinguish "
            "binding holdings from non-binding dicta."
        ),
        "examples": [
            "separate-but-equal violates equal protection",
            "warrantless search of a home is presumptively unreasonable",
        ],
        "extraction_source": ["LLM (holding cues: 'held that', 'we hold', 'the holding is')"],
        "role": (
            "Object of HAS_RATIO (Case → RatioDecidendi). Together with the optional "
            "`citation_type=holding` attribute on CITES, lets downstream graph queries join "
            "a citing case to the specific holding it relies on."
        ),
    },
}

# Sanity check
assert set(NODE_TYPES.keys()) == VALID_NODE_TYPES, (
    f"NODE_TYPES out of sync: missing={VALID_NODE_TYPES - set(NODE_TYPES)}, "
    f"extra={set(NODE_TYPES) - VALID_NODE_TYPES}"
)


RELATION_TYPES = {
    # Normativas (3)
    "CITES": {
        "category": "normative",
        "description": (
            "Citing case → cited case (precedent reference). The subject is the later "
            "(citing) case; the object is the earlier (cited) precedent."
        ),
        "domain": ["Case", "DocChunk"],
        "range": ["Case"],
        "default_weight": 0.70,
        "examples": [{"subject": "Loving v. Virginia", "object": "Brown v. Board"}],
        "extraction_source": "eyecite + LLM",
        "citation_type_values": ["holding", "dicta", "persuasive"],
        "note": (
            "Optional triple-level `citation_type` attribute distinguishes citation to a "
            "binding holding vs. non-binding obiter dicta vs. merely persuasive authority. "
            "A CITES with citation_type=holding can be joined to the target case's "
            "RatioDecidendi via HAS_RATIO."
        ),
    },
    "REFERENCES_STATUTE": {
        "category": "normative",
        "description": "A text passage or case references a statute or constitutional provision.",
        "domain": ["DocChunk", "Case"],
        "range": ["Statute"],
        "default_weight": 0.75,
        "examples": [{"subject": "chunk_a6f...", "object": "art 6 eu"}],
        "extraction_source": "regex + LLM",
    },
    "DECIDED_BY": {
        "category": "normative",
        "description": "A case was decided by a particular court.",
        "domain": ["Case"],
        "range": ["Court"],
        "default_weight": 0.60,
        "examples": [{"subject": "Brown v. Board", "object": "U.S. Supreme Court"}],
        "extraction_source": "LLM",
    },
    "HAS_RATIO": {
        "category": "normative",
        "description": (
            "A case has a ratio decidendi (holding) — the rule of law it actually decided. "
            "Structural link from the case to its binding holding, distinct from obiter dicta."
        ),
        "domain": ["Case"],
        "range": ["RatioDecidendi"],
        "default_weight": 0.85,
        "examples": [
            {"subject": "Brown v. Board", "object": "separate-but-equal violates equal protection"}
        ],
        "extraction_source": "LLM",
    },
    # Doutrinárias (8)
    "DEFINES": {
        "category": "doctrinal",
        "description": "A text or authority defines or explains a legal concept.",
        "domain": ["Statute", "Case", "LegalDoctrine", "DocChunk"],
        "range": [
            "LegalConcept", "LegalPrinciple", "LegalDoctrine", "LegalRight",
            "LegalTest", "StandardOfReview",
        ],
        "default_weight": 1.00,
        "examples": [{"subject": "U.S. Constitution Art. I", "object": "judicial power"}],
        "extraction_source": "LLM",
    },
    "HAS_ELEMENT": {
        "category": "doctrinal",
        "description": "A legal test or doctrine has a specific constituent element or prong.",
        "domain": ["LegalTest", "LegalDoctrine"],
        "range": ["LegalElement"],
        "default_weight": 0.95,
        "examples": [{"subject": "strict scrutiny", "object": "compelling interest"}],
        "extraction_source": "LLM",
    },
    "HAS_EXCEPTION": {
        "category": "doctrinal",
        "description": "A legal rule, principle, or doctrine has a recognized exception.",
        "domain": ["LegalDoctrine", "LegalPrinciple", "LegalRight"],
        "range": ["LegalException"],
        "default_weight": 0.65,
        "examples": [{"subject": "exclusionary rule", "object": "good faith exception"}],
        "extraction_source": "LLM",
    },
    "IS_TYPE_OF": {
        "category": "doctrinal",
        "description": (
            "A concept is a subcategory or specialization of another. Used at the INSTANCE "
            "level (this named concept is a kind of that named concept), not as a class-level "
            "taxonomy declaration. For class-level taxonomy, `owl:subClassOf` is the "
            "RDF-native alternative a downstream OWL export should prefer."
        ),
        "domain": ["LegalConcept", "LegalDoctrine", "LegalRight", "LegalPrinciple"],
        "range": ["LegalConcept", "LegalDoctrine", "LegalRight", "LegalPrinciple"],
        "default_weight": 0.70,
        "examples": [{"subject": "right to privacy", "object": "fundamental right"}],
        "extraction_source": "LLM",
    },
    "APPLIES_WHEN": {
        "category": "doctrinal",
        "description": (
            "A legal test applies under a specific NON-classification condition (a legal "
            "principle or concept). Classification triggers (race, gender, …) use "
            "TRIGGERS_STANDARD instead, which is the canonical classification → standard "
            "mechanism."
        ),
        "domain": ["LegalTest"],
        "range": ["LegalPrinciple", "LegalConcept"],
        "default_weight": 0.90,
        "examples": [
            {"subject": "Lemon test", "object": "Establishment Clause question"}
        ],
        "extraction_source": "LLM",
    },
    "CONTRASTS_WITH": {
        "category": "doctrinal",
        "description": "Two concepts, doctrines, or principles are explicitly contrasted or distinguished.",
        "domain": [
            "LegalConcept", "LegalPrinciple", "LegalDoctrine",
            "StandardOfReview", "LegalTest",
        ],
        "range": [
            "LegalConcept", "LegalPrinciple", "LegalDoctrine",
            "StandardOfReview", "LegalTest",
        ],
        "default_weight": 0.55,
        "examples": [{"subject": "rational basis", "object": "strict scrutiny"}],
        "extraction_source": "LLM",
        "symmetric": True,  # owl:SymmetricProperty — direction is not meaningful
    },
    "INTERPRETS": {
        "category": "doctrinal",
        "description": (
            "A case or legal authority interprets the meaning of a statute or "
            "constitutional provision."
        ),
        "domain": ["Case", "Court"],
        "range": ["Statute"],
        "default_weight": 0.90,
        "examples": [{"subject": "Marbury v. Madison", "object": "U.S. Constitution Art. III"}],
        "extraction_source": "LLM",
    },
    "TRIGGERS_STANDARD": {
        "category": "doctrinal",
        "description": (
            "A classification or right invocation triggers a specific level of scrutiny."
        ),
        "domain": ["SuspectClassification", "LegalRight"],
        "range": ["StandardOfReview"],
        "default_weight": 0.90,
        "examples": [{"subject": "race", "object": "strict scrutiny"}],
        "extraction_source": "LLM",
    },
    # Argumentativas (10)
    "ESTABLISHED_BY": {
        "category": "argumentative",
        "description": (
            "A legal principle, doctrine, test, or standard was established by a specific "
            "case. Semantic inverse of ESTABLISHES_STANDARD when both endpoints are "
            "Case ↔ Test/Standard."
        ),
        "domain": ["LegalPrinciple", "LegalDoctrine", "LegalTest", "StandardOfReview"],
        "range": ["Case"],
        "default_weight": 0.85,
        "examples": [{"subject": "right to counsel", "object": "Gideon v. Wainwright"}],
        "extraction_source": "LLM",
        "inverse_of": "ESTABLISHES_STANDARD",  # owl:inverseOf (Case ↔ Test/Standard)
    },
    "ESTABLISHES_STANDARD": {
        "category": "argumentative",
        "description": (
            "A case creates or formalizes a new test, standard, or doctrine. Semantic "
            "inverse of ESTABLISHED_BY."
        ),
        "domain": ["Case"],
        "range": ["LegalTest", "StandardOfReview", "LegalDoctrine"],
        "default_weight": 0.85,
        "examples": [{"subject": "Lemon v. Kurtzman", "object": "Lemon test"}],
        "extraction_source": "LLM",
        "inverse_of": "ESTABLISHED_BY",  # owl:inverseOf
    },
    "APPLIED_IN": {
        "category": "argumentative",
        "description": "A principle, doctrine, or test is applied in a specific case.",
        "domain": ["LegalPrinciple", "LegalDoctrine", "LegalTest"],
        "range": ["Case"],
        "default_weight": 0.80,
        "examples": [{"subject": "strict scrutiny", "object": "Korematsu v. United States"}],
        "extraction_source": "LLM",
    },
    "SURVIVES_STANDARD": {
        "category": "argumentative",
        "description": (
            "A case UPHOLDS the challenged law or government action under a specific standard "
            "of review — the law passes scrutiny and survives. Mutually exclusive outcome "
            "with FAILS_STANDARD (replaces the ambiguous former SATISFIES_STANDARD)."
        ),
        "domain": ["Case"],
        "range": ["StandardOfReview"],
        "default_weight": 0.75,
        "examples": [{"subject": "Korematsu v. United States", "object": "strict scrutiny"}],
        "extraction_source": "LLM",
        "outcome_pair": "FAILS_STANDARD",  # contrast pair (not an inverse): opposite outcomes
    },
    "FAILS_STANDARD": {
        "category": "argumentative",
        "description": (
            "A case STRIKES DOWN the challenged law or government action under a specific "
            "standard of review — the law fails scrutiny. Mutually exclusive outcome with "
            "SURVIVES_STANDARD (replaces the ambiguous former SATISFIES_STANDARD)."
        ),
        "domain": ["Case"],
        "range": ["StandardOfReview"],
        "default_weight": 0.75,
        "examples": [{"subject": "United States v. Virginia", "object": "intermediate scrutiny"}],
        "extraction_source": "LLM",
        "outcome_pair": "SURVIVES_STANDARD",  # contrast pair (not an inverse): opposite outcomes
    },
    "RELYING_ON": {
        "category": "argumentative",
        "description": (
            "A case relies on another as precedent for its reasoning. Stronger semantic "
            "claim than CITES (which is purely structural)."
        ),
        "domain": ["Case"],
        "range": ["Case"],
        "default_weight": 0.70,
        "examples": [{"subject": "Loving v. Virginia", "object": "Brown v. Board"}],
        "extraction_source": "LLM",
    },
    "OVERRULED_BY": {
        "category": "argumentative",
        "description": "A case is explicitly overruled by a later case.",
        "domain": ["Case"],
        "range": ["Case"],
        "default_weight": 0.50,
        "examples": [{"subject": "Plessy v. Ferguson", "object": "Brown v. Board"}],
        "extraction_source": "LLM",
    },
    "DISTINGUISHED_FROM": {
        "category": "argumentative",
        "description": (
            "A case is distinguished from another (i.e., declared inapplicable as "
            "precedent due to differing facts or context)."
        ),
        "domain": ["Case"],
        "range": ["Case"],
        "default_weight": 0.50,
        "examples": [{"subject": "Korematsu v. United States", "object": "Hirabayashi v. United States"}],
        "extraction_source": "LLM",
    },
    "CONFLICTS_WITH": {
        "category": "argumentative",
        "description": (
            "Two cases or principles have incompatible holdings or pose a tension "
            "(e.g., circuit split or doctrinal conflict)."
        ),
        "domain": ["Case", "LegalPrinciple", "LegalDoctrine"],
        "range": ["Case", "LegalPrinciple", "LegalDoctrine"],
        "default_weight": 0.50,
        "examples": [{"subject": "principle of democracy", "object": "principles furthering unity"}],
        "extraction_source": "LLM",
        "symmetric": True,  # owl:SymmetricProperty — incompatibility is mutual
    },
    "MODIFIED_BY": {
        "category": "argumentative",
        "description": "A doctrine, principle, or test is expanded or narrowed by a later case.",
        "domain": ["LegalDoctrine", "LegalPrinciple", "LegalTest", "StandardOfReview"],
        "range": ["Case"],
        "default_weight": 0.60,
        "examples": [{"subject": "margin of appreciation", "object": "proportionality test"}],
        "extraction_source": "LLM",
    },
    "ABROGATED_BY": {
        "category": "argumentative",
        "description": (
            "A doctrine, principle, common-law right, or rule is nullified by subsequent "
            "legislation. Stronger than OVERRULED_BY (which is jurisprudential, not "
            "legislative)."
        ),
        "domain": ["LegalDoctrine", "LegalPrinciple", "LegalRight"],
        "range": ["Statute"],
        "default_weight": 0.50,
        "examples": [
            {"subject": "common law privilege", "object": "Civil Rights Act of 1964"}
        ],
        "extraction_source": "LLM",
    },
}

# Sanity check
assert set(RELATION_TYPES.keys()) == VALID_RELATION_TYPES, (
    f"RELATION_TYPES out of sync: missing={VALID_RELATION_TYPES - set(RELATION_TYPES)}, "
    f"extra={set(RELATION_TYPES) - VALID_RELATION_TYPES}"
)


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, items):
    with path.open("w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


# ═══════════════════════════════════════════════════════════════════
# Step 1: Corpus manifest + checksums
# ═══════════════════════════════════════════════════════════════════

def build_corpus_manifest(
    pdf_dir: Path,
    chunks_file: Path,
    triples_file: Path,
    source_manifest_file: Path | None = None,
) -> dict:
    chunks_per_doc: dict[str, int] = defaultdict(int)
    with chunks_file.open() as f:
        for line in f:
            if line.strip():
                doc_name = json.loads(line)["doc_name"]
                chunks_per_doc[doc_name] += 1

    triples_per_doc: dict[str, int] = defaultdict(int)
    with triples_file.open() as f:
        for line in f:
            if line.strip():
                doc = json.loads(line).get("source_doc", "")
                triples_per_doc[doc] += 1

    if source_manifest_file:
        source_manifest = json.loads(source_manifest_file.read_text(encoding="utf-8"))
        documents = []
        for doc in source_manifest.get("documents", []):
            name = doc.get("file_name") or doc.get("name")
            if not name:
                continue
            documents.append({
                "name": name,
                "path": str(Path(source_manifest.get("corpus_dir", "")) / doc.get("local_path", name)),
                "size_bytes": doc.get("file_size", 0),
                "sha256": doc.get("sha256", ""),
                "duplicate_of": doc.get("duplicate_of"),
                "n_chunks": chunks_per_doc.get(name, doc.get("useful_chunks", 0)),
                "n_triples_as_source": triples_per_doc.get(name, 0),
                "license_status": doc.get("license_category", "TBD"),
                "license_audit": "see license_audit.md",
                "source_family": doc.get("source_family", ""),
                "corpus_role": doc.get("corpus_role", ""),
                "jurisdiction": doc.get("jurisdiction", ""),
                "historical": doc.get("historical", False),
                "included": doc.get("included", True),
                "parse_status": doc.get("parse_status", ""),
            })
        n_unique = len({d["sha256"] for d in documents if d["sha256"]})
        duplicate_count = sum(1 for d in documents if d["duplicate_of"])
        return {
            "version": DATASET_VERSION,
            "extraction_pipeline_version": EXTRACTION_PIPELINE_VERSION,
            "build_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "source_manifest": str(source_manifest_file),
            "n_documents_total": len(documents),
            "n_documents_unique": n_unique or len(documents),
            "n_documents_duplicate": duplicate_count,
            "chunking": source_manifest.get("chunking", {
                "library": "llama_index.core.node_parser.SentenceSplitter",
                "chunk_size_tokens": 512,
                "min_chunk_chars": "see triple_extractor.py default",
            }),
            "documents": documents,
            "excluded_files": source_manifest.get("excluded_files", []),
        }

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    documents = []
    hash_to_first = {}
    for pdf in pdfs:
        h = sha256_file(pdf)
        is_dup = h in hash_to_first
        if not is_dup:
            hash_to_first[h] = pdf.name
        documents.append({
            "name": pdf.name,
            "path": str(pdf.relative_to(config.PROJECT_ROOT)),
            "size_bytes": pdf.stat().st_size,
            "sha256": h,
            "duplicate_of": hash_to_first[h] if is_dup else None,
            "n_chunks": chunks_per_doc.get(pdf.name, 0),
            "n_triples_as_source": triples_per_doc.get(pdf.name, 0),
            "license_status": "TBD",  # auditoria manual pendente
            "license_audit": "see license_audit.md",
        })

    n_unique = len({d["sha256"] for d in documents})

    return {
        "version": DATASET_VERSION,
        "extraction_pipeline_version": EXTRACTION_PIPELINE_VERSION,
        "build_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_documents_total": len(documents),
        "n_documents_unique": n_unique,
        "n_documents_duplicate": len(documents) - n_unique,
        "chunking": {
            "library": "llama_index.core.node_parser.SentenceSplitter",
            "chunk_size_tokens": 512,
            "chunk_overlap_tokens": 200,
            "overlap_note": (
                "SentenceSplitter respects sentence boundaries; effective overlap varies "
                "per chunk. See cleaning_report.md (Layer 2) for distribution."
            ),
            "min_chunk_chars": "see triple_extractor.py default",
        },
        "documents": documents,
    }


# ═══════════════════════════════════════════════════════════════════
# Step 2: Ontology
# ═══════════════════════════════════════════════════════════════════

def build_ontology_json() -> dict:
    return {
        "version": "1.0",
        "dataset_version": DATASET_VERSION,
        "n_node_types": len(NODE_TYPES),
        "n_relation_types": len(RELATION_TYPES),
        "node_types": NODE_TYPES,
        "relation_types": RELATION_TYPES,
    }


def build_ontology_md() -> str:
    lines = [
        "# Legal KG Ontology",
        "",
        f"Dataset version: `{DATASET_VERSION}`. Ontology version: `1.0`.",
        "",
        f"This ontology defines **{len(NODE_TYPES)} node types** and "
        f"**{len(RELATION_TYPES)} relation types** organized in three semantic categories: "
        "**normative** (explicit textual references), **doctrinal** (knowledge structure), "
        "and **argumentative** (case-law evolution).",
        "",
        "Source of truth in code: `src/extraction/triple_extractor.py` "
        "(`VALID_NODE_TYPES`, `VALID_RELATION_TYPES`).",
        "",
        "## Node Types",
        "",
    ]

    for name, spec in NODE_TYPES.items():
        lines.append(f"### `{name}`")
        lines.append("")
        lines.append(spec["description"])
        lines.append("")
        lines.append(f"- **Examples**: {', '.join(repr(e) for e in spec['examples'])}")
        lines.append(f"- **Extraction source**: {', '.join(spec['extraction_source'])}")
        lines.append(f"- **Role in KG**: {spec['role']}")
        if spec.get("properties"):
            for prop, pmeta in spec["properties"].items():
                pdomain = pmeta.get("domain", pmeta.get("type", ""))
                lines.append(f"- **Property `{prop}`** ({pdomain}): {pmeta.get('source', '')}")
        if spec.get("future_work"):
            lines.append(f"- **Future work (deferred)**: {spec['future_work']}")
        lines.append("")

    lines.append("## Relation Types")
    lines.append("")

    by_category = defaultdict(list)
    for name, spec in RELATION_TYPES.items():
        by_category[spec["category"]].append((name, spec))

    category_titles = {
        "normative": "Normative — explicit textual references",
        "doctrinal": "Doctrinal — knowledge structure",
        "argumentative": "Argumentative — case-law evolution",
    }

    for cat in ("normative", "doctrinal", "argumentative"):
        lines.append(f"### {category_titles[cat]}")
        lines.append("")
        for name, spec in by_category[cat]:
            lines.append(f"#### `{name}`")
            lines.append("")
            lines.append(spec["description"])
            lines.append("")
            domain_str = ", ".join(f"`{t}`" for t in spec["domain"])
            range_str = ", ".join(f"`{t}`" for t in spec["range"])
            lines.append(f"- **Domain (subject)**: {domain_str}")
            lines.append(f"- **Range (object)**: {range_str}")
            lines.append(f"- **Default weight (Layer 3 retrieval)**: {spec['default_weight']:.2f}")
            ex = spec["examples"][0]
            lines.append(f"- **Example**: `{ex['subject']}` → `{ex['object']}`")
            lines.append(f"- **Extraction source**: {spec['extraction_source']}")
            if spec.get("inverse_of"):
                lines.append(f"- **Inverse of** (owl:inverseOf): `{spec['inverse_of']}`")
            if spec.get("symmetric"):
                lines.append("- **Symmetric** (owl:SymmetricProperty)")
            if spec.get("outcome_pair"):
                lines.append(f"- **Outcome pair** (mutually exclusive): `{spec['outcome_pair']}`")
            if spec.get("citation_type_values"):
                vals = " | ".join(spec["citation_type_values"])
                lines.append(f"- **`citation_type` attribute**: {vals}")
            if spec.get("note"):
                lines.append(f"- **Note**: {spec['note']}")
            lines.append("")

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════
# Step 3: Freeze Layer 1 raw artifacts
# ═══════════════════════════════════════════════════════════════════

def build_layer1_raw(
    chunks_file: Path, triples_file: Path, layer1_dir: Path,
) -> dict:
    """Copy chunks (full + meta) and raw_triples to layer1_raw/."""
    layer1_dir.mkdir(parents=True, exist_ok=True)

    # Sanitiza metadados para não vazar paths absolutos, file_size, datas locais
    SAFE_METADATA_FIELDS = {
        "page_label",
        "base_chunk_id",
        "chunk_id_strategy",
        "base_chunk_duplicate_index",
        "corpus_v2_source_folder",
        "corpus_v2_source_family",
        "corpus_v2_license_category",
        "corpus_v2_corpus_role",
        "corpus_v2_jurisdiction",
        "corpus_v2_historical",
    }  # campos portáveis a preservar

    def _sanitize_chunk(obj: dict, include_text: bool) -> dict:
        text = obj.get("text", "")
        raw_meta = obj.get("metadata", {})
        safe_meta = {k: v for k, v in raw_meta.items() if k in SAFE_METADATA_FIELDS}
        out = {
            "chunk_id": obj["chunk_id"],
            "doc_name": obj["doc_name"],
            "n_chars": len(text),
            "metadata": safe_meta,
        }
        if include_text:
            out["text"] = text
        return out

    # 3.1 chunks.jsonl (com text — modo reproducible_full, sanitizado)
    chunks_dst = layer1_dir / "chunks.jsonl"
    meta_dst = layer1_dir / "chunks_meta.jsonl"
    n_chunks = 0
    with chunks_file.open() as src, chunks_dst.open("w") as full_dst, \
         meta_dst.open("w") as meta_dst_f:
        for line in src:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            full_dst.write(json.dumps(_sanitize_chunk(obj, True), ensure_ascii=False) + "\n")
            meta_dst_f.write(json.dumps(_sanitize_chunk(obj, False), ensure_ascii=False) + "\n")
            n_chunks += 1

    # 3.3 raw_triples.jsonl
    triples_dst = layer1_dir / "raw_triples.jsonl"
    n_triples = 0
    with triples_file.open() as src, triples_dst.open("w") as dst:
        for line in src:
            line = line.rstrip()
            if not line:
                continue
            dst.write(line + "\n")
            n_triples += 1

    return {
        "n_chunks": n_chunks,
        "n_triples": n_triples,
        "files": {
            "chunks.jsonl": str(chunks_dst.relative_to(layer1_dir.parent)),
            "chunks_meta.jsonl": str(meta_dst.relative_to(layer1_dir.parent)),
            "raw_triples.jsonl": str(triples_dst.relative_to(layer1_dir.parent)),
        },
    }


# ═══════════════════════════════════════════════════════════════════
# Step 4: Aux files (license, dataset card)
# ═══════════════════════════════════════════════════════════════════

LICENSE_PLACEHOLDER = """\
# License — TBD pending audit

This dataset is currently in pre-release. The license of the source PDFs has
not yet been verified for redistribution.

The `public_kg_only` mode (KG, ontology, summaries, queries — without full
chunk text) consists of derived/abstractive content and metadata, generally
publishable under CC BY-SA 4.0 subject to final license audit (see
`license_audit.md`).

The `reproducible_full` mode (with full chunk text) is **not redistributed**
on Hugging Face Hub until per-document licenses are verified.

For permission requests, contact: [TBD]
"""

LICENSE_AUDIT_TEMPLATE = """\
# License Audit — Source PDFs

This file tracks the copyright and redistribution status of each source PDF
in the corpus. **Status must be resolved before public release.**

## Status legend

- `public_domain`: out of copyright; freely redistributable.
- `cc_compatible`: published under CC license compatible with redistribution.
- `fair_use_only`: copyrighted but short citations allowed under fair-use academic norms.
- `permission_pending`: copyrighted; permission requested from publisher.
- `permission_denied`: cannot redistribute full text.
- `unknown`: not yet investigated.

## Per-document audit

| File | Size (bytes) | SHA256 (first 16) | Title (TBD) | Author (TBD) | Year (TBD) | Publisher (TBD) | Status |
|------|--------------|-------------------|-------------|--------------|------------|-----------------|--------|
{rows}

## Action plan

For each document with `status != public_domain` and `status != cc_compatible`,
take one of:

1. **Identify duplicates** (already detected via SHA256 — see `corpus_manifest.json`).
   Duplicates inherit license status from the original.
2. **Request permission** from publisher (template letter in `license_audit/template_request.md` — TODO).
3. **Document substitution** with a public-domain alternative source (preferred for reproducibility).
4. **Restrict full-text mode** to local-only distribution if no resolution is possible.

## Auditor signoff

| Auditor | Date | Notes |
|---------|------|-------|
| _pending_ | _pending_ | Initial audit not yet completed. |
"""


def build_license_audit_skeleton(documents: list) -> str:
    rows = []
    seen_hash = set()
    for d in documents:
        # show only unique files (skip dupes for clarity)
        if d["sha256"] in seen_hash:
            continue
        seen_hash.add(d["sha256"])
        rows.append(
            f"| `{d['name']}` | {d['size_bytes']} | "
            f"`{d['sha256'][:16]}` | TBD | TBD | TBD | TBD | `unknown` |"
        )
    return LICENSE_AUDIT_TEMPLATE.format(rows="\n".join(rows))


def build_dataset_card_skeleton(manifest: dict, layer1_stats: dict) -> str:
    """Hugging Face dataset card skeleton (README.md) with YAML frontmatter."""
    n_uniq = manifest["n_documents_unique"]
    n_total = manifest["n_documents_total"]
    n_dup = manifest["n_documents_duplicate"]

    return f"""---
license: cc-by-sa-4.0
language:
  - en
task_categories:
  - question-answering
  - text-retrieval
size_categories:
  - 10K<n<100K
tags:
  - legal
  - knowledge-graph
  - graphrag
  - rag
  - benchmark
  - constitutional-law
  - legal-nlp
pretty_name: Legal KG Benchmark
configs:
  - config_name: chunks_meta
    data_files:
      - split: train
        path: layer1_raw/chunks_meta.jsonl
  - config_name: raw_triples
    data_files:
      - split: train
        path: layer1_raw/raw_triples.jsonl
  - config_name: clean_triples
    data_files:
      - split: train
        path: layer2_clean/clean_triples.jsonl
  - config_name: entity_aliases
    data_files:
      - split: train
        path: layer2_clean/entity_aliases.jsonl
  - config_name: nodes_enriched
    data_files:
      - split: train
        path: layer3_enriched/nodes_enriched.jsonl
  - config_name: edges_enriched
    data_files:
      - split: train
        path: layer3_enriched/edges_enriched.jsonl
  - config_name: entity_to_chunks
    data_files:
      - split: train
        path: layer3_enriched/entity_to_chunks.jsonl
  - config_name: chunk_mentions
    data_files:
      - split: train
        path: layer3_enriched/chunk_mentions.jsonl
  - config_name: evidence
    data_files:
      - split: train
        path: layer3_enriched/evidence.jsonl
  - config_name: recovered_entities
    data_files:
      - split: train
        path: layer3_enriched/recovered_entities.jsonl
  - config_name: leiden_communities
    data_files:
      - split: train
        path: layer4_graphrag/leiden_communities.jsonl
  - config_name: community_memberships
    data_files:
      - split: train
        path: layer4_graphrag/community_memberships.jsonl
  - config_name: community_edges
    data_files:
      - split: train
        path: layer4_graphrag/community_edges.jsonl
  - config_name: community_reports
    data_files:
      - split: train
        path: layer4_graphrag/community_reports.jsonl
  - config_name: local_queries
    data_files:
      - split: dev
        path: layer5_benchmarks/splits/local/dev_queries.jsonl
      - split: test
        path: layer5_benchmarks/splits/local/test_queries.jsonl
  - config_name: multi_hop_queries
    data_files:
      - split: dev
        path: layer5_benchmarks/splits/multi_hop/dev_queries.jsonl
      - split: test
        path: layer5_benchmarks/splits/multi_hop/test_queries.jsonl
  - config_name: global_queries
    data_files:
      - split: dev
        path: layer5_benchmarks/splits/global/dev_queries.jsonl
      - split: test
        path: layer5_benchmarks/splits/global/test_queries.jsonl
---

# Legal KG Benchmark — `{DATASET_VERSION}`

A knowledge graph and benchmark dataset for legal text retrieval, GraphRAG
evaluation, and graph neural networks over legal corpora.

## Dataset Description

**Source**: {n_uniq} unique source PDFs ({n_total} files including {n_dup}
duplicates) covering constitutional law, contracts, criminal law, and
European Union law.

**Size**: {layer1_stats["n_chunks"]:,} chunks · {layer1_stats["n_triples"]:,}
triples · 13 node types · 21 relation types.

**Layered structure** (see [04_kg_dataset_publication_plan.md](https://github.com/.../docs/04_kg_dataset_publication_plan.md)):

- **Layer 1 — Raw**: chunks + raw_triples + ontology + corpus manifest.
- **Layer 2 — Clean** *(coming)*: normalized triples + entity aliases.
- **Layer 3 — Enriched** *(coming)*: descriptions + entity-only graph.
- **Layer 4 — GraphRAG Index** *(coming)*: Leiden communities + summaries.
- **Layer 5 — Benchmarks** *(coming)*: local + multi-hop + global queries.

This release contains **Layer 1 only**. Subsequent layers will be added in
follow-up releases.

## Dataset Structure

```
{DATASET_VERSION}/
├── corpus_manifest.json      # SHA256 + per-doc statistics
├── checksums.json            # SHA256 of all artifacts
├── ontology.json             # machine-readable ontology
├── ontology.md               # human-readable ontology
├── dataset_card.md           # this file (extended)
├── LICENSE
├── license_audit.md          # per-PDF copyright status
└── layer1_raw/
    ├── chunks.jsonl          # full text (reproducible_full mode only)
    ├── chunks_meta.jsonl     # without text (public_kg_only mode)
    └── raw_triples.jsonl     # extracted triples
```

### Release modes

- **`public_kg_only`**: KG, ontology, summaries, query benchmarks **without
  full chunk text**. Always publishable on Hugging Face Hub.
- **`reproducible_full`**: includes `chunks.jsonl` with full text. Released
  only if all source PDFs have compatible licenses (see `license_audit.md`).

## Dataset Creation

### Source PDFs

{n_uniq} unique legal textbooks/treatises. Per-document SHA256 and license
status in `corpus_manifest.json` and `license_audit.md`.

### Chunking

- Library: `llama_index.core.node_parser.SentenceSplitter`.
- `chunk_size = 512` tokens (matches LQ-RAG baseline, Wahidur et al. 2025).
- `chunk_overlap = 200` tokens (LlamaIndex default).
- Sentence-aligned: effective overlap varies per chunk (distribution reported
  in Layer 2 cleaning_report.md).

### Extraction Pipeline

Hybrid pipeline (see `docs/01_extraction_pipeline.md`):

1. Deterministic pre-extraction: `eyecite` (US case citations), regex (EU cases,
   statutes), curated court list (39 variants → 14 canonical).
2. LLM extraction (post-deterministic): doctrinal entities and relationships.
3. Validation: triples filtered for ontology compliance.

Extraction model: `gpt-4o-mini` (single-pass, no self-reflection in v1).

## Considerations for Using the Data

### Limitations

- **Single-pass extraction**: no self-reflection/gleanings (paper §A.2). Layer 3.4
  partially mitigates via orphan recovery on selected chunks.
- **Single-language (English)**.
- **Domain**: primarily constitutional law, with some contract and criminal law.
- **Duplicate PDFs**: 4 pairs of duplicates detected via SHA256
  (see `corpus_manifest.json` field `duplicate_of`). Deduplication happens
  in Layer 2 (cleaning).
- **No human validation in v1** of triples. Validation is planned for Layer 5
  (community summaries) and is roadmapped (v2) for triples.

### Biases

- Predominantly US/EU legal jurisprudence — limited applicability to civil law
  jurisdictions outside EU.
- Coverage skewed toward constitutional and equal-protection topics.

## Citation

```bibtex
@misc{{legal_kg_v1,
  title = {{Legal KG Benchmark v1}},
  author = {{[author TBD]}},
  year = {{2026}},
  url = {{https://huggingface.co/datasets/[org]/legal_kg_v1}},
  note = {{See dataset_card.md for full details.}}
}}
```

## Contact

[TBD]
"""


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    global DATASET_VERSION, EXTRACTION_PIPELINE_VERSION

    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir",
                        default=None)
    parser.add_argument("--dataset-version", default=DATASET_VERSION)
    parser.add_argument("--extraction-pipeline-version", default=EXTRACTION_PIPELINE_VERSION)
    parser.add_argument("--pdf-dir", default=str(config.DATA_DIR))
    parser.add_argument("--chunks-file", default=str(config.TRIPLES_DIR / "chunks.jsonl"))
    parser.add_argument("--triples-file", default=str(config.TRIPLES_DIR / "triples.jsonl"))
    parser.add_argument("--corpus-manifest-file", default=None,
                        help="Optional frozen corpus manifest, e.g. data/corpus_new/corpus_manifest_v2.json")
    args = parser.parse_args()

    DATASET_VERSION = args.dataset_version
    EXTRACTION_PIPELINE_VERSION = args.extraction_pipeline_version

    release = Path(args.release_dir) if args.release_dir else (
        config.PROJECT_ROOT / "data" / "releases" / DATASET_VERSION
    )
    release.mkdir(parents=True, exist_ok=True)
    layer1 = release / "layer1_raw"
    layer1.mkdir(parents=True, exist_ok=True)

    print(f"=== Building Layer 1 → {release} ===\n")

    # Step 1: corpus_manifest.json
    print("[1/5] Computing corpus manifest with SHA256...")
    manifest = build_corpus_manifest(
        Path(args.pdf_dir),
        Path(args.chunks_file),
        Path(args.triples_file),
        Path(args.corpus_manifest_file) if args.corpus_manifest_file else None,
    )
    write_json(release / "corpus_manifest.json", manifest)
    doc_label = "documents" if args.corpus_manifest_file else "PDFs"
    print(f"      {manifest['n_documents_total']} {doc_label} "
          f"({manifest['n_documents_unique']} unique, "
          f"{manifest['n_documents_duplicate']} duplicates)")

    # Step 2: ontology
    print("[2/5] Building ontology (json + md)...")
    write_json(release / "ontology.json", build_ontology_json())
    (release / "ontology.md").write_text(build_ontology_md())
    print(f"      {len(NODE_TYPES)} node types, {len(RELATION_TYPES)} relation types")

    # Step 3: freeze layer1_raw
    print("[3/5] Freezing chunks + raw_triples...")
    layer1_stats = build_layer1_raw(
        Path(args.chunks_file), Path(args.triples_file), layer1,
    )
    print(f"      {layer1_stats['n_chunks']:,} chunks → "
          f"chunks.jsonl + chunks_meta.jsonl")
    print(f"      {layer1_stats['n_triples']:,} triples → raw_triples.jsonl")

    # Step 4: license + dataset card skeletons
    print("[4/5] Writing LICENSE, license_audit.md, dataset_card.md...")
    (release / "LICENSE").write_text(LICENSE_PLACEHOLDER)
    (release / "license_audit.md").write_text(
        build_license_audit_skeleton(manifest["documents"])
    )
    card_md = build_dataset_card_skeleton(manifest, layer1_stats)
    (release / "README.md").write_text(card_md)
    (release / "dataset_card.md").write_text(card_md)

    # Step 5: checksums (last — covers everything we just wrote)
    print("[5/5] Computing checksums of all release artifacts...")
    checksums = {
        "version": DATASET_VERSION,
        "build_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "files": {},
    }
    for path in sorted(release.rglob("*")):
        if path.is_file() and path.name != "checksums.json":
            rel = str(path.relative_to(release))
            checksums["files"][rel] = {
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
    write_json(release / "checksums.json", checksums)
    print(f"      {len(checksums['files'])} files registered")

    print(f"\nLayer 1 build complete: {release}")
    print("Next steps:")
    print("  - Manual: complete license_audit.md (publisher, year, license per PDF)")
    print("  - Next: build_layer2.py (cleaning + aliases)")


if __name__ == "__main__":
    main()
