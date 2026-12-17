#!/usr/bin/env python3
"""Second-pass semantic extraction for orphan and anchor-only chunks.

This pass is deliberately different from the primary hybrid extractor:

- it does not extract CITES, REFERENCES_STATUTE, or DECIDED_BY;
- it focuses on doctrinal/semantic relations;
- it requires short textual evidence;
- it validates Case/Statute/Court names against deterministic pre-extraction.

The output is intended for smoke tests and manual validation before any full
dataset merge.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.extraction.entity_preextractor import format_entities_for_prompt, preextract_entities
from src.extraction.triple_extractor import (
    QuotaExceededError,
    Triple,
    _attach_source_context,
    _chunk_source_context,
    _deduplicate_triples,
    _is_quota_error,
    parse_llm_response,
)
from src.rag.llm_client import get_llm


SEMANTIC_RELATIONS = {
    "DEFINES",
    "HAS_ELEMENT",
    "HAS_EXCEPTION",
    "APPLIES_WHEN",
    "CONTRASTS_WITH",
    "INTERPRETS",
    "TRIGGERS_STANDARD",
    "ESTABLISHED_BY",
    "ESTABLISHES_STANDARD",
    "APPLIED_IN",
    "SURVIVES_STANDARD",
    "FAILS_STANDARD",
    "HAS_RATIO",
    "RELYING_ON",
    "OVERRULED_BY",
    "DISTINGUISHED_FROM",
    "CONFLICTS_WITH",
    "MODIFIED_BY",
    "ABROGATED_BY",
}

STRUCTURAL_TYPES = {"Case", "Statute", "Court"}
VAGUE_ENTITY_MARKERS = {
    "argument",
    "arguments",
    "view",
    "views",
    "position",
    "claim",
    "claims",
    "facts of this case",
    "lawfulness",
    "defendant's acts",
    "defendant’s acts",
    "plaintiff's acts",
    "plaintiff’s acts",
    "petitioners",
    "respondents",
    "majority",
    "dissent",
}
ROLE_ENTITY_NAMES = {
    "accused",
    "appellant",
    "appellee",
    "buyer",
    "carrier",
    "defendant",
    "judge",
    "justice",
    "landlord",
    "passenger",
    "petitioner",
    "plaintiff",
    "prisoner",
    "railroad company",
    "rebbe",
    "respondent",
    "seller",
    "tenant",
    "unwitting purchaser",
    "defendants",
    "plaintiffs",
    "judges",
    "justices",
    "landlords",
    "tenants",
    "passengers",
    "textualists",
}
LOCAL_FACT_ENTITY_NAMES = {
    "broader sense",
    "chicken",
    "damage formula",
    "defendant's conviction",
    "defendant’s conviction",
    "delivering stewing chicken in 2½ -3 lbs. size",
    "domestic violence",
    "executive or the legislature",
    "federalism concerns",
    "friendship",
    "judiciary",
    "jury's verdict",
    "jury’s verdict",
    "law of contracts",
    "legal rule",
    "market prices",
    "official action",
    "parties to a contract",
    "penalty clause",
    "rebbe's proffer statements",
    "rebbe’s proffer statements",
    "recusal",
    "relitigation of claims",
    "reconstructions",
    "rules on protection of personal data",
    "seiler's drawings",
    "seiler’s drawings",
    "unconstitutional source",
    "unlawful search",
    "valid, pre-existing, and untainted arrest warrant",
    "written translation",
    "case submitted to jury",
    "case-by-case application",
    "contractor who completes performance without receiving payment",
    "creation of the work",
    "definition of 'interpreter'",
    "definition of \"interpreter\"",
    "goetz and scott",
    "innocent wronged party",
    "lake river",
    "legaldoctrine",
    "relation subsists",
}
GENERIC_UNSCOPED_STRUCTURAL_NAMES = {
    "article 9",
    "article 10",
    "california law",
    "rule 1004(c)",
    "rule 1004(d)",
    "section 5(3)",
}
NON_REUSABLE_TYPES = {"DocChunk"}

RELATION_SUBJECT_TYPE_ALLOWLIST = {
    "APPLIES_WHEN": {
        "LegalDoctrine",
        "LegalTest",
        "LegalPrinciple",
        "LegalException",
        "StandardOfReview",
    },
    "HAS_EXCEPTION": {
        "LegalDoctrine",
        "LegalTest",
        "LegalPrinciple",
        "LegalException",
        "StandardOfReview",
        "Statute",
    },
    "HAS_ELEMENT": {
        "LegalDoctrine",
        "LegalTest",
        "LegalPrinciple",
        "LegalException",
        "LegalConcept",
        "StandardOfReview",
        "Statute",
    },
    "SURVIVES_STANDARD": {"Case"},
    "FAILS_STANDARD": {"Case"},
    "HAS_RATIO": {"Case"},
    "ESTABLISHED_BY": {
        "LegalDoctrine",
        "LegalPrinciple",
        "LegalRight",
        "LegalTest",
        "StandardOfReview",
        "SuspectClassification",
    },
    "APPLIED_IN": {
        "LegalDoctrine",
        "LegalPrinciple",
        "LegalTest",
        "StandardOfReview",
        "LegalException",
    },
    "INTERPRETS": {"Case"},
}

RELATION_OBJECT_TYPE_ALLOWLIST = {
    "ESTABLISHED_BY": {"Case"},
    "APPLIED_IN": {"Case"},
    "INTERPRETS": {"Statute"},
    "SURVIVES_STANDARD": {"StandardOfReview"},
    "FAILS_STANDARD": {"StandardOfReview"},
    "HAS_RATIO": {"RatioDecidendi"},
}

DOCTRINES_THAT_ARE_EXCEPTIONS = {
    "attenuation doctrine",
    "independent source",
    "independent source doctrine",
    "inevitable discovery",
    "inevitable discovery doctrine",
}
NON_EXCEPTION_OBJECTS = {
    "causal relationship",
    "intervening circumstance",
    "plea discussions",
    "unconstitutional source",
    "unlawful search",
}
PURPOSE_EVIDENCE_MARKERS = {
    "aim",
    "goal",
    "in order to",
    "interest served",
    "purpose",
    "serve",
    "serves",
    "to promote",
}
SCHOLARLY_ATTRIBUTION_MARKERS = {
    "argue",
    "argued",
    "professor",
    "professors",
    "scholar",
    "scholars",
    "suggest",
    "suggested",
}


SEMANTIC_RESCUE_PROMPT = """You are extracting SECOND-PASS semantic legal-knowledge triples.

The primary extractor already captured citation/statute anchors. Your task is
to recover only substantive doctrinal or argumentative relations that are
explicitly supported by the passage.

## PRE-IDENTIFIED STRUCTURAL ENTITIES

Use these exact Case, Statute, and Court names if you need structural entities.
Do not invent new Case, Statute, or Court names.

{pre_extracted_entities}

## ALLOWED RELATIONS

Doctrinal:
- DEFINES: a passage or concept defines/explains a legal concept
- HAS_ELEMENT: a test/doctrine has a required element or prong
- HAS_EXCEPTION: a rule/doctrine has a recognized exception
- APPLIES_WHEN: a rule/test/doctrine applies under a condition
- CONTRASTS_WITH: two legal concepts are contrasted
- INTERPRETS: a case interprets a statute/provision
- TRIGGERS_STANDARD: a right/classification triggers a standard of review

Argumentative:
- ESTABLISHED_BY: a principle/doctrine was established by a case
- ESTABLISHES_STANDARD: a case creates a test/standard
- APPLIED_IN: a doctrine/principle/test was applied in a case
- SURVIVES_STANDARD: a case upholds the challenged law/action under a standard (passes scrutiny)
- FAILS_STANDARD: a case strikes down the challenged law/action under a standard (fails scrutiny)
- HAS_RATIO: a case → its RatioDecidendi (the holding rule it actually decided, not dicta)
- RELYING_ON: a case explicitly applies the HOLDING of another case to its own facts
- OVERRULED_BY, DISTINGUISHED_FROM, CONFLICTS_WITH, MODIFIED_BY, ABROGATED_BY

## FORBIDDEN RELATIONS

Do NOT output CITES, REFERENCES_STATUTE, or DECIDED_BY.
Do NOT output IS_TYPE_OF in this generic rescue pass; taxonomy requires a
separate targeted extractor.
Do NOT output a triple merely because a case/statute is listed or cited.
Do NOT summarize bibliographic lists, table of contents, navigation, footers, or pure citation strings.

## ENTITY TYPES

Case, Statute, Court, LegalPrinciple, LegalTest, LegalDoctrine, LegalElement,
LegalException, LegalRight, LegalConcept, StandardOfReview,
SuspectClassification, RatioDecidendi, DocChunk.

Do not output DocChunk triples in this second pass.

## QUALITY RULES

- Return at most 5 triples.
- Each triple must have direct evidence from the passage, max 18 words.
- Prefer precision over coverage. If unsure, return [].
- Subjects and objects must be reusable legal entities, not one-off prose phrases.
- Do not use procedural roles or local parties as standalone entities: plaintiff,
  defendant, judge, tenant, landlord, carrier, railroad company, prisoner,
  petitioner, respondent, appellant, appellee, accused, buyer, seller.
- Do not use case-local facts or objects as reusable legal concepts: drawings,
  chickens, damage formulas in a specific contract, proffer statements, jury
  verdicts, market prices, friendship, official action, or similar facts.
- Do not use named parties, litigants, scholars, or examples as doctrine names.
- Do not output self-loops, even if the two sides have different proposed types.
- Scope legal instruments precisely. Avoid bare names like "article 9",
  "article 10", "section 5(3)", "rule 1004(c)", or "California law" unless the
  governing instrument is explicit in the entity name.
- Do not create entities whose main noun is "argument", "view", "position",
  "claim", "facts of this case", "lawfulness", or a party's factual conduct.
- Do not turn quoted disagreement, advocacy, or rhetorical criticism into doctrine.
- DEFINES requires definitional/explanatory language.
- HAS_ELEMENT requires an actual element/prong/factor/component of a legal test,
  doctrine, rule, or standard.
- HAS_EXCEPTION requires a named exception to a rule, not merely a factual
  limitation or statement that conduct is lawful/unlawful.
- APPLIES_WHEN requires an explicit legal condition for application.
- Do not use APPLIES_WHEN with a Statute subject. Statutes, constitutional
  provisions, and treaty articles are not triggered by conditions in this KG.
- Do not use DEFINES between a right and a statute/article. Human-rights or
  constitutional provisions establish or anchor rights, but that relation is not
  supported in this rescue pass.
- Do not use HAS_ELEMENT for purposes, interests, policy goals, or values served
  by a rule.
- Do not use HAS_EXCEPTION when the subject is itself an exception, such as
  attenuation doctrine, independent source, or inevitable discovery.
- RELYING_ON is only for dependence on legal authority or precedent, not a party
  relying on an argument.
- ESTABLISHED_BY direction is doctrine/principle -> Case.
- APPLIED_IN direction is doctrine/principle/test -> Case.
- INTERPRETS direction is Case -> Statute.
- A case normally INTERPRETS or APPLIES a rule; a case rarely HAS_EXCEPTION.
- If the passage only contains headings, menu/navigation text, tables of cases,
  or bare citation lists, return [].

## OUTPUT FORMAT

Return ONLY a JSON array. Each object:
{{"subject": "name", "subject_type": "Type", "relation": "RELATION", "object": "name", "object_type": "Type", "evidence": "short quote"}}

## PASSAGE

{text}

## TRIPLES
"""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def structural_name_set(pre_entities) -> set[tuple[str, str]]:
    return {
        (entity.entity_type, canonical_entity_name(entity.name))
        for entity in pre_entities
        if entity.entity_type in STRUCTURAL_TYPES
    }


def canonical_entity_name(value: str) -> str:
    return " ".join(value.lower().replace("’", "'").split())


def has_possessive_local_marker(value: str) -> bool:
    normalized = canonical_entity_name(value)
    return any(
        marker in normalized
        for marker in (
            "'s argument",
            "'s acts",
            "'s conduct",
            "'s conviction",
            "'s drawings",
            "'s proffer",
            "'s verdict",
        )
    )


def evidence_contains_any(evidence: str, markers: set[str]) -> bool:
    normalized = canonical_entity_name(evidence)
    return any(marker in normalized for marker in markers)


def is_valid_semantic_rescue_triple(triple: Triple, pre_names: set[tuple[str, str]]) -> bool:
    if triple.relation not in SEMANTIC_RELATIONS:
        return False
    if triple.subject_type in NON_REUSABLE_TYPES or triple.object_type in NON_REUSABLE_TYPES:
        return False

    subject_norm = canonical_entity_name(triple.subject)
    object_norm = canonical_entity_name(triple.object)
    if subject_norm == object_norm:
        return False

    allowed_subject_types = RELATION_SUBJECT_TYPE_ALLOWLIST.get(triple.relation)
    if allowed_subject_types and triple.subject_type not in allowed_subject_types:
        return False
    allowed_object_types = RELATION_OBJECT_TYPE_ALLOWLIST.get(triple.relation)
    if allowed_object_types and triple.object_type not in allowed_object_types:
        return False

    for value in (triple.subject, triple.object):
        normalized_value = canonical_entity_name(value)
        if normalized_value in VAGUE_ENTITY_MARKERS:
            return False
        if normalized_value in ROLE_ENTITY_NAMES:
            return False
        if normalized_value in LOCAL_FACT_ENTITY_NAMES:
            return False
        if normalized_value in GENERIC_UNSCOPED_STRUCTURAL_NAMES:
            return False
        if has_possessive_local_marker(normalized_value):
            return False
        if normalized_value.startswith(("this ", "that ", "these ", "those ")):
            return False
        if normalized_value.startswith(("mr. ", "mrs. ", "ms. ", "professor ")):
            return False
        if " who " in normalized_value:
            return False

    if triple.relation == "IS_TYPE_OF" and (
        "clause" in subject_norm and "agreement" in object_norm
    ):
        return False
    if triple.relation == "IS_TYPE_OF" and (
        triple.subject_type == "Statute" or triple.object_type == "Statute"
    ):
        return False
    if triple.relation == "DEFINES" and triple.subject_type == "Case":
        return False
    if triple.relation == "DEFINES" and (
        triple.subject_type == "Statute" or triple.object_type == "Statute"
    ):
        return False
    if triple.relation == "APPLIES_WHEN" and triple.subject_type == "Statute":
        return False
    if triple.relation == "HAS_ELEMENT" and evidence_contains_any(
        triple.evidence, PURPOSE_EVIDENCE_MARKERS
    ):
        return False
    if triple.relation in {"HAS_ELEMENT", "DEFINES"} and "duty" in subject_norm and "duty" in object_norm:
        return False
    if triple.relation in {"DEFINES", "HAS_ELEMENT", "APPLIES_WHEN"} and evidence_contains_any(
        triple.evidence, SCHOLARLY_ATTRIBUTION_MARKERS
    ):
        return False
    if triple.relation == "HAS_EXCEPTION" and (
        subject_norm in DOCTRINES_THAT_ARE_EXCEPTIONS
        or object_norm in NON_EXCEPTION_OBJECTS
    ):
        return False

    if triple.relation == "RELYING_ON" and (
        subject_norm in ROLE_ENTITY_NAMES or triple.subject_type in {"LegalRight", "LegalElement"}
    ):
        return False

    for name, node_type in (
        (triple.subject, triple.subject_type),
        (triple.object, triple.object_type),
    ):
        if node_type not in STRUCTURAL_TYPES:
            continue
        normalized = canonical_entity_name(name)
        if (node_type, normalized) not in pre_names:
            return False
    if not triple.evidence.strip():
        return False
    return True


def extract_chunk(chunk: dict[str, Any], llm_client, max_retries: int) -> tuple[list[Triple], float, str]:
    pre_entities = preextract_entities(chunk["text"])
    pre_prompt = format_entities_for_prompt(pre_entities)
    pre_names = structural_name_set(pre_entities)
    prompt = SEMANTIC_RESCUE_PROMPT.format(
        pre_extracted_entities=pre_prompt,
        text=chunk["text"],
    )

    response = None
    error = ""
    t_start = time.time()
    for attempt in range(max_retries):
        try:
            response = llm_client.generate(prompt, max_tokens=1200)
            error = ""
            break
        except Exception as exc:  # noqa: BLE001
            if _is_quota_error(exc):
                raise QuotaExceededError(str(exc)) from exc
            error = str(exc)
            if attempt < max_retries - 1:
                time.sleep(1)

    elapsed = time.time() - t_start
    if response is None:
        return [], elapsed, error

    try:
        triples = parse_llm_response(response, chunk["chunk_id"], chunk["doc_name"])
        triples = [
            triple for triple in triples
            if is_valid_semantic_rescue_triple(triple, pre_names)
        ]
        _attach_source_context(triples, _chunk_source_context(chunk))
        for triple in triples:
            triple.confidence = min(triple.confidence, 0.85)
        triples = _deduplicate_triples(triples)
        return triples, elapsed, ""
    except Exception as exc:  # noqa: BLE001
        return [], elapsed, repr(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunks-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--llm-backend", default="openai")
    parser.add_argument("--llm-model", default="gpt-4o-mini")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--max-retries", type=int, default=2)
    args = parser.parse_args()

    chunks = load_jsonl(args.chunks_file)
    if args.skip:
        chunks = chunks[args.skip:]
    if args.limit:
        chunks = chunks[:args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "chunks.jsonl", chunks)

    llm_kwargs = {}
    if args.llm_backend == "openai":
        llm_kwargs["model"] = args.llm_model
    elif args.llm_backend in ("api", "anthropic"):
        llm_kwargs["model"] = args.llm_model
    llm_client = get_llm(args.llm_backend, **llm_kwargs)

    all_triples: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    stopped_due_to_quota = False

    for index, chunk in enumerate(chunks, start=1):
        print(f"[{index}/{len(chunks)}] {chunk['doc_name']} — {chunk['chunk_id']}")
        try:
            triples, elapsed, error = extract_chunk(chunk, llm_client, args.max_retries)
        except QuotaExceededError as exc:
            print(f"[quota] stopping after {index - 1} chunks: {exc}")
            stopped_due_to_quota = True
            break

        rows = []
        for triple in triples:
            row = asdict(triple)
            row["extraction_pass"] = "semantic_rescue"
            row["semantic_rescue_candidate_type"] = chunk.get("candidate_type", "")
            row["semantic_rescue_existing_relations"] = (
                chunk.get("semantic_rescue", {}).get("existing_relations", {})
            )
            rows.append(row)
        all_triples.extend(rows)

        results.append({
            "chunk_id": chunk["chunk_id"],
            "source_doc": chunk["doc_name"],
            "candidate_type": chunk.get("candidate_type", ""),
            "num_triples": len(rows),
            "extraction_time": round(elapsed, 3),
            "error": error,
            "triple_summaries": [
                f"{r['subject_type']}:{r['subject']} --{r['relation']}--> "
                f"{r['object_type']}:{r['object']}"
                for r in rows
            ],
        })
        print(f"  -> {len(rows)} semantic triples")

        if index % 20 == 0:
            write_jsonl(args.output_dir / "semantic_rescue_triples.jsonl", all_triples)
            write_jsonl(args.output_dir / "extraction_results.jsonl", results)
            print(f"  [checkpoint] {len(all_triples)} triples saved")

    write_jsonl(args.output_dir / "semantic_rescue_triples.jsonl", all_triples)
    write_jsonl(args.output_dir / "extraction_results.jsonl", results)

    rel_dist = Counter(row["relation"] for row in all_triples)
    by_candidate = Counter(result["candidate_type"] for result in results)
    covered_by_candidate = Counter(
        result["candidate_type"] for result in results if result["num_triples"] > 0
    )
    triples_by_candidate = Counter()
    for row in all_triples:
        triples_by_candidate[row.get("semantic_rescue_candidate_type", "")] += 1

    stats = {
        "chunks_target": len(chunks),
        "chunks_processed": len(results),
        "chunks_with_triples": sum(1 for result in results if result["num_triples"] > 0),
        "chunks_with_errors": sum(1 for result in results if result["error"]),
        "total_semantic_triples": len(all_triples),
        "avg_semantic_triples_per_chunk": round(len(all_triples) / max(len(results), 1), 3),
        "relation_distribution": dict(rel_dist.most_common()),
        "chunks_by_candidate_type": dict(by_candidate),
        "covered_chunks_by_candidate_type": dict(covered_by_candidate),
        "triples_by_candidate_type": dict(triples_by_candidate),
        "stopped_due_to_quota": stopped_due_to_quota,
        "model": args.llm_model,
        "backend": args.llm_backend,
        "chunks_file": str(args.chunks_file),
    }
    (args.output_dir / "semantic_rescue_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\nSemantic rescue stats")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
