"""Build Layer 5 benchmarks for the v2 legal KG release.

Layer 5 is intentionally modular:

  local       - gold-anchored single-hop queries from Layer 2 triples.
  local_hard  - harder gold-anchored local queries from the same triple pool.
  local_hard_delexicalized
              - hard local queries with the gold answer entity hidden.
  multi_hop   - 2-hop graph queries from connected Layer 2 triples.
  global      - sensemaking queries from Layer 4 community reports.
  splits      - deterministic dev/test splits.
  protocol    - evaluation protocol markdown.

For the v2 dataset paper, the expected first pass is:

  uv run python scripts/build_layer5_v2.py \
      --release-dir data/releases/legal_kg_v2_phase1 \
      --dataset-version legal_kg_v2_phase1 \
      --only local \
      --local-target 20 \
      --generation-mode llm \
      --model gpt-4o-mini

Inspect the 20 queries manually, then rerun with --local-target 200.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

SPLIT_SEED = 42

LOCAL_RELATION_ORDER = [
    "HAS_ELEMENT",
    "HAS_EXCEPTION",
    "APPLIES_WHEN",
    "INTERPRETS",
    "DEFINES",
    "ESTABLISHED_BY",
    "ESTABLISHES_STANDARD",
    "APPLIED_IN",
    "RELYING_ON",
    "OVERRULED_BY",
    "DISTINGUISHED_FROM",
    "MODIFIED_BY",
    "CONFLICTS_WITH",
    "CONTRASTS_WITH",
    "SURVIVES_STANDARD",
    "FAILS_STANDARD",
    "TRIGGERS_STANDARD",
    "HAS_RATIO",
    "IS_TYPE_OF",
    "DECIDED_BY",
    "REFERENCES_STATUTE",
    "CITES",
]

COMPATIBLE_PATHS = [
    ("ESTABLISHED_BY", "APPLIED_IN"),
    ("ESTABLISHED_BY", "ESTABLISHES_STANDARD"),
    ("OVERRULED_BY", "ESTABLISHES_STANDARD"),
    ("CITES", "ESTABLISHES_STANDARD"),
    ("HAS_ELEMENT", "DEFINES"),
    ("APPLIES_WHEN", "TRIGGERS_STANDARD"),
    ("INTERPRETS", "DEFINES"),
    ("DECIDED_BY", "INTERPRETS"),
    ("RELYING_ON", "ESTABLISHES_STANDARD"),
    ("DEFINES", "HAS_ELEMENT"),
    ("DEFINES", "HAS_EXCEPTION"),
    ("HAS_ELEMENT", "APPLIED_IN"),
    ("CONFLICTS_WITH", "DEFINES"),
    ("MODIFIED_BY", "ESTABLISHES_STANDARD"),
    ("DISTINGUISHED_FROM", "DEFINES"),
]

LOCAL_QUERY_PROMPT = """You are creating one local legal retrieval benchmark query.

The query must be answerable using the evidence excerpt below. It should ask a
substantive legal research question, not a metadata lookup.

Rules:
1. Write exactly one natural English question ending with "?".
2. Do not mention "chunk", "triple", "excerpt", "source material", or "corpus".
3. Mention the target legal entity naturally, so entity-based retrievers can seed on it.
4. The question should require retrieving the supporting passage, not just naming the entity.
5. Keep it under 35 words.

Triple:
- Subject: {subject} ({subject_type})
- Relation: {relation}
- Target entity: {object} ({object_type})

Evidence strings:
{evidences}

Supporting excerpt:
{excerpt}

Return JSON only:
{{"query": "...", "answer_hint": "one short phrase describing the expected answer"}}
"""

LOCAL_HARD_QUERY_PROMPT = """You are creating one difficult local legal retrieval benchmark query.

The query must still be answerable using the evidence excerpt below, but it
should be harder than a direct lookup. It should require a short explanation of
the legal function, interpretive consequence, doctrinal relationship, condition,
or procedural significance of the target authority.

Rules:
1. Write exactly one natural English question ending with "?".
2. Do not mention "chunk", "triple", "excerpt", "source material", or "corpus".
3. Mention the target legal entity naturally, so entity-based retrievers can seed on it.
4. Avoid simple forms like "What is X?", "What role does X play?", or "Which case/statute...?".
5. If possible, include a second legal anchor from the evidence or excerpt.
6. Keep it under 55 words.

Triple:
- Subject: {subject} ({subject_type})
- Relation: {relation}
- Target entity: {object} ({object_type})

Evidence strings:
{evidences}

Supporting excerpt:
{excerpt}

Return JSON only:
{{"query": "...", "answer_hint": "one short phrase describing the expected answer"}}
"""

LOCAL_HARD_DELEXICALIZED_QUERY_PROMPT = """You are creating one difficult de-lexicalized local legal retrieval benchmark query.

The query must be answerable using the evidence excerpt below, but it must not
reveal the gold answer entity directly. The purpose is to test whether retrieval
can recover the supporting passage when exact case/statute names are partially
removed from the question.

Rules:
1. Write exactly one natural English question ending with "?".
2. Do not mention "chunk", "triple", "excerpt", "source material", or "corpus".
3. Do not include any forbidden term listed below, including close punctuation variants.
4. Do not include reporter citations, section numbers, article numbers, amendment names,
   or exact case names if they identify the hidden gold answer.
5. Ask for a legal function, interpretive consequence, governing authority,
   doctrinal support, or procedural significance.
6. Prefer phrases like "which authority", "which Convention protection",
   "which precedent", "which statutory provision", or "what doctrinal source".
7. Keep one non-answer legal anchor only if it is needed for answerability.
8. Keep it under 55 words.
9. The hidden gold answer entity is the answer. Do not ask about a different
   authority that merely appears nearby in the excerpt.
10. If the hidden answer is a Case, ask for a precedent/case/decision. If the
    hidden answer is a Statute, ask for a provision/protection/rule, not a precedent.

Triple:
- Subject: {subject} ({subject_type})
- Relation: {relation}
- Hidden gold answer entity: {object} ({object_type})

Forbidden terms:
{forbidden_terms}

Evidence strings:
{evidences}

Supporting excerpt:
{excerpt}

Return JSON only:
{{"query": "...", "answer_hint": "the hidden gold answer entity in canonical English"}}
"""

MULTIHOP_QUERY_PROMPT = """You are creating one multi-hop legal retrieval benchmark query.

The question must require connecting both triples in the 2-hop path. It should
not be answerable from only one edge.

Rules:
1. Write exactly one natural English question ending with "?".
2. Do not mention "chunk", "triple", "path", "edge", "graph", or "corpus".
3. Keep it under 45 words.
4. Phrase it as a real legal research question.

2-hop path:
- {s1} --{r1}--> {o1}
- {s2} --{r2}--> {o2}

Evidence:
- Edge 1: {e1}
- Edge 2: {e2}

Return JSON only:
{{"query": "...", "answer_hint": "one short phrase describing the expected connection"}}
"""

GLOBAL_QUERY_PROMPT = """You are creating high-level legal sensemaking questions for a GraphRAG-style benchmark.

Use the community report below to generate questions that require synthesizing
themes across multiple entities and relationships.

Rules:
1. Generate exactly {n_questions} questions.
2. Do not ask about individual chunks or metadata.
3. Avoid obscure named-entity lookup questions.
4. Each question should require broad synthesis.

Community report:
Title: {title}
Summary: {summary}
Findings:
{findings}

Return JSON only:
{{"questions": ["...", "..."]}}
"""


def resolve_project_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else config.PROJECT_ROOT / p


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def invalidate_splits(layer5: Path, benchmark: str) -> None:
    """Remove split files that no longer match regenerated query files."""
    split_dir = layer5 / "splits" / benchmark
    for name in ("dev_queries.jsonl", "test_queries.jsonl"):
        path = split_dir / name
        if path.exists():
            path.unlink()
    split_config = layer5 / "splits" / "split_config.json"
    if split_config.exists():
        split_config.unlink()


def stable_key(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[-_\u2013\u2014]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def clean_question(text: str) -> str:
    text = text.strip().strip('"').strip()
    text = re.sub(r"\s+", " ", text)
    if not text.endswith("?"):
        text = text.rstrip(".") + "?"
    return text


def truncate(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "..."


def first_chunk_id(triple: dict[str, Any]) -> str | None:
    ids = triple.get("source_chunk_ids") or []
    if not ids:
        return None
    cid = ids[0]
    return cid[len("chunk:"):] if cid.startswith("chunk:") else cid


def is_low_quality_entity(name: str, entity_type: str, relation: str) -> bool:
    n = normalize(name)
    compact = re.sub(r"[^a-z0-9]", "", n)
    alpha = re.sub(r"[^a-z]", "", n)
    generic_names = {
        "case",
        "court",
        "statute",
        "legalconcept",
        "legal concept",
        "legalprinciple",
        "legal principle",
        "legaldoctrine",
        "legal doctrine",
        "legalexception",
        "legal exception",
        "legalright",
        "legal right",
        "legalelement",
        "legal element",
        "legaltest",
        "legal test",
        "standardofreview",
        "standard of review",
        "suspectclassification",
        "suspect classification",
    }
    if n in generic_names:
        return True
    if n.startswith(("compare ", "see also ", "cf. ")):
        return True
    if len(compact) < 4:
        return True
    if entity_type != "Statute" and len(alpha) < 4:
        return True
    if "none " in n or n.startswith("none"):
        return True
    if re.search(r"\bv\s*\.\s*\.", n):
        return True
    if entity_type == "Case":
        case_markers = [" v ", " v. ", " ex parte ", " in re "]
        if not any(marker in f" {n} " for marker in case_markers):
            return True
    if entity_type == "Statute" and relation == "REFERENCES_STATUTE":
        statute_markers = [
            "amendment", "act", "code", "constitution", "u.s.c", "usc",
            "section", "article", "title", "rule", "regulation", "directive",
            "treaty", "clause", "\u00a7",
        ]
        if not any(marker in n for marker in statute_markers):
            return True
    return False


def eligible_local_triple(triple: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> bool:
    cid = first_chunk_id(triple)
    if not cid or cid not in chunks:
        return False
    if triple.get("object_type") == "DocChunk":
        return False
    if not triple.get("object") or not triple.get("relation"):
        return False
    if triple.get("subject_type") != "DocChunk" and is_low_quality_entity(
        str(triple.get("subject", "")),
        str(triple.get("subject_type", "")),
        str(triple.get("relation", "")),
    ):
        return False
    if is_low_quality_entity(
        str(triple.get("object", "")),
        str(triple.get("object_type", "")),
        str(triple.get("relation", "")),
    ):
        return False
    if len((chunks[cid].get("text") or "").strip()) < 250:
        return False
    evidences = [e for e in triple.get("evidences", []) if str(e).strip()]
    if not evidences:
        return False
    return True


def eligible_graph_triple(triple: dict[str, Any]) -> bool:
    for side in ("subject", "object"):
        entity_type = str(triple.get(f"{side}_type", ""))
        if entity_type == "DocChunk":
            return False
        if is_low_quality_entity(
            str(triple.get(side, "")),
            entity_type,
            str(triple.get("relation", "")),
        ):
            return False
    if not triple.get("source_chunk_ids"):
        return False
    return True


def is_chopped_case_for_delex(name: str) -> bool:
    raw = str(name).strip()
    n = normalize(raw).strip(" .,:;")
    party_split = re.search(r"\bv\.?\s+", n)
    if not party_split:
        return True
    compact_case = re.sub(r"[^\w\s]", "", n)
    malformed_fragments = [
        "credit corp v koontz",
        "federal election commission citizens united",
        "improper delivery",
        "national bank city ny v",
        "negligence proximate cause",
        "sons inc v du mond",
        "states v dotterweich",
        "tea co v cottrell",
        "row publishers inc v nation enters",
        "false pretenses state v mills",
    ]
    if any(fragment in compact_case for fragment in malformed_fragments):
        return True
    if ":" in raw or re.search(r",\s*\d{4}\s*$", raw):
        return True
    if raw.endswith(","):
        return True
    if re.search(r"\b(enters|corp|inc)\s*\.?$", n):
        return True
    left = n[:party_split.start()].strip()
    right = n[party_split.end():].strip()
    if left.startswith(("corp ", "corporation ", "inc ", "company ", "co ", "sons ")):
        return True
    if right.startswith(("corp ", "corporation ", "inc ", "company ", "co ")):
        return True
    return False


def eligible_delex_triple(triple: dict[str, Any], chunks: dict[str, dict[str, Any]]) -> bool:
    if not eligible_local_triple(triple, chunks):
        return False
    relation = str(triple.get("relation", ""))
    object_type = str(triple.get("object_type", ""))
    object_name = str(triple.get("object", ""))
    object_norm = normalize(object_name)
    if relation == "REFERENCES_STATUTE" and object_norm in {
        "first amendment",
        "fourth amendment",
        "fifth amendment",
        "ninth amendment",
    }:
        return False
    if relation == "CITES" and object_type == "Case":
        if is_chopped_case_for_delex(object_name):
            return False
    return True


def local_template_query(triple: dict[str, Any]) -> tuple[str, str]:
    s = triple["subject"]
    o = triple["object"]
    r = triple["relation"]
    if r == "CITES":
        return f"How is {o} relevant to the legal discussion?", o
    if r == "REFERENCES_STATUTE":
        return f"What legal role does {o} play in the discussion?", o
    if r == "DECIDED_BY":
        return f"How is {o} connected to the decision discussed?", o
    if r == "HAS_ELEMENT":
        return f"What role does {o} play within {s}?", o
    if r == "HAS_EXCEPTION":
        return f"What exception involving {o} is associated with {s}?", o
    if r == "APPLIES_WHEN":
        return f"When does {s} apply in relation to {o}?", o
    if r == "INTERPRETS":
        return f"How does {s} interpret {o}?", o
    if r == "ESTABLISHED_BY":
        return f"What does the discussion say about {o} in relation to {s}?", o
    if r == "APPLIED_IN":
        return f"How is {s} applied in relation to {o}?", o
    if r == "RELYING_ON":
        return f"How does {s} rely on {o}?", o
    if r == "IS_TYPE_OF":
        return f"How is {s} characterized as a type of {o}?", o
    return f"What is the legal significance of {o} in relation to {s}?", o


def local_hard_template_query(triple: dict[str, Any]) -> tuple[str, str]:
    s = triple["subject"]
    o = triple["object"]
    r = triple["relation"]
    subject_phrase = "the surrounding legal issue" if triple.get("subject_type") == "DocChunk" else s
    if r == "CITES":
        return (
            f"What proposition or reasoning does {o} support in the discussion of "
            f"{subject_phrase}?",
            o,
        )
    if r == "REFERENCES_STATUTE":
        return (
            f"How does {o} shape the legal rule or protection being discussed, beyond "
            f"being merely cited?",
            o,
        )
    if r == "INTERPRETS":
        return (
            f"What interpretive point does {subject_phrase} draw from {o}, and why "
            f"does it matter legally?",
            o,
        )
    if r == "APPLIED_IN":
        return f"How is the rule from {s} applied to the legal issue involving {o}?", o
    if r == "DECIDED_BY":
        return f"What procedural or institutional significance does {o} have for {s}?", o
    return (
        f"What legal consequence follows from the relationship between {subject_phrase} "
        f"and {o}?",
        o,
    )


def forbidden_delex_terms(triple: dict[str, Any]) -> list[str]:
    terms = []
    for value in (
        triple.get("object"),
        triple.get("object_canonical"),
    ):
        if not value:
            continue
        text = str(value).split(":", 1)[-1].strip()
        if len(normalize(text)) >= 3:
            terms.append(text)
    for evidence in triple.get("evidences", [])[:4]:
        text = str(evidence).strip()
        if re.search(r"\b(v\.|U\.S\.|F\.\d*d?|S\. Ct\.|N\.E\.|§|Article|Amendment)\b", text):
            terms.append(text)
    object_name = normalize(str(triple.get("object", "")))
    semantic_forbidden = {
        "first amendment": [
            "free speech", "political speech", "corporate speech", "speech protection",
            "freedom of speech", "expression", "independent expenditures",
        ],
        "fifth amendment": [
            "due process", "life, liberty, or property", "life liberty or property",
            "no person shall", "self-incrimination", "takings",
        ],
        "fourth amendment": [
            "search", "searches", "seizure", "seizures", "reasonable searches",
            "closely regulated industries",
        ],
        "fourteenth amendment": [
            "equal protection", "due process", "state action", "racial discrimination",
        ],
        "sixth amendment": [
            "jury", "counsel", "confrontation", "criminal prosecution",
        ],
        "eighth amendment": [
            "cruel and unusual", "death penalty", "execution", "execute",
        ],
        "art 6": [
            "fair trial", "fair hearing", "tribunal", "civil rights", "criminal charge",
        ],
        "article 6": [
            "fair trial", "fair hearing", "tribunal", "civil rights", "criminal charge",
        ],
        "art 8": [
            "private life", "family life", "home and correspondence", "personal data",
        ],
        "article 8": [
            "private life", "family life", "home and correspondence", "personal data",
        ],
        "art 10": [
            "freedom of expression", "expression", "employee disclosures",
        ],
        "article 10": [
            "freedom of expression", "expression", "employee disclosures",
        ],
    }
    for key, extra_terms in semantic_forbidden.items():
        if key in object_name:
            terms.extend(extra_terms)
    cleaned = []
    seen = set()
    for term in terms:
        t = re.sub(r"\s+", " ", term).strip(" .,:;")
        key = normalize(t)
        if key and key not in seen:
            cleaned.append(t)
            seen.add(key)
    return cleaned


def contains_forbidden_term(query: str, forbidden_terms: list[str]) -> bool:
    q = normalize(query)
    for term in forbidden_terms:
        t = normalize(term)
        if not t:
            continue
        if len(t) <= 3:
            if re.search(rf"(^|\W){re.escape(t)}($|\W)", q):
                return True
        elif t in q:
            return True
    return False


def delex_query_issues(
    query: str,
    triple: dict[str, Any],
    forbidden_terms: list[str],
) -> list[str]:
    issues = []
    if contains_forbidden_term(query, forbidden_terms):
        issues.append("forbidden_or_semantic_leak")
    q = normalize(query)
    relation = str(triple.get("relation", ""))
    object_type = str(triple.get("object_type", ""))
    object_name = normalize(str(triple.get("object", "")))

    if object_type == "Case" and re.search(
        r"\b(constitutional|statutory|convention)\s+"
        r"(provision|protection|principle|right|article|amendment)\b",
        q,
    ):
        issues.append("case_gold_but_query_asks_for_legal_provision")
    if object_type == "Statute" and re.search(r"\b(precedent|case|decision)\b", q):
        issues.append("statute_gold_but_query_asks_for_case")

    if relation == "REFERENCES_STATUTE":
        if "fifth amendment" in object_name and re.search(
            r"\b(search|searches|seizure|seizures|closely regulated|reasonableness)\b",
            q,
        ):
            issues.append("fifth_amendment_gold_but_query_points_to_fourth")
        if "first amendment" in object_name and re.search(
            r"\b(speech|expression|campaign|election|expenditure|political)\b",
            q,
        ):
            issues.append("first_amendment_signature_leak")
    return issues


def local_hard_delex_template_query(triple: dict[str, Any]) -> tuple[str, str]:
    answer = triple["object"]
    r = triple["relation"]
    subject = triple["subject"]
    subject_type = triple.get("subject_type")
    if r == "INTERPRETS" and subject_type != "DocChunk":
        return (
            f"In {subject}, which legal authority is interpreted to support the "
            "rule or protection discussed?",
            answer,
        )
    if r == "CITES":
        return (
            "Which precedent is used as doctrinal support for the legal proposition "
            "discussed in the passage?",
            answer,
        )
    if r == "REFERENCES_STATUTE":
        return (
            "Which governing legal provision frames the right, duty, or limitation "
            "discussed in the passage?",
            answer,
        )
    return (
        "Which legal authority or doctrine supplies the missing support for the "
        "reasoning described in the passage?",
        answer,
    )


def openai_client():
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(config.PROJECT_ROOT / ".env")
    return OpenAI(timeout=45.0, max_retries=2)


def call_json_model(client, model: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.2,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)


def select_local_triples(
    triples: list[dict[str, Any]],
    chunks: dict[str, dict[str, Any]],
    target_n: int,
    seed: int,
    max_per_doc: int,
    max_per_entity: int,
    max_per_relation: int,
    candidate_filter=None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates = [t for t in triples if eligible_local_triple(t, chunks)]
    if candidate_filter is not None:
        candidates = [t for t in candidates if candidate_filter(t, chunks)]
    by_relation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in candidates:
        by_relation[t["relation"]].append(t)

    for rel, group in by_relation.items():
        group.sort(
            key=lambda t: (
                -int(t.get("n_distinct_chunks", 1)),
                -int(t.get("frequency", 1)),
                stable_key(
                    f"{t.get('subject_canonical')}|{t.get('relation')}|"
                    f"{t.get('object_canonical')}",
                    seed,
                ),
            )
        )

    relation_order = [r for r in LOCAL_RELATION_ORDER if by_relation.get(r)]
    relation_order += sorted(r for r in by_relation if r not in relation_order)

    selected = []
    seen_chunks: set[str] = set()
    doc_counts: Counter[str] = Counter()
    entity_counts: Counter[str] = Counter()
    relation_counts: Counter[str] = Counter()
    pointers: dict[str, int] = defaultdict(int)

    made_progress = True
    while len(selected) < target_n and made_progress:
        made_progress = False
        for rel in relation_order:
            if len(selected) >= target_n:
                break
            if relation_counts[rel] >= max_per_relation:
                continue
            group = by_relation[rel]
            i = pointers[rel]
            while i < len(group):
                t = group[i]
                pointers[rel] = i + 1
                i += 1
                cid = first_chunk_id(t)
                if not cid or cid in seen_chunks:
                    continue
                chunk = chunks[cid]
                doc = chunk.get("doc_name") or (t.get("source_docs") or [""])[0]
                ent = t.get("object_canonical") or f"{t.get('object_type')}:{t.get('object')}"
                if doc_counts[doc] >= max_per_doc:
                    continue
                if entity_counts[ent] >= max_per_entity:
                    continue
                selected.append(t)
                seen_chunks.add(cid)
                doc_counts[doc] += 1
                entity_counts[ent] += 1
                relation_counts[rel] += 1
                made_progress = True
                break

    report = {
        "target_n": target_n,
        "n_candidates": len(candidates),
        "n_selected": len(selected),
        "candidate_relations": dict(Counter(t["relation"] for t in candidates)),
        "selected_relations": dict(relation_counts),
        "selected_docs_top20": dict(doc_counts.most_common(20)),
        "max_per_doc": max_per_doc,
        "max_per_entity": max_per_entity,
        "max_per_relation": max_per_relation,
    }
    return selected, report


def build_local_queries(args, release: Path, layer5: Path) -> dict[str, Any]:
    print("[Layer 5/local] Selecting triples...")
    triples = load_jsonl(release / "layer2_clean" / "clean_triples.jsonl")
    chunks_rows = load_jsonl(release / "layer1_raw" / "chunks.jsonl")
    chunks = {c["chunk_id"]: c for c in chunks_rows}

    selected, selection_report = select_local_triples(
        triples=triples,
        chunks=chunks,
        target_n=args.local_target,
        seed=args.seed,
        max_per_doc=args.max_per_doc,
        max_per_entity=args.max_per_entity,
        max_per_relation=args.max_per_relation,
    )
    print(
        f"      candidates={selection_report['n_candidates']} "
        f"selected={selection_report['n_selected']}"
    )
    print(f"      selected relations: {selection_report['selected_relations']}")

    (layer5 / "local_query_generation_prompt.md").write_text(
        "# Local Query Generation Prompt\n\n"
        "```text\n" + LOCAL_QUERY_PROMPT + "\n```\n"
    )

    client = openai_client() if args.generation_mode == "llm" else None
    rows = []
    failures = []
    t0 = time.time()

    for i, triple in enumerate(selected, 1):
        cid = first_chunk_id(triple)
        assert cid is not None
        chunk = chunks[cid]
        query, answer_hint = local_template_query(triple)
        generation_error = None

        if client is not None:
            prompt = LOCAL_QUERY_PROMPT.format(
                subject=triple["subject"],
                subject_type=triple["subject_type"],
                relation=triple["relation"],
                object=triple["object"],
                object_type=triple["object_type"],
                evidences="\n".join(f"- {e}" for e in triple.get("evidences", [])[:4]),
                excerpt=truncate(chunk.get("text", ""), args.excerpt_chars),
            )
            try:
                obj = call_json_model(client, args.model, prompt, max_tokens=160)
                query = clean_question(str(obj.get("query", query)))
                answer_hint = str(obj.get("answer_hint", answer_hint)).strip()
            except Exception as exc:  # noqa: BLE001
                generation_error = f"{type(exc).__name__}: {exc}"
                failures.append({"index": i, "error": generation_error})

        row = {
            "query_id": f"lqv2_{i:04d}",
            "query": clean_question(query),
            "query_type": "local",
            "gold_chunk_id": cid,
            "gold_answer_entity": triple["object"],
            "gold_answer_type": triple["object_type"],
            "answer_hint": answer_hint,
            "relation_type": triple["relation"],
            "source_triple": {
                "subject": triple["subject"],
                "subject_type": triple["subject_type"],
                "subject_canonical": triple["subject_canonical"],
                "relation": triple["relation"],
                "object": triple["object"],
                "object_type": triple["object_type"],
                "object_canonical": triple["object_canonical"],
                "evidences": triple.get("evidences", [])[:4],
                "source_chunk_ids": triple.get("source_chunk_ids", [])[:5],
                "source_docs": triple.get("source_docs", [])[:5],
            },
            "source_doc": chunk.get("doc_name") or (triple.get("source_docs") or [""])[0],
            "source_family": (triple.get("source_families") or [""])[0],
            "source_corpus_role": (triple.get("source_corpus_roles") or [""])[0],
            "source_jurisdiction": (triple.get("source_jurisdictions") or [""])[0],
            "triple_era": (triple.get("triple_eras") or [""])[0],
            "has_historical_evidence": bool(triple.get("has_historical_evidence", False)),
            "generation_model": args.model if args.generation_mode == "llm" else "template",
            "generation_mode": args.generation_mode,
            "generation_error": generation_error,
            "kg_version": args.dataset_version,
            "selection_seed": args.seed,
        }
        rows.append(row)
        if i % 20 == 0 or i == len(selected):
            print(f"      generated {i}/{len(selected)} ({time.time() - t0:.0f}s)")

    write_jsonl(layer5 / "local_queries.jsonl", rows)
    invalidate_splits(layer5, "local")
    report = {
        "local": {
            **selection_report,
            "n_written": len(rows),
            "generation_mode": args.generation_mode,
            "generation_model": args.model if args.generation_mode == "llm" else "template",
            "n_generation_failures": len(failures),
            "generation_failures": failures[:20],
            "relation_distribution": dict(Counter(r["relation_type"] for r in rows)),
            "doc_distribution_top20": dict(Counter(r["source_doc"] for r in rows).most_common(20)),
            "role_distribution": dict(Counter(r["source_corpus_role"] for r in rows)),
            "jurisdiction_distribution": dict(Counter(r["source_jurisdiction"] for r in rows)),
        }
    }
    write_query_report(layer5, report)
    return report["local"]


def build_local_hard_queries(args, release: Path, layer5: Path) -> dict[str, Any]:
    print("[Layer 5/local_hard] Selecting triples...")
    triples = load_jsonl(release / "layer2_clean" / "clean_triples.jsonl")
    chunks_rows = load_jsonl(release / "layer1_raw" / "chunks.jsonl")
    chunks = {c["chunk_id"]: c for c in chunks_rows}

    selected, selection_report = select_local_triples(
        triples=triples,
        chunks=chunks,
        target_n=args.local_target,
        seed=args.seed,
        max_per_doc=args.max_per_doc,
        max_per_entity=args.max_per_entity,
        max_per_relation=args.max_per_relation,
    )
    print(
        f"      candidates={selection_report['n_candidates']} "
        f"selected={selection_report['n_selected']}"
    )
    print(f"      selected relations: {selection_report['selected_relations']}")

    (layer5 / "local_hard_query_generation_prompt.md").write_text(
        "# Hard Local Query Generation Prompt\n\n"
        "```text\n" + LOCAL_HARD_QUERY_PROMPT + "\n```\n"
    )

    client = openai_client() if args.generation_mode == "llm" else None
    rows = []
    failures = []
    t0 = time.time()

    for i, triple in enumerate(selected, 1):
        cid = first_chunk_id(triple)
        assert cid is not None
        chunk = chunks[cid]
        query, answer_hint = local_hard_template_query(triple)
        generation_error = None

        if client is not None:
            prompt = LOCAL_HARD_QUERY_PROMPT.format(
                subject=triple["subject"],
                subject_type=triple["subject_type"],
                relation=triple["relation"],
                object=triple["object"],
                object_type=triple["object_type"],
                evidences="\n".join(f"- {e}" for e in triple.get("evidences", [])[:4]),
                excerpt=truncate(chunk.get("text", ""), args.excerpt_chars),
            )
            try:
                obj = call_json_model(client, args.model, prompt, max_tokens=220)
                query = clean_question(str(obj.get("query", query)))
                answer_hint = str(obj.get("answer_hint", answer_hint)).strip()
            except Exception as exc:  # noqa: BLE001
                generation_error = f"{type(exc).__name__}: {exc}"
                failures.append({"index": i, "error": generation_error})

        row = {
            "query_id": f"lhv2_{i:04d}",
            "query": clean_question(query),
            "query_type": "local_hard",
            "gold_chunk_id": cid,
            "gold_answer_entity": triple["object"],
            "gold_answer_type": triple["object_type"],
            "answer_hint": answer_hint,
            "relation_type": triple["relation"],
            "source_triple": {
                "subject": triple["subject"],
                "subject_type": triple["subject_type"],
                "subject_canonical": triple["subject_canonical"],
                "relation": triple["relation"],
                "object": triple["object"],
                "object_type": triple["object_type"],
                "object_canonical": triple["object_canonical"],
                "evidences": triple.get("evidences", [])[:4],
                "source_chunk_ids": triple.get("source_chunk_ids", [])[:5],
                "source_docs": triple.get("source_docs", [])[:5],
            },
            "source_doc": chunk.get("doc_name") or (triple.get("source_docs") or [""])[0],
            "source_family": (triple.get("source_families") or [""])[0],
            "source_corpus_role": (triple.get("source_corpus_roles") or [""])[0],
            "source_jurisdiction": (triple.get("source_jurisdictions") or [""])[0],
            "triple_era": (triple.get("triple_eras") or [""])[0],
            "has_historical_evidence": bool(triple.get("has_historical_evidence", False)),
            "generation_model": args.model if args.generation_mode == "llm" else "template",
            "generation_mode": args.generation_mode,
            "generation_error": generation_error,
            "kg_version": args.dataset_version,
            "selection_seed": args.seed,
            "difficulty_tier": "hard",
        }
        rows.append(row)
        if i % 20 == 0 or i == len(selected):
            print(f"      generated {i}/{len(selected)} ({time.time() - t0:.0f}s)")

    write_jsonl(layer5 / "local_hard_queries.jsonl", rows)
    invalidate_splits(layer5, "local_hard")
    report = {
        "local_hard": {
            **selection_report,
            "n_written": len(rows),
            "generation_mode": args.generation_mode,
            "generation_model": args.model if args.generation_mode == "llm" else "template",
            "n_generation_failures": len(failures),
            "generation_failures": failures[:20],
            "relation_distribution": dict(Counter(r["relation_type"] for r in rows)),
            "doc_distribution_top20": dict(Counter(r["source_doc"] for r in rows).most_common(20)),
            "role_distribution": dict(Counter(r["source_corpus_role"] for r in rows)),
            "jurisdiction_distribution": dict(Counter(r["source_jurisdiction"] for r in rows)),
        }
    }
    write_query_report(layer5, report)
    return report["local_hard"]


def build_local_hard_delexicalized_queries(args, release: Path, layer5: Path) -> dict[str, Any]:
    print("[Layer 5/local_hard_delexicalized] Selecting triples...")
    triples = load_jsonl(release / "layer2_clean" / "clean_triples.jsonl")
    chunks_rows = load_jsonl(release / "layer1_raw" / "chunks.jsonl")
    chunks = {c["chunk_id"]: c for c in chunks_rows}

    selected, selection_report = select_local_triples(
        triples=triples,
        chunks=chunks,
        target_n=args.local_target,
        seed=args.seed,
        max_per_doc=args.max_per_doc,
        max_per_entity=args.max_per_entity,
        max_per_relation=args.max_per_relation,
        candidate_filter=eligible_delex_triple,
    )
    print(
        f"      candidates={selection_report['n_candidates']} "
        f"selected={selection_report['n_selected']}"
    )
    print(f"      selected relations: {selection_report['selected_relations']}")

    (layer5 / "local_hard_delexicalized_query_generation_prompt.md").write_text(
        "# Hard De-Lexicalized Local Query Generation Prompt\n\n"
        "```text\n" + LOCAL_HARD_DELEXICALIZED_QUERY_PROMPT + "\n```\n"
    )

    client = openai_client() if args.generation_mode == "llm" else None
    rows = []
    failures = []
    rejected = []
    t0 = time.time()

    for i, triple in enumerate(selected, 1):
        cid = first_chunk_id(triple)
        assert cid is not None
        chunk = chunks[cid]
        forbidden_terms = forbidden_delex_terms(triple)
        query, answer_hint = local_hard_delex_template_query(triple)
        generation_error = None
        delex_fallback_used = False

        if client is not None:
            base_prompt = LOCAL_HARD_DELEXICALIZED_QUERY_PROMPT.format(
                subject=triple["subject"],
                subject_type=triple["subject_type"],
                relation=triple["relation"],
                object=triple["object"],
                object_type=triple["object_type"],
                forbidden_terms="\n".join(f"- {term}" for term in forbidden_terms),
                evidences="\n".join(f"- {e}" for e in triple.get("evidences", [])[:4]),
                excerpt=truncate(chunk.get("text", ""), args.excerpt_chars),
            )
            try:
                rejection_feedback = ""
                for attempt in range(3):
                    prompt = base_prompt + rejection_feedback
                    obj = call_json_model(client, args.model, prompt, max_tokens=240)
                    candidate_query = clean_question(str(obj.get("query", query)))
                    candidate_hint = str(obj.get("answer_hint", answer_hint)).strip()
                    issues = delex_query_issues(candidate_query, triple, forbidden_terms)
                    if not issues:
                        query = candidate_query
                        answer_hint = candidate_hint
                        break
                    rejected.append({
                        "index": i,
                        "attempt": attempt + 1,
                        "query": candidate_query,
                        "issues": issues,
                        "forbidden_terms": forbidden_terms[:10],
                    })
                    rejection_feedback = (
                        "\n\nThe previous query was rejected for: "
                        + ", ".join(issues)
                        + ". Generate a different query that avoids those problems."
                    )
                else:
                    delex_fallback_used = True
            except Exception as exc:  # noqa: BLE001
                generation_error = f"{type(exc).__name__}: {exc}"
                failures.append({"index": i, "error": generation_error})

        row = {
            "query_id": f"ldxv2_{i:04d}",
            "query": clean_question(query),
            "query_type": "local_hard_delexicalized",
            "gold_chunk_id": cid,
            "gold_answer_entity": triple["object"],
            "gold_answer_type": triple["object_type"],
            "answer_hint": answer_hint,
            "relation_type": triple["relation"],
            "source_triple": {
                "subject": triple["subject"],
                "subject_type": triple["subject_type"],
                "subject_canonical": triple["subject_canonical"],
                "relation": triple["relation"],
                "object": triple["object"],
                "object_type": triple["object_type"],
                "object_canonical": triple["object_canonical"],
                "evidences": triple.get("evidences", [])[:4],
                "source_chunk_ids": triple.get("source_chunk_ids", [])[:5],
                "source_docs": triple.get("source_docs", [])[:5],
            },
            "source_doc": chunk.get("doc_name") or (triple.get("source_docs") or [""])[0],
            "source_family": (triple.get("source_families") or [""])[0],
            "source_corpus_role": (triple.get("source_corpus_roles") or [""])[0],
            "source_jurisdiction": (triple.get("source_jurisdictions") or [""])[0],
            "triple_era": (triple.get("triple_eras") or [""])[0],
            "has_historical_evidence": bool(triple.get("has_historical_evidence", False)),
            "generation_model": args.model if args.generation_mode == "llm" else "template",
            "generation_mode": args.generation_mode,
            "generation_error": generation_error,
            "kg_version": args.dataset_version,
            "selection_seed": args.seed,
            "difficulty_tier": "hard_delexicalized",
            "delexicalization": {
                "hidden_answer_entity": triple["object"],
                "forbidden_terms": forbidden_terms,
                "fallback_used": delex_fallback_used,
            },
        }
        rows.append(row)
        if i % 20 == 0 or i == len(selected):
            print(f"      generated {i}/{len(selected)} ({time.time() - t0:.0f}s)")

    write_jsonl(layer5 / "local_hard_delexicalized_queries.jsonl", rows)
    invalidate_splits(layer5, "local_hard_delexicalized")
    report = {
        "local_hard_delexicalized": {
            **selection_report,
            "n_written": len(rows),
            "generation_mode": args.generation_mode,
            "generation_model": args.model if args.generation_mode == "llm" else "template",
            "n_generation_failures": len(failures),
            "generation_failures": failures[:20],
            "n_delex_rejections": len(rejected),
            "delex_rejections": rejected[:20],
            "relation_distribution": dict(Counter(r["relation_type"] for r in rows)),
            "doc_distribution_top20": dict(Counter(r["source_doc"] for r in rows).most_common(20)),
            "role_distribution": dict(Counter(r["source_corpus_role"] for r in rows)),
            "jurisdiction_distribution": dict(Counter(r["source_jurisdiction"] for r in rows)),
        }
    }
    write_query_report(layer5, report)
    return report["local_hard_delexicalized"]


def select_multi_hop_paths(
    triples: list[dict[str, Any]],
    target_n: int,
    seed: int,
    max_per_pattern: int,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], dict[str, Any]]:
    graph_triples = [t for t in triples if eligible_graph_triple(t)]
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in graph_triples:
        by_subject[t["subject_canonical"]].append(t)

    candidate_paths = []
    for r1, r2 in COMPATIBLE_PATHS:
        for t1 in graph_triples:
            if t1["relation"] != r1:
                continue
            for t2 in by_subject.get(t1["object_canonical"], []):
                if t2["relation"] != r2:
                    continue
                if t1["subject_canonical"] == t2["object_canonical"]:
                    continue
                if not t1.get("source_chunk_ids") or not t2.get("source_chunk_ids"):
                    continue
                candidate_paths.append((t1, t2))

    candidate_paths.sort(
        key=lambda p: stable_key(
            f"{p[0]['subject_canonical']}|{p[0]['relation']}|"
            f"{p[1]['relation']}|{p[1]['object_canonical']}",
            seed,
        )
    )

    selected = []
    pattern_counts: Counter[str] = Counter()
    seen_signatures = set()
    for t1, t2 in candidate_paths:
        if len(selected) >= target_n:
            break
        pattern = f"{t1['relation']}->{t2['relation']}"
        if pattern_counts[pattern] >= max_per_pattern:
            continue
        sig = (t1["subject_canonical"], t1["relation"], t2["relation"], t2["object_canonical"])
        if sig in seen_signatures:
            continue
        selected.append((t1, t2))
        seen_signatures.add(sig)
        pattern_counts[pattern] += 1

    report = {
        "target_n": target_n,
        "n_candidate_paths": len(candidate_paths),
        "n_selected": len(selected),
        "candidate_pattern_distribution": dict(
            Counter(f"{p[0]['relation']}->{p[1]['relation']}" for p in candidate_paths)
        ),
        "selected_pattern_distribution": dict(pattern_counts),
        "max_per_pattern": max_per_pattern,
    }
    return selected, report


def build_multi_hop_queries(args, release: Path, layer5: Path) -> dict[str, Any]:
    print("[Layer 5/multi_hop] Selecting 2-hop paths...")
    triples = load_jsonl(release / "layer2_clean" / "clean_triples.jsonl")
    selected, selection_report = select_multi_hop_paths(
        triples,
        target_n=args.multi_hop_target,
        seed=args.seed,
        max_per_pattern=args.max_per_pattern,
    )
    print(
        f"      candidate_paths={selection_report['n_candidate_paths']} "
        f"selected={selection_report['n_selected']}"
    )
    print(f"      selected patterns: {selection_report['selected_pattern_distribution']}")

    (layer5 / "multi_hop_query_generation_prompt.md").write_text(
        "# Multi-hop Query Generation Prompt\n\n"
        "```text\n" + MULTIHOP_QUERY_PROMPT + "\n```\n"
    )

    client = openai_client() if args.generation_mode == "llm" else None
    rows = []
    failures = []
    t0 = time.time()

    for i, (t1, t2) in enumerate(selected, 1):
        query = (
            f"How does {t1['subject']} connect to {t2['object']} through "
            f"{t1['object']}?"
        )
        answer_hint = t2["object"]
        generation_error = None
        if client is not None:
            prompt = MULTIHOP_QUERY_PROMPT.format(
                s1=t1["subject"],
                r1=t1["relation"],
                o1=t1["object"],
                s2=t2["subject"],
                r2=t2["relation"],
                o2=t2["object"],
                e1="; ".join(t1.get("evidences", [])[:2]),
                e2="; ".join(t2.get("evidences", [])[:2]),
            )
            try:
                obj = call_json_model(client, args.model, prompt, max_tokens=180)
                query = clean_question(str(obj.get("query", query)))
                answer_hint = str(obj.get("answer_hint", answer_hint)).strip()
            except Exception as exc:  # noqa: BLE001
                generation_error = f"{type(exc).__name__}: {exc}"
                failures.append({"index": i, "error": generation_error})

        gold_chunk_ids = list(dict.fromkeys(
            [
                *(cid[len("chunk:"):] if cid.startswith("chunk:") else cid
                  for cid in t1.get("source_chunk_ids", [])[:5]),
                *(cid[len("chunk:"):] if cid.startswith("chunk:") else cid
                  for cid in t2.get("source_chunk_ids", [])[:5]),
            ]
        ))
        rows.append({
            "query_id": f"mhv2_{i:04d}",
            "query": clean_question(query),
            "query_type": "multi_hop",
            "path_pattern": f"{t1['relation']}->{t2['relation']}",
            "gold_path": [
                {
                    "subject": t1["subject"],
                    "subject_canonical": t1["subject_canonical"],
                    "relation": t1["relation"],
                    "object": t1["object"],
                    "object_canonical": t1["object_canonical"],
                    "evidences": t1.get("evidences", [])[:3],
                    "source_chunk_ids": t1.get("source_chunk_ids", [])[:5],
                },
                {
                    "subject": t2["subject"],
                    "subject_canonical": t2["subject_canonical"],
                    "relation": t2["relation"],
                    "object": t2["object"],
                    "object_canonical": t2["object_canonical"],
                    "evidences": t2.get("evidences", [])[:3],
                    "source_chunk_ids": t2.get("source_chunk_ids", [])[:5],
                },
            ],
            "gold_chunk_ids": gold_chunk_ids,
            "answer_hint": answer_hint,
            "generation_model": args.model if args.generation_mode == "llm" else "template",
            "generation_mode": args.generation_mode,
            "generation_error": generation_error,
            "kg_version": args.dataset_version,
            "selection_seed": args.seed,
        })
        if i % 10 == 0 or i == len(selected):
            print(f"      generated {i}/{len(selected)} ({time.time() - t0:.0f}s)")

    write_jsonl(layer5 / "multi_hop_queries.jsonl", rows)
    invalidate_splits(layer5, "multi_hop")
    report = {
        "multi_hop": {
            **selection_report,
            "n_written": len(rows),
            "generation_mode": args.generation_mode,
            "generation_model": args.model if args.generation_mode == "llm" else "template",
            "n_generation_failures": len(failures),
            "generation_failures": failures[:20],
            "pattern_distribution": dict(Counter(r["path_pattern"] for r in rows)),
        }
    }
    write_query_report(layer5, report)
    return report["multi_hop"]


def build_global_queries(args, release: Path, layer5: Path) -> dict[str, Any]:
    layer4 = release / "layer4_graphrag"
    reports_path = layer4 / "community_reports.jsonl"
    if not reports_path.exists():
        raise FileNotFoundError(
            f"{reports_path} not found. Run Layer 4 before generating global queries."
        )

    reports = load_jsonl(reports_path)
    reports.sort(
        key=lambda r: (
            -float(r.get("rating", 0.0) or 0.0),
            -len(r.get("node_ids", []) or []),
            stable_key(str(r.get("community_id", "")), args.seed),
        )
    )
    selected = reports[:args.global_communities]

    (layer5 / "global_query_generation_prompt.md").write_text(
        "# Global Query Generation Prompt\n\n"
        "```text\n" + GLOBAL_QUERY_PROMPT + "\n```\n"
    )

    client = openai_client() if args.generation_mode == "llm" else None
    rows = []
    failures = []
    qid = 0
    for i, report in enumerate(selected, 1):
        title = report.get("title") or f"Community {report.get('community_id')}"
        summary = report.get("summary") or report.get("full_content") or ""
        findings_raw = report.get("findings", [])
        findings = "\n".join(
            f"- {f.get('summary', f) if isinstance(f, dict) else f}"
            for f in findings_raw[:8]
        )
        questions: list[str]
        if client is None:
            questions = [
                f"What major legal themes are reflected in {title}?",
                f"How do the doctrines in {title} relate to one another?",
            ][:args.global_questions_per_community]
        else:
            prompt = GLOBAL_QUERY_PROMPT.format(
                n_questions=args.global_questions_per_community,
                title=title,
                summary=truncate(str(summary), 1800),
                findings=truncate(findings, 1200),
            )
            try:
                obj = call_json_model(client, args.model, prompt, max_tokens=500)
                questions = [clean_question(str(q)) for q in obj.get("questions", [])]
            except Exception as exc:  # noqa: BLE001
                failures.append({"community_id": report.get("community_id"), "error": str(exc)})
                questions = []
        for question in questions[:args.global_questions_per_community]:
            qid += 1
            rows.append({
                "query_id": f"glv2_{qid:04d}",
                "query": clean_question(question),
                "query_type": "global",
                "community_id": report.get("community_id"),
                "community_level": report.get("level"),
                "community_title": title,
                "generation_model": args.model if args.generation_mode == "llm" else "template",
                "generation_mode": args.generation_mode,
                "kg_version": args.dataset_version,
                "selection_seed": args.seed,
            })
        print(f"      community {i}/{len(selected)} -> {len(questions)} questions")

    write_jsonl(layer5 / "global_queries.jsonl", rows)
    invalidate_splits(layer5, "global")
    report = {
        "global": {
            "n_communities_selected": len(selected),
            "n_written": len(rows),
            "generation_mode": args.generation_mode,
            "generation_model": args.model if args.generation_mode == "llm" else "template",
            "n_generation_failures": len(failures),
            "generation_failures": failures[:20],
        }
    }
    write_query_report(layer5, report)
    return report["global"]


def stratified_split(items: list[dict[str, Any]], key: str, ratio: float, seed: int):
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        groups[str(item.get(key, ""))].append(item)
    dev, test = [], []
    for _, group in sorted(groups.items()):
        rng.shuffle(group)
        n_dev = max(1, int(len(group) * ratio)) if len(group) > 1 else 0
        dev.extend(group[:n_dev])
        test.extend(group[n_dev:])
    dev.sort(key=lambda q: q["query_id"])
    test.sort(key=lambda q: q["query_id"])
    return dev, test


def build_splits(args, layer5: Path) -> dict[str, Any]:
    print("[Layer 5/splits] Writing dev/test splits...")
    split_dir = layer5 / "splits"
    config_data = {
        "seed": args.seed,
        "strategies": {
            "local": "stratified by relation_type",
            "local_hard": "stratified by relation_type",
            "local_hard_delexicalized": "stratified by relation_type",
            "multi_hop": "stratified by path_pattern",
            "global": "stratified by community_level",
        },
        "dev_ratios": {
            "local": args.local_dev_ratio,
            "local_hard": args.local_dev_ratio,
            "local_hard_delexicalized": args.local_dev_ratio,
            "multi_hop": args.multi_hop_dev_ratio,
            "global": args.global_dev_ratio,
        },
    }

    specs = [
        ("local", "local_queries.jsonl", "relation_type", args.local_dev_ratio),
        ("local_hard", "local_hard_queries.jsonl", "relation_type", args.local_dev_ratio),
        (
            "local_hard_delexicalized",
            "local_hard_delexicalized_queries.jsonl",
            "relation_type",
            args.local_dev_ratio,
        ),
        ("multi_hop", "multi_hop_queries.jsonl", "path_pattern", args.multi_hop_dev_ratio),
        ("global", "global_queries.jsonl", "community_level", args.global_dev_ratio),
    ]
    for name, filename, key, ratio in specs:
        path = layer5 / filename
        if not path.exists():
            continue
        rows = load_jsonl(path)
        if not rows:
            continue
        dev, test = stratified_split(rows, key=key, ratio=ratio, seed=args.seed)
        write_jsonl(split_dir / name / "dev_queries.jsonl", dev)
        write_jsonl(split_dir / name / "test_queries.jsonl", test)
        config_data[name] = {"n_dev": len(dev), "n_test": len(test)}
        print(f"      {name}: dev={len(dev)} test={len(test)}")

    write_json(split_dir / "split_config.json", config_data)
    return config_data


def build_protocol(args, layer5: Path) -> dict[str, Any]:
    print("[Layer 5/protocol] Writing eval_protocol.md...")
    text = f"""# Evaluation Protocol - Layer 5

Dataset version: `{args.dataset_version}`

## Local Queries

Local queries are generated from Layer 2 clean triples and anchored to one
gold chunk. Each query stores:

- `gold_chunk_id`
- `gold_answer_entity`
- `gold_answer_type`
- `relation_type`
- `source_triple`

Primary retrieval metrics:

| Metric | Definition |
|---|---|
| HR@k | Whether `gold_chunk_id` appears in the top-k retrieved chunks |
| MRR | Reciprocal rank of `gold_chunk_id` |
| AR | LLM-judge answer relevance |
| CR | LLM-judge context relevance |
| G | LLM-judge groundedness |

## Hard Local Queries

Hard local queries use the same gold anchoring and metrics as local queries,
but the prompt asks for more explanatory, conditional, or interpretive
questions. They are stored under `local_hard_queries.jsonl` and split under
`splits/local_hard/`.

## Hard De-Lexicalized Local Queries

Hard de-lexicalized local queries hide the gold answer entity from the query
while keeping the same gold chunk and relation metadata. They are stored under
`local_hard_delexicalized_queries.jsonl` and split under
`splits/local_hard_delexicalized/`.

## Multi-hop Queries

Multi-hop queries are generated from connected 2-hop paths in Layer 2. Each
query stores a `gold_path` and `gold_chunk_ids`.

Primary retrieval metrics:

| Metric | Definition |
|---|---|
| Path-Hit@k | All gold path chunks/edges are represented in retrieved context |
| Edge-Recall | Fraction of the two gold path edges retrieved |
| AR / CR / G | Same judge metrics as local queries |

## Global Queries

Global queries require Layer 4 community reports. They should be generated only
after `layer4_graphrag/community_reports.jsonl` exists.

Primary evaluation follows GraphRAG-style pairwise judging:

| Criterion | Definition |
|---|---|
| Comprehensiveness | Breadth and detail of answer coverage |
| Diversity | Variety of legal perspectives and themes |
| Empowerment | Helpfulness for legal reasoning or judgment |
| Directness | Specificity and clarity of the answer |

## Reproducibility

Generated with `scripts/build_layer5_v2.py`.

Recommended first pass:

```bash
uv run python scripts/build_layer5_v2.py \\
  --release-dir data/releases/{args.dataset_version} \\
  --dataset-version {args.dataset_version} \\
  --only local \\
  --local-target 20 \\
  --generation-mode llm \\
  --model gpt-4o-mini
```

After manual inspection, rerun with `--local-target 200`, then run
`--only splits` and the A1/B benchmark.
"""
    (layer5 / "eval_protocol.md").write_text(text)
    return {"protocol": {"path": str(layer5 / "eval_protocol.md")}}


def write_query_report(layer5: Path, updates: dict[str, Any]) -> None:
    stats_path = layer5 / "layer5_stats.json"
    current = {}
    if stats_path.exists():
        current = json.loads(stats_path.read_text())
    current.update(updates)
    write_json(stats_path, current)

    lines = ["# Layer 5 Query Generation Report", ""]
    for section, data in current.items():
        lines.append(f"## {section}")
        lines.append("")
        for key, value in data.items():
            if isinstance(value, dict):
                lines.append(f"- `{key}`:")
                for k, v in list(value.items())[:30]:
                    lines.append(f"  - `{k}`: {v}")
            elif isinstance(value, list):
                lines.append(f"- `{key}`: {len(value)} item(s)")
            else:
                lines.append(f"- `{key}`: {value}")
        lines.append("")
    (layer5 / "query_generation_report.md").write_text("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-dir", default="data/releases/legal_kg_v2_phase1")
    parser.add_argument("--dataset-version", default="legal_kg_v2_phase1")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--only",
        choices=[
            "local",
            "local_hard",
            "local_hard_delexicalized",
            "multi_hop",
            "global",
            "splits",
            "protocol",
        ],
        default=None,
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        default=[],
        choices=[
            "local",
            "local_hard",
            "local_hard_delexicalized",
            "multi_hop",
            "global",
            "splits",
            "protocol",
        ],
    )
    parser.add_argument("--generation-mode", choices=["llm", "template"], default="llm")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)

    parser.add_argument("--local-target", type=int, default=200)
    parser.add_argument("--max-per-doc", type=int, default=20)
    parser.add_argument("--max-per-entity", type=int, default=6)
    parser.add_argument("--max-per-relation", type=int, default=35)
    parser.add_argument("--excerpt-chars", type=int, default=1200)

    parser.add_argument("--multi-hop-target", type=int, default=50)
    parser.add_argument("--max-per-pattern", type=int, default=12)

    parser.add_argument("--global-communities", type=int, default=25)
    parser.add_argument("--global-questions-per-community", type=int, default=2)

    parser.add_argument("--local-dev-ratio", type=float, default=0.15)
    parser.add_argument("--multi-hop-dev-ratio", type=float, default=0.20)
    parser.add_argument("--global-dev-ratio", type=float, default=0.20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    release = resolve_project_path(args.release_dir)
    if not release.exists():
        raise FileNotFoundError(release)
    layer5 = resolve_project_path(args.output_dir) if args.output_dir else release / "layer5_benchmarks"
    layer5.mkdir(parents=True, exist_ok=True)

    steps = [
        "local",
        "local_hard",
        "local_hard_delexicalized",
        "multi_hop",
        "global",
        "splits",
        "protocol",
    ]
    if args.only:
        steps = [args.only]
    else:
        steps = [s for s in steps if s not in set(args.skip)]

    summary: dict[str, Any] = {
        "dataset_version": args.dataset_version,
        "release_dir": str(release),
        "layer5_dir": str(layer5),
        "steps": steps,
    }

    if "local" in steps:
        summary["local"] = build_local_queries(args, release, layer5)
    if "local_hard" in steps:
        summary["local_hard"] = build_local_hard_queries(args, release, layer5)
    if "local_hard_delexicalized" in steps:
        summary["local_hard_delexicalized"] = build_local_hard_delexicalized_queries(
            args,
            release,
            layer5,
        )
    if "multi_hop" in steps:
        summary["multi_hop"] = build_multi_hop_queries(args, release, layer5)
    if "global" in steps:
        summary["global"] = build_global_queries(args, release, layer5)
    if "splits" in steps:
        summary["splits"] = build_splits(args, layer5)
    if "protocol" in steps:
        summary["protocol"] = build_protocol(args, layer5)

    write_json(layer5 / "layer5_run_summary.json", summary)
    print(f"\nLayer 5 build complete: {layer5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
