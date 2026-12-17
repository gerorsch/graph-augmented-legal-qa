"""
Build Layer 5 (Benchmarks + Validação) — Semanas 7-8 do plano de publicação.

Seis sub-etapas:

  1. local         — adiciona seed_coverage_status às 200 gold queries existentes
  2. multi_hop     — gera ~50 multi-hop queries via LLM a partir de pares de triplas
  3. global        — Algorithm 1 do paper (K×M×N personas/tasks/questions = 125)
  4. splits        — dev/test separados por benchmark, estratificados
  5. protocol      — eval_protocol.md (estático, sem LLM)
  6. human_eval    — sample para validação humana de community summaries

Outputs em data/releases/legal_kg_v1/layer5_benchmarks/:
    local_queries.jsonl
    multi_hop_queries.jsonl
    global_queries.jsonl
    splits/{local,multi_hop,global}/{dev,test}_queries.jsonl
    splits/split_config.json
    eval_protocol.md
    human_validation/{samples.jsonl, annotation_template.md}
    global_query_generation_prompt.md

Uso:
    python scripts/build_layer5.py                 # tudo
    python scripts/build_layer5.py --only local    # só Step 1
    python scripts/build_layer5.py --skip multi_hop global  # pula LLM-pesado
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config

DATASET_VERSION = "legal_kg_v3"
RELEASE_DIR = config.PROJECT_ROOT / "data" / "releases" / DATASET_VERSION
SPLIT_SEED = 42


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def write_jsonl(path: Path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def load_jsonl(path: Path):
    return [json.loads(l) for l in path.read_text().strip().split("\n") if l]


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


# ═══════════════════════════════════════════════════════════════════
# STEP 1: Local queries (seed_coverage_status)
# ═══════════════════════════════════════════════════════════════════

def _normalize_for_seed_match(text: str) -> str:
    """Mesma normalização do _find_seeds em graph_retriever.py."""
    text = text.lower().strip()
    text = re.sub(r"[-–—_]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def step1_local(gold_path: Path, layer2: Path, layer3: Path, out: Path):
    """Adiciona seed_coverage_status às 200 gold queries existentes."""
    print("[Step 1] Local queries: enriching with seed_coverage_status...")

    gold = load_jsonl(gold_path)
    aliases = load_jsonl(layer2 / "entity_aliases.jsonl")

    # Lookup invertido: nome (raw e canonical) → entity_id
    name_to_canon: dict[str, str] = {}
    canonical_names: dict[str, str] = {}  # canonical_id → canonical_name
    for a in aliases:
        if a.get("filtered"):
            continue
        cid = a["canonical_id"]
        cname = a["canonical_name"]
        canonical_names[cid] = cname
        # add canonical name itself
        name_to_canon[cname.lower()] = cid
        # add aliases
        for alias_form in a.get("aliases", []):
            name_to_canon[alias_form.lower().strip()] = cid

    # Lookup por entity_id existente no Layer 3 graph (entity-only nodes)
    nodes = load_jsonl(layer3 / "nodes_enriched.jsonl")
    valid_node_ids = {n["node_id"] for n in nodes}

    # Catálogo de nomes para longest-match lexical (igual graph_retriever)
    sorted_names = sorted({k for k in name_to_canon}, key=lambda n: -len(n))

    def find_seed_status(query: str, gold_entity: str, gold_type: str) -> str:
        """
        Determina seed_coverage_status:
        - "ok"               : entidade gold é detectada como seed na query
        - "miss_form"        : entidade existe no grafo mas forma na query não bate
        - "miss_paraphrase"  : entidade existe mas foi parafraseada
        - "absent"           : entidade não existe no grafo
        """
        # 1. Verifica se gold entity existe no grafo (com aliases)
        gold_canonical_id = f"{gold_type}:{_normalize_for_seed_match(gold_entity)}"
        # Tenta lookup direto
        canonical_id = None
        if gold_canonical_id in valid_node_ids:
            canonical_id = gold_canonical_id
        else:
            # Tenta via name_to_canon
            cid_via_alias = name_to_canon.get(gold_entity.lower().strip())
            if cid_via_alias and cid_via_alias in valid_node_ids:
                canonical_id = cid_via_alias

        if canonical_id is None:
            return "absent"

        # 2. Entidade existe — verificar se bate com query (longest-match lexical)
        normalized_query = _normalize_for_seed_match(query)
        canonical_name = canonical_names.get(canonical_id, "")
        for name in sorted_names:
            if len(name) < 3:
                continue
            pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
            if re.search(pattern, normalized_query):
                # algum nome do catálogo casou — verificar se é o gold
                matched_canonical = name_to_canon.get(name)
                if matched_canonical == canonical_id:
                    return "ok"
        # Forma do gold não bate
        # Verifica se canonical_name aparece na query exatamente
        if canonical_name in normalized_query:
            return "ok"
        # Existe mas forma diferente — verificar se é forma similar (paráfrase) ou só formato
        # Heuristic: se as palavras-chave do canonical estão na query, é miss_form (mesma raiz);
        # senão, miss_paraphrase
        canonical_tokens = set(re.findall(r"\w{3,}", canonical_name))
        query_tokens = set(re.findall(r"\w{3,}", normalized_query))
        # Se compartilham >=50% das palavras do canonical, é miss_form
        if canonical_tokens and len(canonical_tokens & query_tokens) / len(canonical_tokens) >= 0.5:
            return "miss_form"
        return "miss_paraphrase"

    # Aplica
    for gq in gold:
        gold_entity = gq.get("gold_answer_entity", "")
        gold_type = gq.get("gold_answer_type", "")
        gq["seed_coverage_status"] = find_seed_status(gq["query"], gold_entity, gold_type)
        gq["query_type"] = "local"
        gq["kg_version"] = DATASET_VERSION

    # Stats
    cov_dist = Counter(gq["seed_coverage_status"] for gq in gold)
    print(f"      seed_coverage_status: {dict(cov_dist)}")

    write_jsonl(out, gold)
    print(f"      wrote {len(gold)} local queries → {out.name}")
    return {"n_queries": len(gold), "coverage_distribution": dict(cov_dist)}


# ═══════════════════════════════════════════════════════════════════
# STEP 2: Multi-hop queries
# ═══════════════════════════════════════════════════════════════════

# Combinações de relações semanticamente complementares para multi-hop
COMPATIBLE_PATHS = [
    ("ESTABLISHED_BY", "APPLIED_IN"),      # principle → case → applied_in_case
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

MULTIHOP_PROMPT = """You are a legal AI assistant. Generate ONE natural English question that requires reasoning over the following 2-hop legal path. The question should be:
1. A single sentence ending with "?"
2. Phrased so that it requires connecting BOTH triples in the path to answer
3. NOT directly mention the entity types in the path
4. NOT be a simple lookup (must require multi-step reasoning)

Path:
- Triple 1: {s1} --{r1}--> {o1}
- Triple 2: {s2} --{r2}--> {o2}

Generate ONLY the question, no preamble or explanation."""


def step2_multi_hop(layer2: Path, out: Path, target_n: int = 50,
                     model: str = "gpt-4o-mini"):
    """Gera multi-hop queries a partir de pares de triplas conectadas."""
    print("[Step 2] Multi-hop queries...")

    triples = load_jsonl(layer2 / "clean_triples.jsonl")

    # Index: subject_canonical → list[triple]
    by_subject: dict[str, list] = defaultdict(list)
    by_object: dict[str, list] = defaultdict(list)
    for t in triples:
        by_subject[t["subject_canonical"]].append(t)
        by_object[t["object_canonical"]].append(t)

    # Find paths: t1.object → t2.subject (chain) where (t1.relation, t2.relation) is compatible
    rng = random.Random(SPLIT_SEED)
    candidate_paths = []
    for r1, r2 in COMPATIBLE_PATHS:
        # t1: any → x via r1; t2: x → any via r2
        t1_list = [t for t in triples if t["relation"] == r1]
        for t1 in t1_list:
            x = t1["object_canonical"]
            for t2 in by_subject.get(x, []):
                if t2["relation"] == r2 and t1["subject_canonical"] != t2["object_canonical"]:
                    candidate_paths.append((t1, t2))

    print(f"      candidate 2-hop paths: {len(candidate_paths)}")
    rng.shuffle(candidate_paths)
    candidate_paths = candidate_paths[:target_n * 3]  # 3x for filtering buffer

    if not candidate_paths:
        print("      no candidates, skipping")
        write_jsonl(out, [])
        return {"n_queries": 0}

    # Stratify by (r1, r2) to ensure diversity
    by_pattern: dict[tuple, list] = defaultdict(list)
    for p in candidate_paths:
        by_pattern[(p[0]["relation"], p[1]["relation"])].append(p)

    # Round-robin pick from patterns
    selected = []
    while len(selected) < target_n and any(by_pattern.values()):
        for key in list(by_pattern.keys()):
            if not by_pattern[key]:
                continue
            selected.append(by_pattern[key].pop())
            if len(selected) >= target_n:
                break

    print(f"      selected {len(selected)} paths "
          f"covering {len({(p[0]['relation'], p[1]['relation']) for p in selected})} patterns")

    # Generate queries via LLM
    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv(config.PROJECT_ROOT / ".env")
    client = OpenAI(timeout=30.0, max_retries=2)

    queries = []
    t0 = time.time()
    for i, (t1, t2) in enumerate(selected, 1):
        prompt = MULTIHOP_PROMPT.format(
            s1=t1["subject"], r1=t1["relation"], o1=t1["object"],
            s2=t2["subject"], r2=t2["relation"], o2=t2["object"],
        )
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=120,
                temperature=0.3,
            )
            q = resp.choices[0].message.content.strip().strip('"').strip()
            if not q.endswith("?"):
                continue
        except Exception as e:
            print(f"      [warn] {i}: {e}")
            continue

        gold_path = [
            {
                "subject": t1["subject"], "subject_canonical": t1["subject_canonical"],
                "relation": t1["relation"],
                "object": t1["object"], "object_canonical": t1["object_canonical"],
                "evidences": t1.get("evidences", [])[:2],
                "source_chunk_ids": t1.get("source_chunk_ids", [])[:5],
            },
            {
                "subject": t2["subject"], "subject_canonical": t2["subject_canonical"],
                "relation": t2["relation"],
                "object": t2["object"], "object_canonical": t2["object_canonical"],
                "evidences": t2.get("evidences", [])[:2],
                "source_chunk_ids": t2.get("source_chunk_ids", [])[:5],
            },
        ]
        queries.append({
            "query_id": f"mhq_{i:04d}",
            "query": q,
            "query_type": "multi_hop",
            "path_pattern": f"{t1['relation']}->{t2['relation']}",
            "gold_path": gold_path,
            "gold_chunk_ids": list(set(
                gold_path[0]["source_chunk_ids"] + gold_path[1]["source_chunk_ids"]
            )),
            "generation_model": model,
            "kg_version": DATASET_VERSION,
        })

        if i % 10 == 0:
            print(f"        {i}/{len(selected)} ({time.time()-t0:.0f}s)", flush=True)

    write_jsonl(out, queries)
    pat_dist = Counter(q["path_pattern"] for q in queries)
    print(f"      wrote {len(queries)} multi-hop queries")
    print(f"      pattern distribution: {dict(pat_dist)}")
    return {"n_queries": len(queries), "pattern_distribution": dict(pat_dist)}


# ═══════════════════════════════════════════════════════════════════
# STEP 3: Global queries (Algorithm 1)
# ═══════════════════════════════════════════════════════════════════

GLOBAL_QUERY_PROMPT = """You are an AI assistant generating high-level legal sensemaking questions for a knowledge graph benchmark, following the methodology of Edge et al., 2024 (Algorithm 1).

The corpus contains 16 PDFs covering constitutional law (US and EU), contracts, criminal law, and judicial review. The KG has 13 entity types (Case, Statute, Court, LegalPrinciple, LegalDoctrine, etc.) and 21 relation types (CITES, DEFINES, OVERRULED_BY, TRIGGERS_STANDARD, etc.).

For the persona and task below, generate exactly **{n_questions} high-level questions** that:

1. Require understanding of broad themes across the corpus (sensemaking).
2. Do NOT require retrieval of specific low-level facts (no specific case names, statute references).
3. Phrase questions in natural English, as a real legal professional would.

Persona: {persona_description}
Task: {task_description}

Output: a JSON object with key "questions" mapping to an array of {n_questions} question strings.

Example:
{{"questions": ["How does the corpus describe the evolution of strict scrutiny across constitutional cases?", ...]}}
"""

# Personas adapted to legal domain (paper §3.2 Algorithm 1)
PERSONAS = [
    {
        "id": "constitutional_judge",
        "description": (
            "A constitutional judge preparing a majority opinion. Seeks synthesis of "
            "applicable doctrine, evolution of constitutional standards, and cross-jurisdictional patterns."
        ),
    },
    {
        "id": "litigating_lawyer",
        "description": (
            "A litigating lawyer researching precedents for a case. Compares argumentative "
            "lines across cases, looks for circuit splits, and assesses doctrinal momentum."
        ),
    },
    {
        "id": "law_professor",
        "description": (
            "A constitutional law professor preparing a graduate seminar. Looks for thematic "
            "evolution, doctrinal tensions, and conceptual frameworks across the corpus."
        ),
    },
    {
        "id": "exam_student",
        "description": (
            "A law student reviewing for the OAB or bar exam. Wants thematic summaries by "
            "subject (e.g., due process, equal protection), key doctrines, and exception patterns."
        ),
    },
    {
        "id": "comparative_researcher",
        "description": (
            "A comparative law researcher contrasting US and EU constitutional jurisprudence. "
            "Looks for systemic differences, convergence patterns, and doctrinal borrowings."
        ),
    },
]

# Tasks per persona (5 each → 5 × 5 = 25 (persona,task) pairs)
TASKS_BY_PERSONA = {
    "constitutional_judge": [
        "Synthesize the evolution of strict scrutiny standards over time",
        "Identify doctrinal tensions in equal protection jurisprudence",
        "Map the relationship between fundamental rights and judicial scrutiny levels",
        "Compare due process applications across criminal vs civil contexts",
        "Assess the doctrinal impact of overruled cases on contemporary review",
    ],
    "litigating_lawyer": [
        "Find argumentative patterns supporting suspect classifications",
        "Track precedent chains around exceptions to constitutional rules",
        "Identify circuit splits and doctrinal conflicts in the corpus",
        "Map citation networks for landmark constitutional cases",
        "Compare reasoning across cases satisfying vs failing strict scrutiny",
    ],
    "law_professor": [
        "Trace doctrinal lineage of due process across cases and statutes",
        "Identify recurring themes in constitutional doctrine across documents",
        "Compare US and EU approaches to fundamental rights",
        "Map relationships between legal tests and the standards they trigger",
        "Identify thematic clusters around suspect classifications",
    ],
    "exam_student": [
        "Summarize main doctrines under equal protection",
        "Outline key exceptions to common law rules in the corpus",
        "List standards of review and when they apply",
        "Provide overview of judicial review principles",
        "Summarize landmark cases and their doctrinal contributions",
    ],
    "comparative_researcher": [
        "Compare US and EU approaches to constitutional review",
        "Identify doctrinal borrowings between US and EU jurisprudence",
        "Map the role of European Court of Justice in EU constitutional doctrine",
        "Compare proportionality test applications between US and EU contexts",
        "Identify systemic differences in fundamental rights protection",
    ],
}


def step3_global(out: Path, prompt_out: Path, n_questions_per_task: int = 5,
                  model: str = "gpt-4o-mini"):
    """Algorithm 1: K personas × N tasks × M questions = K×N×M queries."""
    print("[Step 3] Global queries (Algorithm 1)...")

    # Persist prompt template
    prompt_out.write_text(
        "# Global Query Generation Prompt (Algorithm 1)\n\n"
        "Adapted from Edge et al., 2024 §3.2 for legal domain.\n\n"
        f"Personas (K=5): {', '.join(p['id'] for p in PERSONAS)}\n\n"
        f"Tasks per persona (N=5): see TASKS_BY_PERSONA in build_layer5.py\n\n"
        f"Questions per (persona, task) (M={n_questions_per_task}): "
        f"K×N×M = {5*5*n_questions_per_task} total queries.\n\n"
        "## Prompt template\n\n"
        "```\n" + GLOBAL_QUERY_PROMPT + "\n```\n"
    )

    from openai import OpenAI
    from dotenv import load_dotenv
    load_dotenv(config.PROJECT_ROOT / ".env")
    client = OpenAI(timeout=30.0, max_retries=2)

    queries = []
    qid_counter = 0
    t0 = time.time()
    n_pairs = sum(len(tasks) for tasks in TASKS_BY_PERSONA.values())
    pair_i = 0

    for persona in PERSONAS:
        for task in TASKS_BY_PERSONA[persona["id"]]:
            pair_i += 1
            prompt = GLOBAL_QUERY_PROMPT.format(
                persona_description=persona["description"],
                task_description=task,
                n_questions=n_questions_per_task,
            )
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=600,
                    temperature=0.4,
                    response_format={"type": "json_object"},
                )
                obj = json.loads(resp.choices[0].message.content)
                qs = obj.get("questions", [])
            except Exception as e:
                print(f"      [warn] {persona['id']}/{task[:30]}: {e}")
                continue

            for q in qs[:n_questions_per_task]:
                qid_counter += 1
                queries.append({
                    "query_id": f"glq_{qid_counter:04d}",
                    "query": q.strip(),
                    "query_type": "global",
                    "persona": persona["id"],
                    "task": task,
                    "generation_model": model,
                    "kg_version": DATASET_VERSION,
                })
            print(f"        {pair_i}/{n_pairs} {persona['id']}/{task[:40]}: "
                  f"+{len(qs[:n_questions_per_task])} queries", flush=True)

    write_jsonl(out, queries)
    print(f"      wrote {len(queries)} global queries "
          f"({len(set(q['persona'] for q in queries))} personas, "
          f"{len(set(q['task'] for q in queries))} tasks)")
    return {"n_queries": len(queries), "n_personas": 5, "n_tasks_per_persona": 5,
            "n_questions_per_task": n_questions_per_task}


# ═══════════════════════════════════════════════════════════════════
# STEP 4: Splits (dev/test per benchmark)
# ═══════════════════════════════════════════════════════════════════

def _stratified_split(items: list, key_fn, dev_ratio: float, seed: int):
    """Split estratificado por key."""
    rng = random.Random(seed)
    by_key: dict = defaultdict(list)
    for item in items:
        by_key[key_fn(item)].append(item)
    dev = []
    test = []
    for k, group in by_key.items():
        rng.shuffle(group)
        n_dev = max(1, int(len(group) * dev_ratio)) if len(group) > 1 else 0
        dev.extend(group[:n_dev])
        test.extend(group[n_dev:])
    return dev, test


def step4_splits(local_path: Path, mh_path: Path, gl_path: Path,
                  splits_dir: Path):
    """dev/test splits separados por benchmark."""
    print("[Step 4] Splits...")

    config_data = {
        "seed": SPLIT_SEED,
        "strategies": {
            "local": "stratified by relation_type",
            "multi_hop": "stratified by path_pattern",
            "global": "stratified by persona",
        },
        "dev_ratios": {"local": 0.15, "multi_hop": 0.20, "global": 0.20},
    }

    # Local
    if local_path.exists():
        local = load_jsonl(local_path)
        dev, test = _stratified_split(local, lambda q: q["relation_type"], 0.15, SPLIT_SEED)
        write_jsonl(splits_dir / "local" / "dev_queries.jsonl", dev)
        write_jsonl(splits_dir / "local" / "test_queries.jsonl", test)
        print(f"      local:     dev={len(dev)}, test={len(test)}")
        config_data["local"] = {"n_dev": len(dev), "n_test": len(test)}

    # Multi-hop
    if mh_path.exists():
        mh = load_jsonl(mh_path)
        if mh:
            dev, test = _stratified_split(mh, lambda q: q["path_pattern"], 0.20, SPLIT_SEED)
            write_jsonl(splits_dir / "multi_hop" / "dev_queries.jsonl", dev)
            write_jsonl(splits_dir / "multi_hop" / "test_queries.jsonl", test)
            print(f"      multi_hop: dev={len(dev)}, test={len(test)}")
            config_data["multi_hop"] = {"n_dev": len(dev), "n_test": len(test)}

    # Global
    if gl_path.exists():
        gl = load_jsonl(gl_path)
        if gl:
            dev, test = _stratified_split(gl, lambda q: q["persona"], 0.20, SPLIT_SEED)
            write_jsonl(splits_dir / "global" / "dev_queries.jsonl", dev)
            write_jsonl(splits_dir / "global" / "test_queries.jsonl", test)
            print(f"      global:    dev={len(dev)}, test={len(test)}")
            config_data["global"] = {"n_dev": len(dev), "n_test": len(test)}

    write_json(splits_dir / "split_config.json", config_data)
    return config_data


# ═══════════════════════════════════════════════════════════════════
# STEP 5: Eval protocol (markdown estático)
# ═══════════════════════════════════════════════════════════════════

EVAL_PROTOCOL_TEMPLATE = """# Evaluation Protocol — Layer 5

This document specifies the evaluation protocols for the three benchmarks
in `legal_kg_v1`. Implementation references are provided so future researchers
can replicate.

## 1. Local queries

**Purpose**: gold-anchored factual questions, each derived from a single triple.

**Metrics**:

| Metric | Definition | Implementation |
|---|---|---|
| HR@k | Hit Rate at k: proportion of queries whose `gold_chunk_id` is in the top-k retrieved chunks | counted manually after retrieval |
| MRR | Mean Reciprocal Rank: 1 / rank of `gold_chunk_id` | counted manually after retrieval |
| Answer Relevance (AR) | LLM-judge score [0,1] of how well the generated answer addresses the query | TruLens `relevance_with_cot_reasons` |
| Context Relevance (CR) | LLM-judge score of the retrieved context's relevance to the query | TruLens `context_relevance_with_cot_reasons` |
| Groundedness (G) | LLM-judge score of how well the answer is grounded in the retrieved context | TruLens `groundedness_measure_with_cot_reasons` |

**Judge model**: GPT-4 (paper §V-C of LQ-RAG; supersedes our earlier GPT-4o use).

**Statistical analysis**: paired comparisons (same query across A/B/C configs) via paired t-test or Wilcoxon signed-rank. Effect-size > 5% on n=200 considered meaningful.

**`seed_coverage_status` field** allows separating retrieval failures by root cause:

- `ok`: gold entity detected as seed in the query → expected retrieval should succeed.
- `miss_form`: entity in graph but form doesn't match (e.g., "Article 6" vs "art 6 eu").
- `miss_paraphrase`: entity in graph but query paraphrases.
- `absent`: entity not in graph.

## 2. Multi-hop queries

**Purpose**: queries requiring 2-hop reasoning across the graph.

**Metrics**:

| Metric | Definition |
|---|---|
| Path-Hit@k | Both edges of `gold_path` are in the top-k retrieved chunks |
| Edge-Recall | Fraction of `gold_path` edges retrieved (single-edge ablation) |
| AR / CR / G | Same as local |

## 3. Global queries (sensemaking)

**Purpose**: high-level synthesis questions following Edge et al., 2024 §3.2 Algorithm 1.

**Protocol**: head-to-head pairwise comparison via LLM-as-judge (paper §3.3, §F.1).

For each pair of competing systems (A vs B), each query is scored on 4 criteria:

| Criterion | Definition |
|---|---|
| Comprehensiveness | How much detail does the answer cover? |
| Diversity | How varied are perspectives presented? |
| Empowerment | How well does the answer help the reader make informed judgments? |
| Directness | (control) How specifically and clearly does the answer address the question? |

**Evaluation prompt**: `eval_protocol_global_assessment_prompt.md` (literal from paper §F.1).

**Statistical protocol**:

- 5 replications per (query, criterion, pair) — mitigates LLM stochasticity.
- Majority vote across 5 replications gives ternary result (A wins / B wins / tie).
- Wilcoxon signed-rank with Holm-Bonferroni correction across criteria (paper §G).

**Claim-based metrics** (paper §5.2, simplified implementation in `scripts/eval_claims.py`):

- Comprehensiveness: average number of claims extracted per answer (LLM decomposition).
- Diversity: agglomerative clustering of claims with `complete` linkage and distance `1 - ROUGE-L F1`. Report at distance thresholds {0.5, 0.6, 0.7, 0.8}.

## 4. Reproducibility

All benchmarks are produced by `scripts/build_layer5.py`:

1. `--only local` — adds `seed_coverage_status` to existing 200 gold queries.
2. `--only multi_hop` — generates ~50 multi-hop queries via LLM (~$0.05).
3. `--only global` — Algorithm 1, 5×5×5 = 125 queries (~$0.10).
4. `--only splits` — dev/test splits, stratified, seed-fixed.
5. `--only protocol` — generates this document.

Splits are reproducible with `seed=42` (see `splits/split_config.json`).
"""


def step5_protocol(out: Path):
    print("[Step 5] Eval protocol...")
    out.write_text(EVAL_PROTOCOL_TEMPLATE)
    print(f"      wrote eval_protocol.md")


# ═══════════════════════════════════════════════════════════════════
# STEP 6: Human validation skeleton
# ═══════════════════════════════════════════════════════════════════

def step6_human_eval(layer4: Path, out_dir: Path, n_sample: int = 40):
    """Sample estratificado de community reports + template de anotação."""
    print("[Step 6] Human validation skeleton...")
    out_dir.mkdir(parents=True, exist_ok=True)

    reports = load_jsonl(layer4 / "community_reports.jsonl")
    # Stratified by level + size bucket
    by_bucket: dict = defaultdict(list)
    for r in reports:
        n_nodes = len(r.get("node_ids", []))
        if n_nodes < 5:
            bucket = "small"
        elif n_nodes < 20:
            bucket = "medium"
        else:
            bucket = "large"
        by_bucket[(r["level"], bucket)].append(r)

    rng = random.Random(SPLIT_SEED)
    samples = []
    per_bucket = max(1, n_sample // len(by_bucket))
    for key, group in by_bucket.items():
        rng.shuffle(group)
        samples.extend(group[:per_bucket])
    samples = samples[:n_sample]

    # Output samples (sem score; só template)
    annotation_items = []
    for r in samples:
        annotation_items.append({
            "community_id": r["community_id"],
            "level": r["level"],
            "title": r.get("title", ""),
            "summary": r.get("summary", ""),
            "rating_llm": r.get("rating", 0.0),
            "n_nodes": len(r.get("node_ids", [])),
            "n_edges": len(r.get("edge_ids", [])),
            "n_findings": len(r.get("findings", [])),
            "annotations": {  # placeholder fields
                "grounding": None,        # 1-5
                "coverage": None,         # 1-5
                "hallucination": None,    # bool
                "clarity": None,          # 1-5
                "annotator_id": None,
                "notes": "",
            },
        })
    write_jsonl(out_dir / "samples.jsonl", annotation_items)

    template = """# Community Report Human Annotation Template

## Instructions

You will evaluate {n_sample} community reports from the legal knowledge graph
(stratified sample across levels and sizes).

For each report in `samples.jsonl`, fill in the `annotations` field with your
evaluation. Each report has 4 dimensions:

### Dimensions

1. **Grounding** (scale 1-5): Are the findings supported by the cited evidence?
   - 1: most claims unsupported
   - 3: partially supported, some unverified claims
   - 5: all claims clearly grounded in cited entities/relationships/chunks

2. **Coverage** (scale 1-5): Does the report cover the main aspects of the community?
   - 1: missing key concepts
   - 3: covers most but misses some
   - 5: comprehensive, all major themes covered

3. **Hallucination** (boolean): Are there claims that cannot be verified against the data?
   - true: at least one unverifiable claim
   - false: all claims verifiable

4. **Clarity** (scale 1-5): Is the report comprehensible?
   - 1: confusing or contradictory
   - 5: clear, well-structured, easy to read

## How to annotate

1. Open `samples.jsonl` for the sample to annotate.
2. For each item, look up the full report in
   `data/releases/legal_kg_v1/layer4_graphrag/community_reports.jsonl` by
   `community_id`.
3. Cross-reference findings' `[Data: Entities (...); Relationships (...); Chunks (...)]`
   against `nodes_enriched.jsonl`, `edges_enriched.jsonl`, and `chunks.jsonl`.
4. Fill the `annotations` object in `samples.jsonl`.
5. Save your annotated copy as `annotations_<your_id>.jsonl`.

## Aggregation

After 2-3 annotators complete, run:

```python
# Compute inter-annotator agreement
# Fleiss's κ if 3+ annotators, simple agreement if 2
```

Report agreement statistics + summary distributions in `agreement_report.md`.
""".format(n_sample=len(annotation_items))

    (out_dir / "annotation_template.md").write_text(template)

    print(f"      wrote {len(annotation_items)} samples + annotation_template.md")
    return {"n_samples": len(annotation_items)}


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    global DATASET_VERSION, RELEASE_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", default=None)
    parser.add_argument("--dataset-version", default=DATASET_VERSION)
    parser.add_argument("--gold-path",
                        default=str(config.PROCESSED_DIR / "gold_queries.jsonl"))
    parser.add_argument("--only", choices=[
        "local", "multi_hop", "global", "splits", "protocol", "human_eval",
    ])
    parser.add_argument("--skip", nargs="+", default=[])
    parser.add_argument("--multi-hop-target", type=int, default=50)
    parser.add_argument("--global-questions-per-task", type=int, default=5)
    parser.add_argument("--human-eval-sample", type=int, default=40)
    parser.add_argument("--model", default="gpt-4o-mini")
    args = parser.parse_args()

    DATASET_VERSION = args.dataset_version
    RELEASE_DIR = config.PROJECT_ROOT / "data" / "releases" / DATASET_VERSION
    release = Path(args.release_dir) if args.release_dir else RELEASE_DIR
    layer2 = release / "layer2_clean"
    layer3 = release / "layer3_enriched"
    layer4 = release / "layer4_graphrag"
    layer5 = release / "layer5_benchmarks"
    layer5.mkdir(parents=True, exist_ok=True)

    steps = ["local", "multi_hop", "global", "splits", "protocol", "human_eval"]
    if args.only:
        steps = [args.only]
    else:
        steps = [s for s in steps if s not in args.skip]

    if "local" in steps:
        step1_local(Path(args.gold_path), layer2, layer3,
                     layer5 / "local_queries.jsonl")
    if "multi_hop" in steps:
        step2_multi_hop(layer2, layer5 / "multi_hop_queries.jsonl",
                         target_n=args.multi_hop_target, model=args.model)
    if "global" in steps:
        step3_global(layer5 / "global_queries.jsonl",
                      layer5 / "global_query_generation_prompt.md",
                      n_questions_per_task=args.global_questions_per_task,
                      model=args.model)
    if "splits" in steps:
        step4_splits(
            layer5 / "local_queries.jsonl",
            layer5 / "multi_hop_queries.jsonl",
            layer5 / "global_queries.jsonl",
            layer5 / "splits",
        )
    if "protocol" in steps:
        step5_protocol(layer5 / "eval_protocol.md")
    if "human_eval" in steps:
        step6_human_eval(layer4, layer5 / "human_validation",
                          n_sample=args.human_eval_sample)

    print(f"\nLayer 5 build complete: {layer5}")


if __name__ == "__main__":
    main()
