"""
Geração de queries sintéticas com gold-standard ancorado em triples do KG.

Para cada triple T = (subject, relation, object) originado de um chunk C, o
LLM gera uma pergunta natural em inglês sobre T. O gold chunk é C — pois,
por construção, C foi a fonte textual do triple.

Amostragem estratificada por relação pra garantir cobertura das 20 relações
(sem dominância das duas mais frequentes — CITES e REFERENCES_STATUTE).

Uso:
    python -m src.evaluation.gold_query_generator --queries-per-relation 10
    python -m src.evaluation.gold_query_generator --total 200
"""
import argparse
import hashlib
import json
import logging
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import config
from src.extraction.triple_extractor import QuotaExceededError, _is_quota_error
from src.rag.llm_client import get_llm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Silencia warnings do pypdf (chunks metadata load)
logging.getLogger("pypdf").setLevel(logging.ERROR)


# ═══════════════════════════════════════════════════════════════
# Prompts por relação
# ═══════════════════════════════════════════════════════════════

# Guia de estilo pra queries: naturais (não técnicas), testam conhecimento
# factual sobre o triple. Quando ambíguo, instruir a não revelar a resposta.

PROMPT_TEMPLATE = """You are helping build an evaluation benchmark for legal information retrieval.

Given a structured legal fact extracted from a legal textbook, generate ONE natural English question that a law student or practitioner would ask, whose answer requires retrieving this fact.

## STRUCTURED FACT
Subject:  [{subject_type}] {subject}
Relation: {relation}
Object:   [{object_type}] {object}
Evidence excerpt: "{evidence}"

## INSTRUCTIONS
1. Produce ONE question (a single sentence ending with "?")
2. The question should be natural and domain-appropriate — as if asked in a study or research context
3. The question must NOT reveal the answer. For example:
   - Bad: "Did Korematsu establish strict scrutiny?" (leading)
   - Good: "Which case established strict scrutiny?"
4. The question should be ANSWERABLE from the fact. If the relation points from X to Y, the query can ask about either (which X ...? / what Y does X ...?), pick whichever is more natural.
5. Avoid meta-references (no "according to the text", "based on the fact")
6. Max 25 words

## OUTPUT FORMAT
Return ONLY the question, nothing else. No quotes, no markdown, no explanation.

## YOUR QUESTION
"""


# ═══════════════════════════════════════════════════════════════
# Dataclass
# ═══════════════════════════════════════════════════════════════

@dataclass
class GoldQuery:
    query_id: str
    query: str
    gold_chunk_id: str
    gold_answer_entity: str       # nome da entidade-resposta (subject ou object)
    gold_answer_type: str         # tipo do answer entity
    source_triple: dict
    relation_type: str
    generation_model: str
    generation_time: float = 0.0


# ═══════════════════════════════════════════════════════════════
# Sampling estratificado
# ═══════════════════════════════════════════════════════════════

def stratified_sample(
    triples: list,
    queries_per_relation: int,
    total: int = None,
    seed: int = 42,
) -> list:
    """
    Amostra triples estratificados por relação.

    - Se `queries_per_relation` fornecido: N por cada relação (ou todos se <N)
    - Se `total` fornecido: distribui proporcional à freq das relações

    Filtra triples cujo source_chunk_id referencia um chunk válido.
    """
    rng = random.Random(seed)
    by_rel = defaultdict(list)
    for t in triples:
        if not t.get("source_chunk_id"):
            continue
        # Evitar triples com entidades triviais como answer
        if len(t["subject"]) < 3 or len(t["object"]) < 3:
            continue
        by_rel[t["relation"]].append(t)

    sampled = []
    if total is not None:
        # Proporcional às frequências
        rel_counts = {r: len(ts) for r, ts in by_rel.items()}
        total_avail = sum(rel_counts.values())
        for rel, pool in by_rel.items():
            n = max(1, round(total * rel_counts[rel] / total_avail))
            rng.shuffle(pool)
            sampled.extend(pool[:n])
        rng.shuffle(sampled)
        sampled = sampled[:total]
    else:
        for rel, pool in by_rel.items():
            rng.shuffle(pool)
            n = min(queries_per_relation, len(pool))
            sampled.extend(pool[:n])

    return sampled


# ═══════════════════════════════════════════════════════════════
# Geração via LLM
# ═══════════════════════════════════════════════════════════════

def decide_answer_entity(triple: dict) -> tuple[str, str]:
    """
    Dada a natureza de cada relação, decide qual end (subject ou object)
    é a "answer entity" mais natural da query.

    Convenção: a query pergunta SOBRE o subject; o object é a answer.
    Exceção: relações onde subject é metadata (DocChunk) — answer é object.
    """
    # DocChunk como subject (CITES, REFERENCES_STATUTE determinísticos):
    # answer é sempre o object (Case ou Statute)
    if triple["subject_type"] == "DocChunk":
        return triple["object"], triple["object_type"]
    # Demais: answer é o object (semanticamente o "alvo" da relação)
    return triple["object"], triple["object_type"]


def generate_query_for_triple(triple: dict, llm, model_name: str) -> GoldQuery | None:
    """Gera uma query via LLM para um triple. None se falhar."""
    prompt = PROMPT_TEMPLATE.format(
        subject=triple["subject"],
        subject_type=triple["subject_type"],
        relation=triple["relation"],
        object=triple["object"],
        object_type=triple["object_type"],
        evidence=triple.get("evidence", "")[:200],
    )

    t0 = time.time()
    response = llm.generate(prompt, max_tokens=80).strip()
    gen_time = time.time() - t0

    # Sanitizar: pegar só a primeira linha, descartar markdown/quotes
    response = response.strip().strip('"').strip("'")
    response = response.split("\n")[0].strip()

    if not response or "?" not in response or len(response) < 10:
        return None

    answer_name, answer_type = decide_answer_entity(triple)

    # ID determinístico do triple
    key = f"{triple['source_chunk_id']}:{triple['subject']}:{triple['relation']}:{triple['object']}"
    qid = hashlib.md5(key.encode()).hexdigest()[:10]

    return GoldQuery(
        query_id=f"gq_{qid}",
        query=response,
        gold_chunk_id=triple["source_chunk_id"],
        gold_answer_entity=answer_name,
        gold_answer_type=answer_type,
        source_triple=triple,
        relation_type=triple["relation"],
        generation_model=model_name,
        generation_time=gen_time,
    )


# ═══════════════════════════════════════════════════════════════
# Pipeline
# ═══════════════════════════════════════════════════════════════

def load_previous(output_file: Path) -> set[str]:
    """Retorna set de query_ids já gerados (resume automático)."""
    if not output_file.exists():
        return set()
    ids = set()
    for line in output_file.read_text().strip().split("\n"):
        if line:
            ids.add(json.loads(line)["query_id"])
    return ids


def run(
    triples_file: Path,
    output_file: Path,
    llm_backend: str,
    llm_model: str | None,
    queries_per_relation: int | None,
    total: int | None,
    seed: int,
) -> dict:
    triples = [json.loads(l) for l in triples_file.read_text().strip().split("\n") if l]
    logger.info(f"Carregados {len(triples)} triples")

    sampled = stratified_sample(
        triples,
        queries_per_relation=queries_per_relation or 10,
        total=total,
        seed=seed,
    )
    logger.info(f"Amostrados {len(sampled)} triples pra geração de queries")

    # Distribuição de sampled por relação
    dist = defaultdict(int)
    for t in sampled:
        dist[t["relation"]] += 1
    for r, n in sorted(dist.items(), key=lambda x: -x[1]):
        logger.info(f"  {r:<25s} {n:>4d}")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    already_done = load_previous(output_file)
    if already_done:
        logger.info(f"[RESUME] {len(already_done)} queries já geradas, pulando.")

    llm_kwargs = {"model": llm_model} if llm_model else {}
    llm = get_llm(llm_backend, **llm_kwargs)
    model_label = llm_model or llm_backend

    generated = []
    failures = 0
    quota_stopped = False

    # Append mode — resume funciona
    with open(output_file, "a") as f:
        for i, triple in enumerate(sampled, 1):
            # Gera ID determinístico pra dedup
            key = f"{triple['source_chunk_id']}:{triple['subject']}:{triple['relation']}:{triple['object']}"
            qid = f"gq_{hashlib.md5(key.encode()).hexdigest()[:10]}"
            if qid in already_done:
                continue

            try:
                gq = generate_query_for_triple(triple, llm, model_label)
            except Exception as e:
                if _is_quota_error(e):
                    logger.error(f"🛑 QUOTA EXCEEDED em {i}/{len(sampled)} — parando")
                    quota_stopped = True
                    break
                logger.warning(f"[{i}/{len(sampled)}] Erro: {e}")
                failures += 1
                continue

            if gq is None:
                failures += 1
                continue

            f.write(json.dumps(asdict(gq), ensure_ascii=False) + "\n")
            f.flush()
            generated.append(gq)

            if i % 10 == 0 or i == len(sampled):
                logger.info(
                    f"[{i}/{len(sampled)}] {len(generated)} geradas, "
                    f"{failures} falhas"
                )

    # Amostras no output
    if generated:
        logger.info(f"\n{'='*70}")
        logger.info("AMOSTRA de queries geradas:")
        for gq in random.Random(1).sample(generated, min(5, len(generated))):
            logger.info(f"  [{gq.relation_type}] {gq.query}")
            logger.info(f"    gold: {gq.gold_answer_type}:{gq.gold_answer_entity}  (chunk {gq.gold_chunk_id})")

    stats = {
        "total_sampled": len(sampled),
        "generated_this_run": len(generated),
        "failures": failures,
        "quota_stopped": quota_stopped,
        "output_file": str(output_file),
        "model": model_label,
    }
    logger.info(f"\n{json.dumps(stats, indent=2)}")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gerador de queries gold")
    _V3 = config.PROJECT_ROOT / "data" / "releases" / "legal_kg_v3"
    parser.add_argument("--triples-file",
                        default=str(_V3 / "layer1_raw" / "raw_triples.jsonl"))
    parser.add_argument("--output",
                        default=str(_V3 / "layer5_benchmarks" / "gold_queries.jsonl"))
    parser.add_argument("--llm-backend",
                        choices=["mock", "openai", "anthropic", "api"],
                        default="openai")
    parser.add_argument("--llm-model", default="gpt-4o-mini")
    # Sampling
    parser.add_argument("--queries-per-relation", type=int, default=None,
                        help="N queries por tipo de relação (estratificação uniforme)")
    parser.add_argument("--total", type=int, default=None,
                        help="Total de queries (estratificação proporcional)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.queries_per_relation is None and args.total is None:
        args.queries_per_relation = 10

    run(
        triples_file=Path(args.triples_file),
        output_file=Path(args.output),
        llm_backend=args.llm_backend,
        llm_model=args.llm_model,
        queries_per_relation=args.queries_per_relation,
        total=args.total,
        seed=args.seed,
    )
