"""
Etapa 6: pairwise LLM-as-judge sobre global queries.

Implementação fiel ao paper Edge et al. §F.1 (Relative Assessment Prompt) +
§F.2 (Critérios). Compara duas respostas para a mesma query em 4 critérios:

- Comprehensiveness
- Diversity
- Empowerment
- Directness (control)

Cada (par × critério × query) é avaliado N vezes (default N=3 para dev,
5 para test) e o resultado final é voto majoritário.

Uso:
    python scripts/exp_etapa6_pairwise_judge.py --split dev --reps 3
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


# Paper §F.1 + §F.2 literais
PAIRWISE_PROMPT = """---Role---

You are a helpful assistant responsible for grading two answers to a question that are provided by two different people.

---Goal---

Given a question and two answers (Answer 1 and Answer 2), assess which answer is better according to the following measure:

{criteria}

Your assessment should include two parts:
- Winner: either 1 (if Answer 1 is better) and 2 (if Answer 2 is better) or 0 if they are fundamentally similar and the differences are immaterial.
- Reasoning: a short explanation of why you chose the winner with respect to the measure described above.

Format your response as a JSON object with the following structure:
{{"winner": <1, 2, or 0>, "reasoning": "Answer 1/2 is better because <your reasoning>."}}

---Question---

{question}

---Answer 1---

{answer1}

---Answer 2---

{answer2}

Assess which answer is better according to the following measure:

{criteria}

Output:"""


CRITERIA = {
    "comprehensiveness": (
        "How much detail does the answer provide to cover all the aspects and details of the "
        "question? A comprehensive answer should be thorough and complete, without being redundant "
        "or irrelevant. For example, if the question is 'What are the benefits and drawbacks of "
        "nuclear energy?', a comprehensive answer would provide both the positive and negative "
        "aspects of nuclear energy, such as its efficiency, environmental impact, safety, cost, etc. "
        "A comprehensive answer should not leave out any important points or provide irrelevant "
        "information. For example, an incomplete answer would only provide the benefits of nuclear "
        "energy without describing the drawbacks, or a redundant answer would repeat the same "
        "information multiple times."
    ),
    "diversity": (
        "How varied and rich is the answer in providing different perspectives and insights on "
        "the question? A diverse answer should be multi-faceted and multi-dimensional, offering "
        "different viewpoints and angles on the question. For example, if the question is 'What "
        "are the causes and effects of climate change?', a diverse answer would provide different "
        "causes and effects of climate change, such as greenhouse gas emissions, deforestation, "
        "natural disasters, biodiversity loss, etc. A diverse answer should also provide different "
        "sources and evidence to support the answer. For example, a single-source answer would "
        "only cite one source or evidence, or a biased answer would only provide one perspective "
        "or opinion."
    ),
    "empowerment": (
        "How well does the answer help the reader understand and make informed judgements about "
        "the topic without being misled or making fallacious assumptions. Evaluate each answer on "
        "the quality of answer as it relates to clearly explaining and providing reasoning and "
        "sources behind the claims in the answer."
    ),
    "directness": (
        "How specifically and clearly does the answer address the question? A direct answer "
        "should provide a clear and concise answer to the question. For example, if the question "
        "is 'What is the capital of France?', a direct answer would be 'Paris'. A direct answer "
        "should not provide any irrelevant or unnecessary information that does not answer the "
        "question. For example, an indirect answer would be 'The capital of France is located on "
        "the river Seine'."
    ),
}


def judge_one(client, question: str, answer_a: str, answer_b: str,
               criterion_name: str, model: str = "gpt-4o-mini",
               randomize_order: bool = False, seed: int = None) -> dict:
    """Single pairwise judgment.

    If randomize_order=True, escolhe randomly se label_a vai como Answer 1 ou Answer 2.
    Retorna winner mapeado para o LABEL ORIGINAL (não para 1/2 do prompt).

    Returns: {
        "winner_label": "a" | "b" | "tie",
        "winner_int_in_prompt": 1 | 2 | 0,
        "order": "a_first" | "b_first",
        "reasoning": str,
    }
    """
    import random
    rng = random.Random(seed) if seed is not None else random
    if randomize_order and rng.random() < 0.5:
        ans1, ans2 = answer_b, answer_a
        order = "b_first"  # answer_b apresentado como Answer 1
    else:
        ans1, ans2 = answer_a, answer_b
        order = "a_first"

    prompt = PAIRWISE_PROMPT.format(
        question=question,
        answer1=ans1[:3000],
        answer2=ans2[:3000],
        criteria=CRITERIA[criterion_name],
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=400,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
        out = json.loads(resp.choices[0].message.content)
        winner_in_prompt = int(out.get("winner", 0))
        # Map back to original labels
        if winner_in_prompt == 0:
            winner_label = "tie"
        elif (winner_in_prompt == 1 and order == "a_first") or \
             (winner_in_prompt == 2 and order == "b_first"):
            winner_label = "a"
        else:
            winner_label = "b"
        return {
            "winner_label": winner_label,
            "winner_in_prompt": winner_in_prompt,
            "order": order,
            "reasoning": out.get("reasoning", "")[:300],
        }
    except Exception as e:
        return {"winner_label": "tie", "winner_in_prompt": 0,
                "order": order, "reasoning": f"ERROR: {str(e)[:120]}",
                "error": True}


def aggregate_majority(judgments: list) -> dict:
    """Majority vote across reps. Returns winner + tie-breaker info.

    Espera judgments com chave "winner_label" ('a' | 'b' | 'tie').
    """
    counts = Counter(j.get("winner_label", "tie") for j in judgments)
    winner_label, n_votes = counts.most_common(1)[0]
    # Convert to int for compat: a=1, b=2, tie=0
    winner_int = {"a": 1, "b": 2, "tie": 0}.get(winner_label, 0)
    # Order analysis: how many judgments swapped order?
    n_b_first = sum(1 for j in judgments if j.get("order") == "b_first")
    return {
        "winner": winner_int,  # 1=a, 2=b, 0=tie
        "winner_label": winner_label,
        "vote_distribution": {k: v for k, v in counts.items()},
        "n_reps": len(judgments),
        "n_swapped_order": n_b_first,
        "agreement_ratio": n_votes / len(judgments),
        "judgments": judgments,
    }


def pairwise_compare(client, question: str, label_a: str, answer_a: str,
                       label_b: str, answer_b: str, reps: int,
                       criteria_list: list, model: str,
                       randomize_order: bool = False,
                       length_control_chars: int = None,
                       seed: int = None) -> dict:
    """All criteria × reps for a single pair on a single query.

    Returns: {criterion: {winner_label, vote_distribution, ...}}
    """
    if length_control_chars is not None:
        # Truncate the longer answer to match the shorter (or to a cap)
        target_len = min(len(answer_a), len(answer_b), length_control_chars)
        answer_a = answer_a[:target_len]
        answer_b = answer_b[:target_len]

    out = {}
    for crit in criteria_list:
        rep_judgments = []
        for r in range(reps):
            rep_seed = (seed * 31 + r) if seed is not None else None
            j = judge_one(client, question, answer_a, answer_b, crit, model,
                          randomize_order=randomize_order, seed=rep_seed)
            j["rep"] = r
            rep_judgments.append(j)
        out[crit] = aggregate_majority(rep_judgments)
    return out


def summarize(pair_results: list, criteria_list: list) -> dict:
    """Compute win-rate per criterion + binomial 95% CI across all queries."""
    from math import sqrt
    summary = {}
    for crit in criteria_list:
        win_dist = Counter()
        for q in pair_results:
            label = q["criteria"][crit].get("winner_label", "tie")
            # backwards compat
            if label not in {"a", "b", "tie"}:
                w = q["criteria"][crit].get("winner", 0)
                label = {0: "tie", 1: "a", 2: "b"}.get(w, "tie")
            win_dist[label] += 1
        n_total = sum(win_dist.values())
        wins_a = win_dist.get("a", 0)
        wins_b = win_dist.get("b", 0)
        ties = win_dist.get("tie", 0)
        # Binomial CI for win_rate_b (Wilson 95%)
        if n_total:
            p = wins_b / n_total
            z = 1.96
            denom = 1 + z * z / n_total
            center = (p + z * z / (2 * n_total)) / denom
            half = z * sqrt(p * (1 - p) / n_total + z * z / (4 * n_total ** 2)) / denom
            ci_lo = max(0, center - half)
            ci_hi = min(1, center + half)
        else:
            ci_lo = ci_hi = float("nan")
        summary[crit] = {
            "n_queries": n_total,
            "wins_a": wins_a,
            "wins_b": wins_b,
            "ties": ties,
            # backward compat aliases
            "wins_1": wins_a,
            "wins_2": wins_b,
            "win_rate_a": wins_a / n_total if n_total else 0,
            "win_rate_b": wins_b / n_total if n_total else 0,
            "win_rate_2": wins_b / n_total if n_total else 0,
            "win_rate_b_ci95": [ci_lo, ci_hi],
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--reps", type=int, default=3,
                        help="Replications per (criterion, query, pair). 5 for paper-fidelity.")
    parser.add_argument("--judge-model", default="gpt-4o-mini")
    parser.add_argument("--criteria", nargs="+",
                        default=["comprehensiveness", "diversity", "empowerment", "directness"])
    parser.add_argument("--randomize-order", action="store_true",
                        help="Randomize whether label_a or label_b appears as Answer 1 in prompt (mitigates order bias)")
    parser.add_argument("--length-control-chars", type=int, default=None,
                        help="Truncate both answers to min(len_a, len_b, this) to control for length bias")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for randomization")
    parser.add_argument("--input-dir", default=None,
                        help="Default uses results/graphrag_comparison/")
    parser.add_argument("--output-suffix", default="",
                        help="Suffix for output file (e.g. '_randomized')")
    args = parser.parse_args()

    out_dir = Path(args.input_dir) if args.input_dir else config.PROJECT_ROOT / "results" / "graphrag_comparison"
    in_path = out_dir / f"global_{args.split}_v1.json"
    if not in_path.exists():
        print(f"ERROR: {in_path} not found. Run exp_etapa6_global_v1.py first.")
        sys.exit(1)

    data = json.loads(in_path.read_text())

    # Build per-query lookup of (label, response) for each available variant
    per_query: dict = defaultdict(dict)  # query_id → {label: response}
    for label, payload in data.items():
        for r in payload["rows"]:
            per_query[r["query_id"]][label] = {
                "response": r["response"],
                "query": r["query"],
            }

    # Pairs to evaluate (only if both variants available)
    available = list(data.keys())
    pairs = []
    if "A1_global" in available and "D_global" in available:
        pairs.append(("A1_global", "D_global"))
    print(f"Pairs: {pairs}")
    if not pairs:
        print("No pairs to compare.")
        return

    from openai import OpenAI
    client = OpenAI(timeout=60.0, max_retries=2)

    pair_results: dict = {}

    for label1, label2 in pairs:
        pair_key = f"{label1}__vs__{label2}"
        print(f"\n{'='*60}\n  PAIR: {pair_key}\n{'='*60}")

        results_per_query = []
        # Iterate query_ids that have BOTH labels
        eligible = [qid for qid, vs in per_query.items()
                    if label1 in vs and label2 in vs]
        print(f"  Queries with both: {len(eligible)}")
        n_judgments = len(eligible) * len(args.criteria) * args.reps
        print(f"  Total judgments: {n_judgments}")

        t0 = time.time()
        for i, qid in enumerate(eligible, 1):
            entry1 = per_query[qid][label1]
            entry2 = per_query[qid][label2]
            crits = pairwise_compare(
                client, entry1["query"], label1, entry1["response"],
                label2, entry2["response"], args.reps, args.criteria,
                args.judge_model,
                randomize_order=args.randomize_order,
                length_control_chars=args.length_control_chars,
                seed=args.seed * 1000 + i,
            )
            results_per_query.append({
                "query_id": qid,
                "query": entry1["query"][:200],
                "len_a_chars": len(entry1["response"]),
                "len_b_chars": len(entry2["response"]),
                "criteria": crits,
            })
            if i % 5 == 0 or i == len(eligible):
                # Progress
                avg_time_per_q = (time.time() - t0) / i
                eta = avg_time_per_q * (len(eligible) - i)
                print(f"  {i}/{len(eligible)} ({time.time()-t0:.0f}s) "
                      f"ETA {eta:.0f}s", flush=True)

        pair_results[pair_key] = {
            "label1": label1, "label2": label2,
            "label_a": label1, "label_b": label2,
            "n_queries": len(eligible),
            "n_reps_per_judgment": args.reps,
            "criteria": args.criteria,
            "judge_model": args.judge_model,
            "randomize_order": args.randomize_order,
            "length_control_chars": args.length_control_chars,
            "seed": args.seed,
            "summary": summarize(results_per_query, args.criteria),
            "per_query": results_per_query,
        }

        # Print summary table
        print(f"\n  Summary {pair_key}:")
        s = pair_results[pair_key]["summary"]
        print(f"    {'Criterion':<20} {'wins_a':>8} {'wins_b':>8} {'ties':>6} "
              f"{'wr_b':>7} {'CI95':>18}")
        for crit in args.criteria:
            cs = s[crit]
            ci_lo, ci_hi = cs.get("win_rate_b_ci95", [0, 0])
            print(f"    {crit:<20} {cs['wins_a']:>8} {cs['wins_b']:>8} "
                  f"{cs['ties']:>6} {cs['win_rate_b']*100:>5.0f}% "
                  f"[{ci_lo*100:>3.0f}%,{ci_hi*100:>3.0f}%]")

    # Save
    suffix = args.output_suffix
    out_path = out_dir / f"pairwise_{args.split}_v1{suffix}.json"
    out_path.write_text(json.dumps(pair_results, indent=2, ensure_ascii=False))
    print(f"\nResultados: {out_path}")


if __name__ == "__main__":
    main()
