"""Roda validação forte (Claude Sonnet 4.6) sobre `validation_sample.jsonl`.

Para cada item:
- local/multihop:
    Apresenta a query, os 2 candidatos (A1 vs C) e os chunks de contexto.
    Pede preferência (A1/C/tie), correctness (1-5), groundedness (1-5),
    hallucination flag (bool) e reasoning curto.
- global:
    Apresenta a query e os 2 candidatos (A1_global vs D_global).
    Pede preferências para os 4 critérios (comprehensiveness, diversity,
    empowerment, directness), agreement_with_v2_judge (bool), reasoning.

Saídas:
- strong_judge_validation.jsonl  (mesmo schema, com `expected.*` preenchido)
- strong_judge_validation.md     (relatório com tabelas: agreement, prefs)
- strong_judge_validation.json   (resumo estruturado para statistical use)

Pré-requisito:
- env var ANTHROPIC_API_KEY
- pacote `anthropic`

Uso:
    python scripts/exp_etapa9_strong_judge_validation.py \\
        --input-dir results/graphrag_comparison/v4_submission \\
        --judge-model claude-sonnet-4-6 \\
        --max-items 60
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


LOCAL_PROMPT = """You are an expert legal-RAG evaluator. Compare two answers \
to a legal question and report your judgment in strict JSON.

# Question
{query}

# Context chunks
{chunks}

# Answer A (system: A1_bm25_vector)
{response_a}

# Answer C (system: {candidate_label})
{response_c}

Evaluate against the chunks above (treat them as the only ground truth). \
Return exactly this JSON object — no prose before or after:

{{
  "preference": "A" | "C" | "tie",
  "correctness_a": 1-5,
  "correctness_c": 1-5,
  "groundedness_a": 1-5,
  "groundedness_c": 1-5,
  "hallucination_a": true | false,
  "hallucination_c": true | false,
  "reasoning": "<= 2 sentences"
}}"""


GLOBAL_PROMPT = """You are an expert legal-RAG evaluator. Compare two answers \
to an open-ended legal sense-making question. Return your judgment in strict JSON.

# Question
{query}

# Answer 1 (system: {label_a})
{response_a}

# Answer 2 (system: {label_b})
{response_b}

Evaluate the two answers across four criteria. Return exactly this JSON object:

{{
  "preference_comprehensiveness": "1" | "2" | "tie",
  "preference_diversity": "1" | "2" | "tie",
  "preference_empowerment": "1" | "2" | "tie",
  "preference_directness": "1" | "2" | "tie",
  "agreement_with_v2_judge": true | false,
  "reasoning": "<= 2 sentences"
}}

Note: the cheap v2 judge (gpt-4o-mini) reported its preference for each \
criterion in the supplied data; set `agreement_with_v2_judge` to true if \
your majority preference across the four criteria matches the cheap judge's \
majority preference."""


JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def call_claude(client, model: str, prompt: str, max_tokens: int = 800) -> dict:
    msg = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in msg.content if b.type == "text")
    m = JSON_BLOCK_RE.search(text)
    if not m:
        raise ValueError(f"no JSON in response: {text[:300]}")
    return json.loads(m.group(0))


def fmt_chunks(chunks: list[dict]) -> str:
    if not chunks:
        return "(no chunks supplied)"
    out = []
    for c in chunks[:5]:
        text = c.get("text") or ""
        if text:
            out.append(f"- [chunk] {text[:600]}")
    return "\n".join(out) if out else "(no chunk text persisted)"


def lookup_response_and_chunks(input_dir: Path, benchmark: str, query_id: str,
                                  system_key: str) -> tuple[str, list[dict]]:
    """Lookup response + chunks from the test JSON for a given system_key."""
    fn_map = {"local": "local_test_v1.json", "multihop": "multihop_test_v1.json"}
    if benchmark not in fn_map:
        return "", []
    path = input_dir / fn_map[benchmark]
    if not path.exists():
        return "", []
    data = json.loads(path.read_text())
    sys_obj = data.get(system_key) or {}
    for r in sys_obj.get("rows", []):
        if r.get("query_id") == query_id:
            return r.get("response", ""), r.get("context_chunks") or []
    return "", []


def evaluate_local(client, model: str, item: dict, input_dir: Path,
                    candidate_system: str = "C_plus_kg_prose_facts_v1") -> dict:
    # Default: use sample's persisted A1 and candidate response.
    response_a = item["systems"]["A1_bm25_vector"]["response"]
    response_c = (item["systems"].get(candidate_system) or {}).get("response")
    chunks = (item["systems"].get(candidate_system) or {}).get("context_chunks") or []
    # Fallback: look up from the test JSON if sample doesn't have the candidate.
    if not response_c:
        response_c, chunks = lookup_response_and_chunks(
            input_dir, "local", item["query_id"], candidate_system,
        )
    if not chunks:
        _, chunks = lookup_response_and_chunks(
            input_dir, "local", item["query_id"], candidate_system,
        )
    prompt = LOCAL_PROMPT.format(
        query=item["query"],
        chunks=fmt_chunks(chunks),
        response_a=response_a,
        response_c=response_c,
        candidate_label=candidate_system,
    )
    judg = call_claude(client, model, prompt)
    # Audit trail: persist exactly what Claude saw, so the JSONL
    # is self-contained and reviewers can re-derive the prompt without
    # re-querying the test JSON.
    judg["_candidate_response_seen"] = response_c
    judg["_candidate_chunks_seen_count"] = len(chunks)
    return judg


def evaluate_multihop(client, model: str, item: dict, input_dir: Path,
                       candidate_system: str = "C_plus_kg_prose_facts_v1") -> dict:
    response_a = item["systems"]["A1_bm25_vector"]["response"]
    response_c = (item["systems"].get(candidate_system) or {}).get("response")
    if not response_c:
        response_c, _ = lookup_response_and_chunks(
            input_dir, "multihop", item["query_id"], candidate_system,
        )
    _, chunks = lookup_response_and_chunks(
        input_dir, "multihop", item["query_id"], candidate_system,
    )
    prompt = LOCAL_PROMPT.format(
        query=item["query"],
        chunks=fmt_chunks(chunks),
        response_a=response_a,
        response_c=response_c,
        candidate_label=candidate_system,
    )
    judg = call_claude(client, model, prompt)
    judg["_candidate_response_seen"] = response_c
    judg["_candidate_chunks_seen_count"] = len(chunks)
    return judg


def evaluate_global(client, model: str, item: dict) -> dict:
    prompt = GLOBAL_PROMPT.format(
        query=item["query"],
        label_a=item.get("label_a", "A1_global"),
        label_b=item.get("label_b", "D_global"),
        response_a=(item["systems"]["A1_global"]["response"] or "")[:8000],
        response_b=(item["systems"]["D_global"]["response"] or "")[:8000],
    )
    return call_claude(client, model, prompt, max_tokens=600)


def render_md(items: list[dict], summary: dict,
               candidate_label: str = "C") -> str:
    """Render the Claude validation report.

    `candidate_label` controls the column headers: when comparing A1 vs
    something other than C (e.g. V6, V5_full), pass that label so the
    table is unambiguous. The judge's preference key in the JSON is
    still 'C' (because the prompt template uses 'Answer C'), but the
    column header reflects the actual system being judged.
    """
    cand = candidate_label
    lines = [
        "# Strong-judge validation — Claude Sonnet 4.6",
        "",
        f"Items judged: {summary['n_items_total']} "
        f"(local={summary['n_local']}, multihop={summary['n_multihop']}, "
        f"global={summary['n_global']}).",
        f"Failures: {summary['n_failures']}.",
        f"Judge model: `{summary['judge_model']}`.",
        f"Candidate compared against A1: `{cand}`.",
        "",
        "**Note**: in the prompt template the candidate is labeled "
        "'Answer C', so the JSONL field `expected.preference` carries "
        "values 'A' / 'C' / 'tie'. The column header below uses the "
        f"actual candidate name (`{cand}`) for clarity.",
        "",
        "## Local + multi-hop",
        "",
        f"| Bench | Pref Strong A1 | Pref Strong {cand} | Pref Strong Tie | "
        f"Halluc A1 | Halluc {cand} |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for bench in ("local", "multihop"):
        agg = summary["by_bench"].get(bench)
        if not agg:
            continue
        lines.append(
            f"| {bench} | {agg['pref_a']} | {agg['pref_c']} | {agg['pref_tie']} "
            f"| {agg['halluc_a']} | {agg['halluc_c']} |"
        )
    lines += [
        "",
        "## Mean correctness / groundedness (1-5 scale)",
        "",
        f"| Bench | Correct A1 | Correct {cand} | Ground A1 | Ground {cand} |",
        "|---|---:|---:|---:|---:|",
    ]
    for bench in ("local", "multihop"):
        agg = summary["by_bench"].get(bench)
        if not agg:
            continue
        lines.append(
            f"| {bench} | {agg['mean_correct_a']:.2f} | {agg['mean_correct_c']:.2f} "
            f"| {agg['mean_ground_a']:.2f} | {agg['mean_ground_c']:.2f} |"
        )
    g = summary.get("global", {})
    if g:
        lines += [
            "",
            "## Global (D vs A1)",
            "",
            "| Criterion | Strong: A1 | Strong: D | Tie |",
            "|---|---:|---:|---:|",
        ]
        for crit in ("comprehensiveness", "diversity", "empowerment", "directness"):
            row = g.get(crit, {})
            lines.append(
                f"| {crit} | {row.get('a',0)} | {row.get('b',0)} | {row.get('tie',0)} |"
            )
        lines += [
            "",
            f"**Agreement with v2 judge (gpt-4o-mini):** "
            f"{g.get('agreement_majority_count', 0)}/{summary['n_global']} items.",
        ]
    lines += [
        "",
        "## Headline",
        "",
        "- Strong-judge preferences should not invert the v3/v4 headline claims:",
        "  C ≥ A1 on local (esp. CR/G); D ≥ A1 on broad sensemaking; A1 competitive on directness under length control.",
        "- Disagreement >40% on any single criterion is a flag for the discussion section.",
    ]
    return "\n".join(lines)


def aggregate(items_with_judgment: list[dict], judge_model: str) -> dict:
    summary: dict[str, Any] = {
        "n_items_total": len(items_with_judgment),
        "n_local": 0,
        "n_multihop": 0,
        "n_global": 0,
        "n_failures": 0,
        "judge_model": judge_model,
        "by_bench": {},
    }
    by_bench: dict[str, list[dict]] = {"local": [], "multihop": [], "global": []}
    for it in items_with_judgment:
        if it.get("expected", {}).get("error"):
            summary["n_failures"] += 1
            continue
        b = it["benchmark"]
        if b in by_bench:
            by_bench[b].append(it)

    for bench in ("local", "multihop"):
        rows = by_bench[bench]
        summary[f"n_{bench}"] = len(rows)
        if not rows:
            continue
        prefs = Counter(r["expected"].get("preference") for r in rows)
        halluc_a = sum(1 for r in rows if r["expected"].get("hallucination_a"))
        halluc_c = sum(1 for r in rows if r["expected"].get("hallucination_c"))
        n = len(rows)
        summary["by_bench"][bench] = {
            "pref_a": prefs.get("A", 0),
            "pref_c": prefs.get("C", 0),
            "pref_tie": prefs.get("tie", 0),
            "halluc_a": halluc_a,
            "halluc_c": halluc_c,
            "mean_correct_a": sum(r["expected"].get("correctness_a", 0) for r in rows) / n,
            "mean_correct_c": sum(r["expected"].get("correctness_c", 0) for r in rows) / n,
            "mean_ground_a": sum(r["expected"].get("groundedness_a", 0) for r in rows) / n,
            "mean_ground_c": sum(r["expected"].get("groundedness_c", 0) for r in rows) / n,
        }

    g_rows = by_bench["global"]
    summary["n_global"] = len(g_rows)
    if g_rows:
        per_crit: dict[str, Counter] = {
            c: Counter() for c in ("comprehensiveness", "diversity",
                                    "empowerment", "directness")
        }
        n_agree = 0
        for r in g_rows:
            exp = r["expected"]
            for crit in per_crit:
                v = exp.get(f"preference_{crit}")
                per_crit[crit][str(v)] += 1
            if exp.get("agreement_with_v2_judge"):
                n_agree += 1
        summary["global"] = {
            crit: {"a": ct.get("1", 0), "b": ct.get("2", 0),
                    "tie": ct.get("tie", 0)}
            for crit, ct in per_crit.items()
        }
        summary["global"]["agreement_majority_count"] = n_agree
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",
                        default="results/graphrag_comparison/v4_submission")
    parser.add_argument("--sample", default="validation_sample.jsonl")
    parser.add_argument("--judge-model", default="claude-sonnet-4-6")
    parser.add_argument("--candidate-system",
                        default="C_plus_kg_prose_facts_v1",
                        help="Local/multihop system to compare against A1. "
                             "Use V5_chunk_enriched_prose_facts for the V5 ablation.")
    parser.add_argument("--output-suffix", default="",
                        help="Suffix appended to strong_judge_validation files "
                             "(e.g. '_v5_vs_a1').")
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    sample_path = in_dir / args.sample
    if not sample_path.exists():
        print(f"ERROR: {sample_path} not found.")
        return 1

    items = [json.loads(l) for l in sample_path.read_text().splitlines() if l]
    if args.max_items:
        items = items[:args.max_items]
    print(f"Items to judge: {len(items)} (judge={args.judge_model})")

    if args.dry_run:
        from collections import Counter as C
        print("By bench:", dict(C(it["benchmark"] for it in items)))
        return 0

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set.")
        return 1

    import anthropic
    client = anthropic.Anthropic()

    out_items = []
    t0 = time.time()
    for i, it in enumerate(items, 1):
        try:
            if it["benchmark"] == "local":
                judg = evaluate_local(client, args.judge_model, it, in_dir,
                                       candidate_system=args.candidate_system)
            elif it["benchmark"] == "multihop":
                judg = evaluate_multihop(client, args.judge_model, it, in_dir,
                                          candidate_system=args.candidate_system)
            elif it["benchmark"] == "global":
                judg = evaluate_global(client, args.judge_model, it)
            else:
                continue
            it["expected"] = judg
            it["judge_model_strong"] = args.judge_model
            it["candidate_system"] = args.candidate_system
        except Exception as e:
            print(f"  [fail] item {i} ({it['benchmark']}/{it.get('query_id')}): {e}")
            it["expected"] = {"error": str(e)[:200]}
        out_items.append(it)
        if i % 5 == 0 or i == len(items):
            print(f"  [{i}/{len(items)}] elapsed={time.time()-t0:.0f}s", flush=True)

    suffix = args.output_suffix
    out_jsonl = in_dir / f"strong_judge_validation{suffix}.jsonl"
    out_md = in_dir / f"strong_judge_validation{suffix}.md"
    out_json = in_dir / f"strong_judge_validation{suffix}.json"
    with open(out_jsonl, "w") as f:
        for it in out_items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    summary = aggregate(out_items, args.judge_model)
    out_md.write_text(render_md(out_items, summary, candidate_label=args.candidate_system))
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nWrote: {out_jsonl}\n       {out_md}\n       {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
