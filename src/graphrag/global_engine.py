"""
GraphRAGGlobalEngine: map-reduce sobre community_reports do Layer 4.

Implementação fiel ao §3.1.6 do paper Edge et al. (2024):

    1. Carrega community_reports (filtrados por nível).
    2. Embaralha + divide em chunks de tamanho fixo (token budget).
    3. MAP: cada chunk → resposta parcial + helpfulness score [0-100].
    4. Filtra partial answers com score = 0.
    5. Sort por helpfulness descending.
    6. REDUCE: agrega top-N partial answers até token budget na resposta final.

Adaptações ao domínio jurídico:
    - prompts em prosa jurídica;
    - preserva referências `[Data: Reports (id1, id2)]` no output final;
    - logs auditáveis das partial answers + scores.

Uso:
    from src.dataset import LegalKGLoader
    from src.graphrag import GraphRAGGlobalEngine

    loader = LegalKGLoader()
    engine = GraphRAGGlobalEngine(loader, level=1)
    result = engine.query(
        "What are the main doctrinal themes in equal protection?",
        target_response_length="medium",
    )
    print(result.final_answer)
    print(result.partial_answers)  # auditoria
"""
from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ─── Prompts (adaptados de §E.3 e §E.4 do paper) ──────────────────────

MAP_PROMPT = """---Role---

You are a helpful AI assistant analyzing a corpus of legal texts. You will receive a batch of community summaries from a legal knowledge graph and a user question. Your task is to generate a partial response based on this batch.

---Goal---

Generate a response of the target length and format that addresses the user's question, drawing on the provided community summaries. If the summaries do not contain enough information, indicate that.

Important rules:

- Do not invent facts. Use only information from the provided summaries.
- Preserve references to community reports using the format `[Reports: <community_id1>, <community_id2>, ...]`.
- At the end of your response, add an integer score 0-100 indicating how **helpful** this response is for answering the user's question. Score 0 means the summaries did not help at all.
- Format the helpfulness score on a final line as: `<HELPFULNESS> N </HELPFULNESS>`

---User Question---

{question}

---Target Response Length---

{response_type}

---Community Summaries Batch---

{community_block}

---Output---
"""


REDUCE_PROMPT = """---Role---

You are a helpful AI assistant analyzing a corpus of legal texts. You will receive multiple partial answers (from different batches of community summaries) and synthesize a final response.

---Goal---

Generate a final response of the target length and format that addresses the user's question by combining all relevant partial answers.

Rules:

- Use only information from the partial answers; do not invent facts.
- Preserve references to community reports using the format `[Reports: <community_id1>, <community_id2>, ...]`.
- Remove redundancy.
- Style the response in markdown with headings/sections appropriate for the question.

---User Question---

{question}

---Target Response Length---

{response_type}

---Partial Answers (sorted by helpfulness, descending)---

{partial_block}

---Output---
"""


# ─── Data classes ─────────────────────────────────────────────────────

@dataclass
class PartialAnswer:
    batch_index: int
    community_ids: List[str]
    raw_response: str
    answer_text: str
    helpfulness: int
    tokens_input: int = 0
    tokens_output: int = 0


@dataclass
class GlobalQueryResult:
    query: str
    level: int
    n_communities_considered: int
    n_batches: int
    final_answer: str
    partial_answers: List[PartialAnswer] = field(default_factory=list)
    referenced_community_ids: List[str] = field(default_factory=list)
    tokens_total_input: int = 0
    tokens_total_output: int = 0


# ─── Helpers ──────────────────────────────────────────────────────────

_HELPFULNESS_RE = re.compile(r"<HELPFULNESS>\s*(\d+)\s*</HELPFULNESS>", re.IGNORECASE)
_REPORTS_RE = re.compile(r"\[Reports:\s*([^\]]+)\]", re.IGNORECASE)


def _parse_helpfulness(raw: str) -> Tuple[str, int]:
    """Extract helpfulness score, return (cleaned_text, score)."""
    m = _HELPFULNESS_RE.search(raw)
    if not m:
        # No score found — assume 50 (medium)
        return raw.strip(), 50
    score = int(m.group(1))
    cleaned = _HELPFULNESS_RE.sub("", raw).strip()
    return cleaned, max(0, min(100, score))


def _format_community_block(reports: List[dict], max_tokens: int) -> str:
    """Format a batch of community reports for the map prompt."""
    lines = []
    char_budget = max_tokens * 4  # rough chars-per-token
    used = 0
    for r in reports:
        # Compress finding explanations
        findings_text = ""
        for f in r.get("findings", [])[:5]:
            sm = f.get("summary", "")
            ex = f.get("explanation", "")
            findings_text += f"  - {sm}: {ex[:200]}\n"
        block = (
            f"### Community {r['community_id']} (level {r.get('level', 0)}) — "
            f"{r.get('title', '(no title)')}\n"
            f"Salience: {r.get('rating', 0)}\n"
            f"Summary: {r.get('summary', '')[:400]}\n"
            f"Key findings:\n{findings_text}\n"
        )
        if used + len(block) > char_budget:
            break
        lines.append(block)
        used += len(block)
    return "\n".join(lines)


def _format_partial_block(partials: List[PartialAnswer], max_tokens: int) -> str:
    char_budget = max_tokens * 4
    lines = []
    used = 0
    for p in partials:
        block = (
            f"### Partial Answer {p.batch_index} "
            f"(helpfulness={p.helpfulness}, "
            f"reports={', '.join(p.community_ids[:5])})\n\n"
            f"{p.answer_text}\n"
        )
        if used + len(block) > char_budget:
            lines.append(f"... ({len(partials) - len(lines)} additional partials truncated)")
            break
        lines.append(block)
        used += len(block)
    return "\n".join(lines)


# ─── Engine ───────────────────────────────────────────────────────────

@dataclass
class GraphRAGGlobalEngine:
    """Global query engine over Leiden community reports."""

    loader: object
    level: int = 1  # default to L1 (intermediate; paper §5 finds C1/C2 best)
    map_token_budget: int = 6000  # per batch (paper used 8k context)
    reduce_token_budget: int = 6000
    map_target_length: str = "multiple paragraphs"
    reduce_target_length: str = "multiple paragraphs in markdown"
    model: str = "gpt-4o-mini"
    seed: int = 42

    _reports_at_level: List[dict] = field(default_factory=list, init=False)

    def __post_init__(self):
        # Filtra reports do nível pedido (e que tenham sido summarizadas)
        self._reports_at_level = [
            r for r in self.loader.community_reports
            if r.get("level") == self.level
            and r.get("title", "").strip()
            and r.get("title") != "(generation failed)"
        ]
        logger.info(
            f"GraphRAGGlobalEngine level={self.level}: "
            f"{len(self._reports_at_level)} community reports loaded"
        )

    # ─── Public API ──────────────────────────────────────────────────

    def query(
        self,
        question: str,
        response_type: Optional[str] = None,
        max_communities: Optional[int] = None,
    ) -> GlobalQueryResult:
        """Run map-reduce global query."""
        from openai import OpenAI
        from dotenv import load_dotenv
        load_dotenv(self._env_path())
        client = OpenAI(timeout=60.0, max_retries=2)

        # Determine response type
        if response_type is None:
            response_type = self.map_target_length

        # 1. Select reports
        candidates = list(self._reports_at_level)
        if max_communities:
            candidates = candidates[:max_communities]

        # 2. Shuffle (paper §3.1.6)
        rng = random.Random(self.seed)
        rng.shuffle(candidates)

        # 3. Batch into chunks
        batches = self._batch_reports(candidates, self.map_token_budget)

        # 4. MAP step
        partials: List[PartialAnswer] = []
        total_in = total_out = 0
        for i, batch in enumerate(batches):
            community_ids = [r["community_id"] for r in batch]
            block = _format_community_block(batch, self.map_token_budget)
            prompt = MAP_PROMPT.format(
                question=question,
                response_type=response_type,
                community_block=block,
            )
            try:
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=1500,
                    temperature=0.2,
                )
                raw = resp.choices[0].message.content
                cleaned, score = _parse_helpfulness(raw)
                if score == 0:
                    logger.debug(f"  batch {i}: helpfulness=0, skipping")
                    continue
                partials.append(PartialAnswer(
                    batch_index=i,
                    community_ids=community_ids,
                    raw_response=raw,
                    answer_text=cleaned,
                    helpfulness=score,
                    tokens_input=resp.usage.prompt_tokens,
                    tokens_output=resp.usage.completion_tokens,
                ))
                total_in += resp.usage.prompt_tokens
                total_out += resp.usage.completion_tokens
                logger.info(f"  map batch {i+1}/{len(batches)}: helpfulness={score}")
            except Exception as e:
                logger.warning(f"  map batch {i} failed: {e}")

        # 5. Sort partials descending
        partials.sort(key=lambda p: -p.helpfulness)

        # 6. REDUCE step
        if not partials:
            final = "(No useful information found in community summaries.)"
        else:
            partial_block = _format_partial_block(partials, self.reduce_token_budget)
            prompt = REDUCE_PROMPT.format(
                question=question,
                response_type=self.reduce_target_length,
                partial_block=partial_block,
            )
            try:
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=2000,
                    temperature=0.2,
                )
                final = resp.choices[0].message.content.strip()
                total_in += resp.usage.prompt_tokens
                total_out += resp.usage.completion_tokens
            except Exception as e:
                logger.warning(f"reduce step failed: {e}")
                final = f"(reduce failed: {e})"

        # Collect referenced community IDs from final
        referenced: List[str] = []
        for m in _REPORTS_RE.finditer(final):
            for cid in m.group(1).split(","):
                cid = cid.strip()
                if cid and cid not in referenced:
                    referenced.append(cid)

        return GlobalQueryResult(
            query=question,
            level=self.level,
            n_communities_considered=len(candidates),
            n_batches=len(batches),
            final_answer=final,
            partial_answers=partials,
            referenced_community_ids=referenced,
            tokens_total_input=total_in,
            tokens_total_output=total_out,
        )

    # ─── Helpers ─────────────────────────────────────────────────────

    def _batch_reports(self, reports: List[dict], token_budget: int) -> List[List[dict]]:
        """Greedy partition of reports into batches respecting token_budget."""
        char_budget = token_budget * 4
        batches: List[List[dict]] = []
        current: List[dict] = []
        used = 0
        for r in reports:
            block = _format_community_block([r], 1_000_000)
            size = len(block)
            if used + size > char_budget and current:
                batches.append(current)
                current = []
                used = 0
            current.append(r)
            used += size
        if current:
            batches.append(current)
        return batches

    def _env_path(self) -> Path:
        # loader is at src/dataset/legal_kg_loader.py — env at project root
        return Path(__file__).resolve().parents[2] / ".env"


__all__ = [
    "GraphRAGGlobalEngine", "GlobalQueryResult", "PartialAnswer",
    "MAP_PROMPT", "REDUCE_PROMPT",
]
