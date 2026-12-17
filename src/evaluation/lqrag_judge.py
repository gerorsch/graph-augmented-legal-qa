"""
Judge AR/CR/G fiel ao protocolo LQ-RAG (paper §V-C, TruLens-style com GPT-4).

Em vez de usar o TruLens recorder (que tem bugs de instrumentação/pydantic
em LlamaIndex >0.11), chamamos as funções de métrica do TruLens diretamente
sobre (query, response, context) capturados manualmente. Resultado: mesmas
métricas, mesmos prompts CoT, sem o framework de tracing.

Uso:
    judge = LQRAGJudge(model="gpt-4")
    ar  = judge.answer_relevance(query, response)
    cr  = judge.context_relevance(query, context_chunks)   # média sobre chunks
    g   = judge.groundedness(response, context_chunks)
"""
from __future__ import annotations

import logging
from typing import List, Tuple

from trulens.providers.openai import OpenAI as TruOpenAI

logger = logging.getLogger(__name__)


class LQRAGJudge:
    """Wraps TruLens OpenAI provider para AR/CR/G."""

    def __init__(self, model: str = "gpt-4o"):
        self.provider = TruOpenAI(model_engine=model)
        self.model = model

    def answer_relevance(self, query: str, response: str) -> Tuple[float, str]:
        """AR — relevância da resposta vs query (paper Eq. 8)."""
        score, reasons = self.provider.relevance_with_cot_reasons(
            prompt=query, response=response,
        )
        return float(score), str(reasons.get("reason", "") if isinstance(reasons, dict) else reasons)

    def context_relevance_chunks(self, query: str, chunks: List[str]) -> Tuple[float, list]:
        """CR — média de relevância dos chunks vs query (paper Eq. 9)."""
        if not chunks:
            return 0.0, []
        scores = []
        per_chunk = []
        for ch in chunks:
            s, reasons = self.provider.context_relevance_with_cot_reasons(
                question=query, context=ch,
            )
            scores.append(float(s))
            per_chunk.append({"score": float(s), "reason": str(reasons)[:300]})
        return sum(scores) / len(scores), per_chunk

    def groundedness(self, response: str, context_chunks: List[str]) -> Tuple[float, str]:
        """G — resposta apoiada no contexto (paper Eq. 10)."""
        if not context_chunks:
            return 0.0, "no context"
        joined_context = "\n\n".join(context_chunks)
        score, reasons = self.provider.groundedness_measure_with_cot_reasons(
            source=joined_context, statement=response,
        )
        return float(score), str(reasons.get("reason", "") if isinstance(reasons, dict) else reasons)
