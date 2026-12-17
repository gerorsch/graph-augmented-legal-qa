"""
Pós-processador de respostas do LLM para remover prompt leakage.

Problemas identificados em v1:
- 30-42% das respostas contêm <|end_of_text|>, "Question:", "Final response:",
  "Example Question:", "Context:" — fragmentos do prompt few-shot vazados.
- Avaliação AR/CR/G fica enviesada porque o judge vê "resposta" misturada com
  contexto/instrução.

Estratégia:
1. Encontrar onde a resposta REAL começa (após "Final response:" se existir).
2. Cortar em qualquer marker de leak posterior.
3. Remover artefatos de tokenização (<|end_of_text|>).

Uso:
    from src.rag.response_cleaner import clean_response
    cleaned, was_cleaned = clean_response(raw_response)
"""
from __future__ import annotations

import re
from typing import Tuple

# Markers que indicam INÍCIO da resposta real (após o template do prompt)
_RESPONSE_START_MARKERS = [
    re.compile(r"Final response:\s*", re.IGNORECASE),
]

# Markers que indicam TÉRMINO da resposta (qualquer um deles → corta antes)
_RESPONSE_END_MARKERS = [
    re.compile(r"<\|end_of_text\|>", re.IGNORECASE),
    re.compile(r"<\|eot_id\|>", re.IGNORECASE),
    re.compile(r"\n\s*Question\s*\d*\s*:", re.IGNORECASE),
    re.compile(r"\n\s*Example\s+Question:", re.IGNORECASE),
    re.compile(r"\n\s*Example\s+Answer:", re.IGNORECASE),
    re.compile(r"\n\s*Context:", re.IGNORECASE),
    re.compile(r"\n\s*Final response:", re.IGNORECASE),  # second occurrence after first
    re.compile(r"\n\s*\"question\"\s*:", re.IGNORECASE),
    re.compile(r"\n\s*###\s+Question", re.IGNORECASE),
    # v2 → v3: retrieval/fusion debug telemetry vazada no texto da resposta.
    # Estes rótulos não ocorrem em prosa legítima — também cortam após espaços
    # inline (sem \n), porque o LLM às vezes vaza tudo numa linha só.
    re.compile(r"(?:^|[\s\r\n])doc_name\s*:", re.IGNORECASE),
    re.compile(r"(?:^|[\s\r\n])fusion_channels\s*[:=]", re.IGNORECASE),
    re.compile(r"(?:^|[\s\r\n])fusion_ranks\s*[:=]", re.IGNORECASE),
    re.compile(r"(?:^|[\s\r\n])JOBNAME\s*:", re.IGNORECASE),
    re.compile(r"(?:^|[\s\r\n])n_seed_hits\s*:", re.IGNORECASE),
    re.compile(r"(?:^|[\s\r\n])source\s*:\s*(?:bm25_channel|vector_channel|prose_facts|kg_facts)\b", re.IGNORECASE),
    # "Document:" em prosa pode ser legítimo — só cortamos quando vem em linha própria
    re.compile(r"\n\s*Document\s*:", re.IGNORECASE),
    # KG / prose_facts metadata vazada
    re.compile(r"\n\s*context\s*:\s*source", re.IGNORECASE),
    re.compile(r"(?:^|[\s\r\n])n_facts\s*:", re.IGNORECASE),
    re.compile(r"(?:^|[\s\r\n])seeds\s*:\s*\[", re.IGNORECASE),
    re.compile(r"(?:^|[\s\r\n])edge_ids\s*:\s*\[", re.IGNORECASE),
    # Markdown headings de contexto KG vazadas (resposta do LLM "narra" o KG).
    # Aceita nível 1 (#) e nível 2 (##); aceita também `  # Heading` inline
    # (LLM às vezes vaza o heading na mesma linha após "Thanks for asking!").
    re.compile(r"(?:^|[\s\r\n])#{1,3}\s+Relevant\s+entities", re.IGNORECASE),
    re.compile(r"(?:^|[\s\r\n])#{1,3}\s+Relationships", re.IGNORECASE),
    # "# Context: prose_facts" e variantes (heading-style)
    re.compile(r"(?:^|[\s\r\n])#{1,3}\s+Context\s*:", re.IGNORECASE),
    # Blocos repetidos do tipo "Doc1.pdf:" / "Doc12.pdf:" no início de linha
    re.compile(r"\n\s*Doc\d+\.pdf\s*:", re.IGNORECASE),
    # v3 → v4: meta-instruções pós-resposta que vazam do template do prompt.
    re.compile(r"\n\s*Note\s*:\s*This\s+response\s+is\s+generated\s+based\s+on", re.IGNORECASE),
    re.compile(r"\n\s*Note\s*:\s*This\s+response\s+is\s+in\s+a\s+formal", re.IGNORECASE),
    re.compile(r"\n\s*The\s+final\s+response\s+has\s+not\s+been\s+repeated", re.IGNORECASE),
    re.compile(r"\n\s*The\s+query\s+has\s+not\s+been\s+generated", re.IGNORECASE),
]


def clean_response(raw: str, start_marker_window: int = 30) -> Tuple[str, bool]:
    """Remove prompt leakage de uma resposta gerada pelo LLM.

    Args:
        raw: resposta crua do LLM
        start_marker_window: chars iniciais para procurar START marker
            ("Final response:") como prefixo do template do prompt.

    Returns:
        (cleaned_response, was_cleaned)

    Examples:
        >>> clean_response("The answer is X.<|end_of_text|>")
        ("The answer is X.", True)
        >>> clean_response("First, X.\\nQuestion: What is Y?")
        ("First, X.", True)
        >>> clean_response("Strict scrutiny applies. Thanks for asking!")
        ("Strict scrutiny applies. Thanks for asking!", False)
    """
    if not raw:
        return "", False

    original = raw
    cleaned = raw.strip()

    # 1. START marker: só consome se "Final response:" aparecer perto do início
    #    (caso raro onde o LLM repete o template do prompt como prefixo).
    #    Ocorrências mais tarde são tratadas como leak de fim.
    for pat in _RESPONSE_START_MARKERS:
        m = pat.search(cleaned)
        if m and m.start() < start_marker_window:
            cleaned = cleaned[m.end():]
            break

    # 2. Cortar no PRIMEIRO marker de fim (incluindo um SEGUNDO "Final response:" se houver)
    earliest_cut = len(cleaned)
    for pat in _RESPONSE_END_MARKERS:
        m = pat.search(cleaned)
        if m and m.start() < earliest_cut:
            earliest_cut = m.start()
    cleaned = cleaned[:earliest_cut]

    # 3. Strip whitespace, newlines duplos
    cleaned = cleaned.strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    was_cleaned = cleaned != original.strip()
    return cleaned, was_cleaned


__all__ = ["clean_response"]
