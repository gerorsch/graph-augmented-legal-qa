"""
Pipeline de geração fiel ao LQ-RAG (Wahidur et al., IEEE Access 2025).

Componentes (Seção IV + VI do paper):
    - Embedding LLM:  wahid028/GIST-Law-Embed         (FT, 1024d, BERT-large-ish)
    - Generative LLM: wahid028/llama-3-merged-linear  (FT, HFM, LoRA-merged 8B)
    - Reranker:       BAAI/bge-reranker-large         (top-3)
    - Synthesizer:    response_mode="compact"
    - Prompt:         custom_prompt (Legal Expert few-shot)
    - K=15 chunks por canal (paper §VI-A)

Esta pipeline é **compartilhada** pelas 3 configs A/B/C — só o retriever muda
(GraphAugmentedRetriever com 2 ou 3 canais). Isso garante que qualquer Δ em
AR/CR/G venha exclusivamente do canal de retrieval.

Fallback HFM → Llama-3-8B-Instruct base se o modelo FT não estiver disponível
(escolha do usuário via flag --use-base-llm). Para fidelidade publicável do
paper, usar FT.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Config (defaults fiéis ao paper)
# ─────────────────────────────────────────────────────────────────────

@dataclass
class LQRAGConfig:
    embed_model: str = "wahid028/GIST-Law-Embed"
    llm_model: str = "wahid028/llama-3-merged-linear"
    reranker_model: str = "BAAI/bge-reranker-large"
    reranker_top_n: int = 3
    retriever_top_k: int = 15        # paper §VI-A
    fusion_top_n: int = 20            # após RRF, antes do reranker
    llm_max_new_tokens: int = 512
    # Greedy decoding for evaluation reproducibility (B1 fix). The LQ-RAG
    # paper's app.py used T=0.7 + sampling, but for paired-comparison
    # statistics we need same-input → same-output. Sampling stochasticity
    # would inflate the apparent variance between configs and confound any
    # observed Δ AR/CR/G with within-config noise.
    llm_do_sample: bool = False
    llm_temperature: float = 1.0     # ignored when do_sample=False
    llm_top_k: int = 50              # ignored when do_sample=False
    llm_top_p: float = 0.95          # ignored when do_sample=False
    llm_load_in_4bit: bool = True     # 12GB VRAM cabe 8B em 4-bit


# ─────────────────────────────────────────────────────────────────────
# Component factories
# ─────────────────────────────────────────────────────────────────────

def build_embed_model(model_name: str):
    """Carrega embedding model (FT GIST-Law-Embed por default)."""
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    logger.info(f"[lqrag] Carregando embed model: {model_name}")
    return HuggingFaceEmbedding(model_name=model_name)


def build_llm(cfg: LQRAGConfig):
    """Carrega o LLM gerador da pipeline LQ-RAG.

    - HF models (default `wahid028/llama-3-merged-linear`): HuggingFaceLLM
      com 4-bit quant.
    - OpenAI models (`cfg.llm_model.startswith("gpt-")`): llama_index
      OpenAI client. Usado para o controle de backbone do B3 (rodar
      A1_global com gpt-4o-mini para neutralizar a confound vs D_global).
    """
    if cfg.llm_model.startswith("gpt-") or cfg.llm_model.startswith("o1-"):
        from llama_index.llms.openai import OpenAI as LlamaIndexOpenAI
        logger.info(f"[lqrag] Carregando LLM (OpenAI): {cfg.llm_model}")
        # Greedy decoding: temperature=0 mirrors do_sample=False on HF.
        return LlamaIndexOpenAI(
            model=cfg.llm_model,
            temperature=0.0 if not cfg.llm_do_sample else cfg.llm_temperature,
            max_tokens=cfg.llm_max_new_tokens,
        )

    from llama_index.llms.huggingface import HuggingFaceLLM

    logger.info(f"[lqrag] Carregando LLM (HF): {cfg.llm_model} (4-bit={cfg.llm_load_in_4bit})")

    quant_kwargs = {}
    if cfg.llm_load_in_4bit:
        import torch
        from transformers import BitsAndBytesConfig
        quant_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    generate_kwargs = {"do_sample": cfg.llm_do_sample}
    if cfg.llm_do_sample:
        generate_kwargs.update({
            "temperature": cfg.llm_temperature,
            "top_k": cfg.llm_top_k,
            "top_p": cfg.llm_top_p,
        })

    return HuggingFaceLLM(
        model_name=cfg.llm_model,
        tokenizer_name=cfg.llm_model,
        max_new_tokens=cfg.llm_max_new_tokens,
        generate_kwargs=generate_kwargs,
        model_kwargs=quant_kwargs,
        device_map="auto",
    )


def build_reranker(cfg: LQRAGConfig):
    """SentenceTransformer reranker (BGE-reranker-large)."""
    from llama_index.core.postprocessor import SentenceTransformerRerank
    logger.info(f"[lqrag] Carregando reranker: {cfg.reranker_model} (top-{cfg.reranker_top_n})")
    return SentenceTransformerRerank(
        top_n=cfg.reranker_top_n,
        model=cfg.reranker_model,
    )


def build_query_engine(retriever, llm, reranker, extra_node_postprocessors=None):
    """Monta RetrieverQueryEngine com prompt do LQ-RAG.

    Args:
        retriever: BaseRetriever (no nosso caso, GraphAugmentedRetriever)
        llm: instância já carregada (compartilhada entre configs A/B/C)
        reranker: postprocessor (compartilhado)
    """
    from llama_index.core import Settings, get_response_synthesizer
    from llama_index.core.query_engine import RetrieverQueryEngine

    from src.rag.lqrag_prompt import custom_prompt

    # Settings global (Llama needs llm registered)
    Settings.llm = llm

    response_synthesizer = get_response_synthesizer(
        response_mode="compact",
        llm=llm,
    )

    node_postprocessors = [reranker]
    if extra_node_postprocessors:
        node_postprocessors.extend(extra_node_postprocessors)

    qe = RetrieverQueryEngine.from_args(
        retriever=retriever,
        node_postprocessors=node_postprocessors,
        response_synthesizer=response_synthesizer,
        llm=llm,
    )
    qe.update_prompts({"response_synthesizer:text_qa_template": custom_prompt})
    return qe


# ─────────────────────────────────────────────────────────────────────
# All-in-one builder
# ─────────────────────────────────────────────────────────────────────

@dataclass
class LQRAGComponents:
    """Componentes compartilháveis entre configs A/B/C."""
    embed_model: object
    llm: object
    reranker: object
    cfg: LQRAGConfig = field(default_factory=LQRAGConfig)


def build_shared_components(cfg: Optional[LQRAGConfig] = None) -> LQRAGComponents:
    """Carrega embedding + LLM + reranker uma vez. Reutiliza em A/B/C."""
    cfg = cfg or LQRAGConfig()
    from llama_index.core import Settings

    embed_model = build_embed_model(cfg.embed_model)
    Settings.embed_model = embed_model

    llm = build_llm(cfg)
    Settings.llm = llm

    reranker = build_reranker(cfg)

    return LQRAGComponents(embed_model=embed_model, llm=llm, reranker=reranker, cfg=cfg)
