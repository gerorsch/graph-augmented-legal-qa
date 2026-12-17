"""
Cliente unificado para geração com LLM.

Suporta duas backends:
- "local": LLaMA-3-8B via transformers (GPU, 12GB VRAM com 4-bit)
- "api": Claude via API Anthropic

Uso:
    client = LLMClient(backend="local")
    response = client.generate(prompt)
"""
import os
import logging
from abc import ABC, abstractmethod

from dotenv import load_dotenv
load_dotenv()  # garante OPENAI_API_KEY / ANTHROPIC_API_KEY carregados do .env

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class BaseLLM(ABC):
    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        pass


class LocalLLM(BaseLLM):
    """LLaMA-3-8B local com quantização 4-bit."""

    def __init__(self, model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct"):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

        logger.info(f"Carregando modelo local: {model_name}")

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info("Modelo local carregado.")

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        import torch

        messages = [{"role": "user", "content": prompt}]
        input_ids = self.tokenizer.apply_chat_template(
            messages, return_tensors="pt", add_generation_prompt=True
        ).to(self.model.device)

        with torch.no_grad():
            output = self.model.generate(
                input_ids,
                max_new_tokens=max_tokens,
                temperature=0.1,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        response = self.tokenizer.decode(
            output[0][input_ids.shape[1]:], skip_special_tokens=True
        )
        return response.strip()


class APILLM(BaseLLM):
    """Claude via API Anthropic."""

    def __init__(self, model: str = "claude-sonnet-4-6"):
        try:
            import anthropic
            self.client = anthropic.Anthropic()
            self.model = model
            logger.info(f"Anthropic client inicializado: {model}")
        except ImportError:
            raise ImportError("pip install anthropic")

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        import anthropic
        message = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text.strip()


class OpenAILLM(BaseLLM):
    """OpenAI GPT como juiz/gerador — casa com o evaluation agent do paper LQ-RAG."""

    def __init__(self, model: str = "gpt-4o"):
        try:
            from openai import OpenAI
            self.client = OpenAI()  # lê OPENAI_API_KEY do ambiente
            self.model = model
            logger.info(f"OpenAI client inicializado: {model}")
        except ImportError:
            raise ImportError("pip install openai")

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        completion = self.client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return completion.choices[0].message.content.strip()


class MockLLM(BaseLLM):
    """LLM mock para testes — retorna echo do contexto."""

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        # Extrair a parte de contexto do prompt para simular resposta
        if "=== CONTEXT" in prompt:
            parts = prompt.split("=== QUESTION ===")
            context_part = parts[0] if parts else prompt
            # Retornar primeiras linhas do contexto como resposta simulada
            lines = [l.strip() for l in context_part.split("\n") if l.strip() and not l.startswith("===")]
            return " ".join(lines[:5])
        return "Mock response based on provided context."


def get_llm(backend: str = "mock", **kwargs) -> BaseLLM:
    """Factory para criar o LLM.

    Backends:
        mock    — dummy, para smoke tests
        local   — Llama-3-8B via transformers (GPU, 4-bit)
        api     — alias para 'anthropic' (compat)
        anthropic — Claude via Anthropic API
        openai  — GPT-4o via OpenAI API (juiz usado no paper LQ-RAG)
    """
    if backend == "local":
        return LocalLLM(**kwargs)
    elif backend in ("api", "anthropic"):
        return APILLM(**kwargs)
    elif backend == "openai":
        return OpenAILLM(**kwargs)
    elif backend == "mock":
        return MockLLM()
    else:
        raise ValueError(f"Backend desconhecido: {backend}")


if __name__ == "__main__":
    # Teste rápido
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["mock", "local", "api", "anthropic", "openai"], default="mock")
    args = parser.parse_args()

    llm = get_llm(args.backend)
    response = llm.generate("What is due process? Answer in one sentence.")
    print(f"Backend: {args.backend}")
    print(f"Response: {response}")
