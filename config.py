"""
Configurações centralizadas do projeto KG-LQ-GNN.

Estendemos o LQ-RAG (Wahidur et al., IEEE Access 2025) adicionando um
KG + GNN como terceiro canal de retrieval. Este módulo centraliza:
- Paths dos PDFs e artefatos
- Credenciais Neo4j
- Tokens de API (via .env)
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Diretórios
PROJECT_ROOT = Path(__file__).parent

load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"              # 16 PDFs jurídicos
PROCESSED_DIR = DATA_DIR / "processed"        # Triples, grafo, embeddings GNN
TRIPLES_DIR = PROCESSED_DIR / "triples"       # Saída do triple extractor
GNN_DIR = PROCESSED_DIR / "gnn"               # HeteroData, models, índices FAISS

for d in [DATA_DIR, PROCESSED_DIR, TRIPLES_DIR, GNN_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Neo4j
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7689")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "change-me-please")

# API keys (carregadas do .env via load_dotenv)
HF_TOKEN = os.getenv("HUGGING_FACE_API_KEY", "")
# ANTHROPIC_API_KEY e OPENAI_API_KEY são lidos diretamente pelo SDK
