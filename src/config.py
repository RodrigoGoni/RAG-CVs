"""
config.py
---------
Centralizes all configuration values for the RAG pipeline.
Loads environment variables from .env and exposes typed constants.

All tuneable parameters live here. Other modules should never
construct paths or read os.environ directly.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(override=True)

# Absolute path to the project root (one level above src/)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


# --- Qdrant (local vector database) ---
QDRANT_URL: str = os.getenv("QDRANT_URL", "http://qdrant:6333")
QDRANT_COLLECTION_PREFIX: str = os.getenv("QDRANT_COLLECTION_PREFIX", "cv")
QDRANT_DIMENSION: int = 384  # Dimension of all-MiniLM-L6-v2 embeddings
QDRANT_METRIC: str = "Cosine"

# --- vLLM (local LLM server with OpenAI-compatible API) ---
VLLM_BASE_URL: str = os.getenv("VLLM_BASE_URL", "http://vllm:8000/v1")
VLLM_MODEL: str = os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-32B-Instruct-AWQ")
VLLM_API_KEY: str = os.getenv("VLLM_API_KEY", "no-key")

# --- Gemini (only used for semantic chunking, optional) ---
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")

# --- Embedding model (runs locally via sentence-transformers) ---
EMBED_MODEL: str = os.getenv("EMBED_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")

# --- Multi-agent configuration ---
# Key   = agent slug (lowercase, no spaces) — also used as Qdrant collection suffix
# display_name = shown in the Streamlit UI
# pdf   = path to the CV PDF (relative to PROJECT_ROOT)
AGENTS: dict = {
    "rodrigo": {
        "display_name": "Rodrigo",
        "pdf": str(PROJECT_ROOT / "data" / "cvs" / "rodrigo.pdf"),
    },
    "tomas": {
        "display_name": "Tomás",
        "pdf": str(PROJECT_ROOT / "data" / "cvs" / "tomas.pdf"),
    },
}
DEFAULT_AGENT: str = os.getenv("DEFAULT_AGENT", "rodrigo")

# --- RAG parameters ---
TOP_K: int = int(os.getenv("TOP_K", "6"))
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))
