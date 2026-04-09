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


def _require(key: str) -> str:
    """
    Retrieve a required environment variable.

    Parameters
    ----------
    key : str
        Name of the environment variable.

    Returns
    -------
    str
        Value of the environment variable.

    Raises
    ------
    EnvironmentError
        If the variable is not set or is empty.
    """
    value = os.getenv(key, "").strip()
    if not value:
        raise EnvironmentError(f"Required environment variable '{key}' is not set.")
    return value


# --- API credentials ---
GROQ_API_KEY: str = _require("GROQ_API_KEY")
PINECONE_API_KEY: str = _require("PINECONE_API_KEY")
GEMINI_API_KEY: str = _require("GEMINI_API_KEY")

# --- Pinecone index ---
PINECONE_INDEX_NAME: str = os.getenv("PINECONE_INDEX_NAME", "cv-rag")
PINECONE_NAMESPACE: str = os.getenv("PINECONE_NAMESPACE", "recursive")
PINECONE_CLOUD: str = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION: str = os.getenv("PINECONE_REGION", "us-east-1")
PINECONE_DIMENSION: int = 384          # Dimension of all-MiniLM-L6-v2 embeddings
PINECONE_METRIC: str = "cosine"

# --- Embedding model (runs locally via sentence-transformers) ---
EMBED_MODEL: str = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")

# --- Groq LLM ---
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

# --- RAG parameters ---
TOP_K: int = int(os.getenv("TOP_K", "4"))
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

# --- Data paths ---
# Override CV_PATH in .env to use a file outside the project directory.
# Default: <project_root>/data/cv.pdf
CV_PATH: Path = Path(os.getenv("CV_PATH", str(PROJECT_ROOT / "data" / "cv.pdf")))
