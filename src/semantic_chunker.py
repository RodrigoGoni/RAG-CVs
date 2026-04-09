"""
semantic_chunker.py
-------------------
Context-aware chunking using Gemini embeddings (gemini-embedding-001) and
LangChain's SemanticChunker.

Unlike RecursiveCharacterTextSplitter, which splits blindly by character count,
SemanticChunker detects natural semantic boundaries by computing the cosine
similarity between consecutive sentences. A split is inserted where similarity
drops significantly — i.e., where the topic changes.

Uses the google-genai SDK (v1 API) directly via a thin LangChain Embeddings
wrapper, since langchain-google-genai still routes embeddings through the
deprecated v1beta endpoint that no longer supports gemini-embedding-001.

Breakpoint strategy: 'percentile'
    Splits at the top N% of similarity drops across all sentence pairs.
    A threshold of 85 means: split only at the 15% sharpest topic changes.
    Lower threshold -> more chunks (finer splits).
    Higher threshold -> fewer chunks (coarser splits).

Usage (standalone):
    from src.semantic_chunker import semantic_chunk
    chunks = semantic_chunk(pages)        # pages: list[Document] from PyPDFLoader
"""

from typing import List

from google import genai
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker

from src import config

# Gemini embedding model — 3072-dimensional, multilingual
_GEMINI_EMBED_MODEL = "gemini-embedding-001"

# Breakpoint strategy: split where similarity drops are in the top percentile
_BREAKPOINT_STRATEGY = "percentile"
_BREAKPOINT_THRESHOLD = 85          # top 15% sharpest topic transitions


class _GeminiEmbeddings(Embeddings):
    """
    Thin LangChain Embeddings wrapper around google-genai SDK.

    Uses the v1 REST API directly, bypassing the deprecated v1beta endpoint
    that langchain-google-genai's GoogleGenerativeAIEmbeddings still targets.
    """

    def __init__(self, api_key: str, model: str = _GEMINI_EMBED_MODEL) -> None:
        self._client = genai.Client(api_key=api_key)
        self._model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [
            self._client.models.embed_content(
                model=self._model, contents=t
            ).embeddings[0].values
            for t in texts
        ]

    def embed_query(self, text: str) -> List[float]:
        return self._client.models.embed_content(
            model=self._model, contents=text
        ).embeddings[0].values


def build_semantic_chunker() -> SemanticChunker:
    """
    Build a SemanticChunker backed by Gemini gemini-embedding-001 (3072 dims).

    The chunker embeds consecutive sentences and places a split boundary
    wherever the cosine similarity drops sharply, indicating a topic change.

    Returns
    -------
    SemanticChunker
        Configured chunker instance.
    """
    embeddings = _GeminiEmbeddings(api_key=config.GEMINI_API_KEY)
    return SemanticChunker(
        embeddings,
        breakpoint_threshold_type=_BREAKPOINT_STRATEGY,
        breakpoint_threshold_amount=_BREAKPOINT_THRESHOLD,
    )


def semantic_chunk(pages: List[Document]) -> List[Document]:
    """
    Split a list of PDF pages into semantically coherent chunks.

    Concatenates all page text and uses Gemini embeddings to detect
    natural topic boundaries. Each chunk represents a semantically
    self-contained section of the CV.

    Parameters
    ----------
    pages : list[Document]
        Text-cleaned pages returned by PyPDFLoader.

    Returns
    -------
    list[Document]
        Chunks split at natural semantic boundaries.
        Metadata field 'chunking_method' is set to 'semantic_gemini'.
    """
    chunker = build_semantic_chunker()
    full_text = "\n\n".join(p.page_content for p in pages)
    chunks = chunker.create_documents([full_text])

    for chunk in chunks:
        chunk.metadata["chunking_method"] = "semantic_gemini"

    return chunks
