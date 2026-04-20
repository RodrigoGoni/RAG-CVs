"""
ingestion.py
------------
Script to ingest CV PDFs into Qdrant (one collection per person).

Pipeline:
    data/cvs/{agent}.pdf
        -> PyPDFLoader
        -> clean_spaced_text()
        -> RecursiveCharacterTextSplitter  (default)
           or SemanticChunker + Gemini     (--use-semantic)
        -> HuggingFaceEmbeddings
        -> QdrantVectorStore (collection: cv_{agent})

Usage:
    python -m src.ingestion --agent rodrigo
    python -m src.ingestion --agent tomas
    python -m src.ingestion --agent all
    python -m src.ingestion --agent rodrigo --force
    python -m src.ingestion --agent rodrigo --use-semantic
"""

import argparse
import logging
import re
import sys
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from src import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Text cleaning (unchanged from original)
# ---------------------------------------------------------------------------

def _fix_spaced_line(line: str) -> str:
    stripped = line.strip()
    if not stripped:
        return line
    tokens = stripped.split(" ")
    single = sum(1 for t in tokens if len(t) == 1 and t.isalnum())
    if len(tokens) > 2 and single / len(tokens) >= 0.5:
        cleaned = re.sub(r"(?<=[^\s]) (?=[^\s])", "", line)
        cleaned = re.sub(r" {2,}", " ", cleaned)
        return cleaned
    # Also collapse residual double/triple spaces that survive the above check
    return re.sub(r" {2,}", " ", line)


def clean_spaced_text(text: str) -> str:
    # Step 1: collapse the PDF artifact pattern  "word\n \nword"  → "word word"
    # This occurs when a line wraps inside a justified column and each token
    # lands on its own line separated by a lone space line.
    text = re.sub(r"\n \n", " ", text)
    # Step 2: clean remaining lines individually (handle double-spaced chars)
    return "\n".join(_fix_spaced_line(ln) for ln in text.split("\n"))


def _clean_documents(docs: List[Document]) -> List[Document]:
    for doc in docs:
        doc.page_content = clean_spaced_text(doc.page_content)
    return docs


# ---------------------------------------------------------------------------
# Qdrant helpers
# ---------------------------------------------------------------------------

def _collection_name(agent_slug: str) -> str:
    return f"{config.QDRANT_COLLECTION_PREFIX}_{agent_slug}"


def _ensure_collection(client: QdrantClient, name: str) -> None:
    """Create the Qdrant collection if it does not exist."""
    existing = [c.name for c in client.get_collections().collections]
    if name not in existing:
        logger.info("Creating Qdrant collection '%s'...", name)
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(
                size=config.QDRANT_DIMENSION,
                distance=Distance.COSINE,
            ),
        )
        logger.info("Collection created.")
    else:
        logger.info("Collection '%s' already exists.", name)


# ---------------------------------------------------------------------------
# Main ingestion
# ---------------------------------------------------------------------------

def ingest(agent_slug: str, force: bool = False, use_semantic: bool = False) -> int:
    """
    Load, clean, split, embed, and upsert the CV for the given agent into Qdrant.

    Parameters
    ----------
    agent_slug : str
        Must be a key in config.AGENTS (e.g. "rodrigo", "tomas").
    force : bool
        If True, delete and recreate the collection before indexing.
    use_semantic : bool
        If True, use SemanticChunker (Gemini) instead of
        RecursiveCharacterTextSplitter.

    Returns
    -------
    int
        Number of chunks indexed.
    """
    import os

    if agent_slug not in config.AGENTS:
        raise ValueError(
            f"Unknown agent '{agent_slug}'. Available: {list(config.AGENTS.keys())}"
        )

    agent_meta = config.AGENTS[agent_slug]
    cv_path = agent_meta["pdf"]
    display_name = agent_meta["display_name"]
    collection = _collection_name(agent_slug)

    if not os.path.isfile(cv_path):
        raise FileNotFoundError(
            f"CV not found for {display_name} at: {cv_path}\n"
            f"Place the PDF at data/cvs/{agent_slug}.pdf and run again."
        )

    # 1. Load PDF
    logger.info("[%s] Loading PDF: %s", display_name, cv_path)
    loader = PyPDFLoader(cv_path)
    pages = loader.load()
    logger.info("[%s] Loaded %d page(s).", display_name, len(pages))

    # 2. Clean text
    pages = _clean_documents(pages)

    # 3. Split
    if use_semantic:
        logger.info("[%s] Chunking: SemanticChunker (Gemini).", display_name)
        from src.semantic_chunker import semantic_chunk
        chunks = semantic_chunk(pages)
    else:
        logger.info(
            "[%s] Chunking: RecursiveCharacterTextSplitter (size=%d, overlap=%d).",
            display_name, config.CHUNK_SIZE, config.CHUNK_OVERLAP,
        )
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
        chunks = splitter.split_documents(pages)

    # Add author metadata to every chunk
    for chunk in chunks:
        chunk.metadata["agent"] = agent_slug
        chunk.metadata["author"] = display_name

    logger.info("[%s] Split into %d chunk(s).", display_name, len(chunks))

    # 4. Embeddings
    logger.info("Loading embedding model: %s", config.EMBED_MODEL)
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)

    # 5. Qdrant collection
    client = QdrantClient(url=config.QDRANT_URL)

    if force:
        logger.info("[%s] --force: dropping collection '%s'...", display_name, collection)
        try:
            client.delete_collection(collection)
        except Exception:
            pass

    _ensure_collection(client, collection)

    # 6. Upsert
    logger.info("[%s] Upserting %d chunk(s) to collection '%s'...", display_name, len(chunks), collection)
    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=config.QDRANT_URL,
        collection_name=collection,
    )
    logger.info("[%s] Ingestion complete. %d chunk(s) indexed.", display_name, len(chunks))
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest CV PDFs into Qdrant.")
    parser.add_argument(
        "--agent",
        required=True,
        choices=list(config.AGENTS.keys()) + ["all"],
        help="Agent slug to ingest, or 'all' to ingest every agent.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Drop and recreate the collection before indexing (prevents duplicates).",
    )
    parser.add_argument(
        "--use-semantic",
        action="store_true",
        dest="use_semantic",
        help="Use SemanticChunker (Gemini) instead of RecursiveCharacterTextSplitter.",
    )
    args = parser.parse_args()

    agents_to_run = list(config.AGENTS.keys()) if args.agent == "all" else [args.agent]
    failed = False
    for slug in agents_to_run:
        try:
            total = ingest(slug, force=args.force, use_semantic=args.use_semantic)
            print(f"  ✓ {slug}: {total} chunks indexed.")
        except FileNotFoundError as exc:
            logger.error(str(exc))
            failed = True
        except Exception as exc:
            logger.error("[%s] Unexpected error: %s", slug, exc)
            failed = True

    sys.exit(1 if failed else 0)
