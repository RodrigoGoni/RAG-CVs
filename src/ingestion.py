"""
ingestion.py
------------
One-time (or on-update) script to ingest a CV PDF into Pinecone.

Pipeline (default):
    data/cv.pdf
        -> PyPDFLoader                     (extract text pages)
        -> clean_spaced_text()             (fix PDF letter-spacing artifact)
        -> RecursiveCharacterTextSplitter  (split by character count)
        -> HuggingFaceEmbeddings           (embed each chunk locally)
        -> PineconeVectorStore             (upsert vectors to Pinecone)

Pipeline (--use-semantic):
    data/cv.pdf
        -> PyPDFLoader
        -> clean_spaced_text()
        -> SemanticChunker + Gemini gemini-embedding-001  (split by topic change)
        -> HuggingFaceEmbeddings           (embed each chunk locally)
        -> PineconeVectorStore

Usage:
    python -m src.ingestion [--cv-path PATH] [--force] [--use-semantic]
"""

import argparse
import logging
import re
import sys
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from src import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

def _fix_spaced_line(line: str) -> str:
    """
    Fix a single line where PDF extraction separated each character with a space.

    Detection: if more than 50% of space-delimited tokens are single characters,
    the line is treated as spaced-out. Single-space gaps are removed and
    double-space word separators are collapsed to one space.

    Parameters
    ----------
    line : str
        A single line of raw PDF text.

    Returns
    -------
    str
        Cleaned line, or the original line if no artifact is detected.
    """
    stripped = line.strip()
    if not stripped:
        return line

    tokens = stripped.split(" ")
    single = sum(1 for t in tokens if len(t) == 1 and t.isalnum())

    if len(tokens) > 2 and single / len(tokens) >= 0.5:
        cleaned = re.sub(r"(?<=[^\s]) (?=[^\s])", "", line)
        cleaned = re.sub(r" {2,}", " ", cleaned)
        return cleaned

    return line


def clean_spaced_text(text: str) -> str:
    """
    Remove the character-level spacing artifact produced by some PDF generators.

    Example:
        Input : 's t r u c t u r e  t h r o u g h  N V I D I A'
        Output: 'structure through NVIDIA'

    Parameters
    ----------
    text : str
        Raw text extracted from a PDF page.

    Returns
    -------
    str
        Text with spaced-character lines normalized.
    """
    return "\n".join(_fix_spaced_line(ln) for ln in text.split("\n"))


def _clean_documents(docs: List[Document]) -> List[Document]:
    """
    Apply clean_spaced_text to every document's page_content in-place.

    Parameters
    ----------
    docs : list[Document]
        Documents returned by a LangChain loader.

    Returns
    -------
    list[Document]
        Same documents with cleaned text.
    """
    for doc in docs:
        doc.page_content = clean_spaced_text(doc.page_content)
    return docs


def _build_embeddings() -> HuggingFaceEmbeddings:
    """
    Initialize the local sentence-transformers embedding model.

    Returns
    -------
    HuggingFaceEmbeddings
        Embedding model instance.
    """
    logger.info("Loading embedding model: %s", config.EMBED_MODEL)
    return HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)


def _ensure_index(pc: Pinecone) -> None:
    """
    Create the Pinecone index if it does not already exist.

    Parameters
    ----------
    pc : Pinecone
        Authenticated Pinecone client.
    """
    existing = [idx.name for idx in pc.list_indexes()]
    if config.PINECONE_INDEX_NAME not in existing:
        logger.info("Creating Pinecone index '%s'...", config.PINECONE_INDEX_NAME)
        pc.create_index(
            name=config.PINECONE_INDEX_NAME,
            dimension=config.PINECONE_DIMENSION,
            metric=config.PINECONE_METRIC,
            spec=ServerlessSpec(
                cloud=config.PINECONE_CLOUD,
                region=config.PINECONE_REGION,
            ),
        )
        logger.info("Index created.")
    else:
        logger.info("Index '%s' already exists.", config.PINECONE_INDEX_NAME)


def ingest(cv_path: str, force: bool = False, use_semantic: bool = False) -> int:
    """
    Load, clean, split, embed, and upsert the CV document into Pinecone.

    Parameters
    ----------
    cv_path : str
        Absolute or relative path to the PDF file.
    force : bool
        If True, delete all existing vectors before re-indexing.
        Prevents duplicate vectors on repeated runs.
    use_semantic : bool
        If True, use SemanticChunker (Gemini gemini-embedding-001) instead of
        RecursiveCharacterTextSplitter. Produces topic-aware chunks.

    Returns
    -------
    int
        Number of chunks indexed.

    Raises
    ------
    FileNotFoundError
        If cv_path does not point to an existing file.
    """
    import os
    if not os.path.isfile(cv_path):
        raise FileNotFoundError(f"CV not found at: {cv_path}")

    # 1. Load PDF pages
    logger.info("Loading PDF: %s", cv_path)
    loader = PyPDFLoader(cv_path)
    pages = loader.load()
    logger.info("Loaded %d page(s).", len(pages))

    # 2. Clean spaced-character artifact from PDF extraction
    pages = _clean_documents(pages)
    logger.info("Text cleaning applied.")

    # 3. Split into chunks
    if use_semantic:
        logger.info("Chunking strategy: SemanticChunker (Gemini gemini-embedding-001)")
        from src.semantic_chunker import semantic_chunk
        chunks = semantic_chunk(pages)
    else:
        logger.info("Chunking strategy: RecursiveCharacterTextSplitter (size=%d, overlap=%d)",
                    config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
        chunks = splitter.split_documents(pages)
    logger.info("Split into %d chunk(s).", len(chunks))

    # 4. Embeddings (always HuggingFace all-MiniLM-L6-v2 for Pinecone retrieval)
    embeddings = _build_embeddings()

    # 5. Ensure Pinecone index exists
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    _ensure_index(pc)

    # 6. Optionally wipe existing vectors to avoid duplicates
    if force:
        logger.info("--force: deleting all existing vectors from '%s' (namespace='%s')...", config.PINECONE_INDEX_NAME, config.PINECONE_NAMESPACE)
        try:
            pc.Index(config.PINECONE_INDEX_NAME).delete(delete_all=True, namespace=config.PINECONE_NAMESPACE)
        except Exception:
            pass  # Namespace does not exist yet — nothing to delete
        logger.info("Index cleared.")

    # 7. Upsert to Pinecone
    logger.info("Upserting %d chunk(s) to Pinecone index '%s'...", len(chunks), config.PINECONE_INDEX_NAME)
    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=config.PINECONE_INDEX_NAME,
        pinecone_api_key=config.PINECONE_API_KEY,
        namespace=config.PINECONE_NAMESPACE,
    )
    logger.info("Ingestion complete. %d chunk(s) indexed.", len(chunks))
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest CV PDF into Pinecone.")
    parser.add_argument(
        "--cv-path",
        default=str(config.CV_PATH),
        help=f"Path to the CV PDF file (default: {config.CV_PATH})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete all existing vectors before indexing (prevents duplicates).",
    )
    parser.add_argument(
        "--use-semantic",
        action="store_true",
        dest="use_semantic",
        help="Use SemanticChunker (Gemini gemini-embedding-001) instead of RecursiveCharacterTextSplitter.",
    )
    args = parser.parse_args()

    try:
        total = ingest(args.cv_path, force=args.force, use_semantic=args.use_semantic)
        sys.exit(0)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        logger.error("Place your CV at data/cv.pdf and run again.")
        sys.exit(1)
