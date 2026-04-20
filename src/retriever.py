"""
retriever.py
------------
Builds a LangChain VectorStoreRetriever backed by a Qdrant collection.

Each agent has its own collection (named "cv_{agent_slug}"), so retrieval
is always scoped to one person's CV.
"""

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.vectorstores import VectorStoreRetriever
from qdrant_client import QdrantClient

from src import config


def _collection_name(agent_slug: str) -> str:
    """Return the Qdrant collection name for a given agent slug."""
    return f"{config.QDRANT_COLLECTION_PREFIX}_{agent_slug}"


def build_retriever(agent_slug: str) -> VectorStoreRetriever:
    """
    Construct a retriever scoped to one person's CV collection in Qdrant.

    Parameters
    ----------
    agent_slug : str
        Agent identifier (e.g. "rodrigo", "tomas"). Must match a key in
        config.AGENTS and a collection that has already been ingested.

    Returns
    -------
    VectorStoreRetriever
        Configured retriever using cosine similarity, returning TOP_K docs.
    """
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)
    client = QdrantClient(url=config.QDRANT_URL)
    collection = _collection_name(agent_slug)

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection,
        embedding=embeddings,
    )
    return vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": config.TOP_K,
            "fetch_k": config.TOP_K * 4,   # candidate pool for MMR
            "lambda_mult": 0.6,             # 0=max diversity, 1=max relevance
        },
    )
