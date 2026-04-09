"""
retriever.py
------------
Builds a LangChain VectorStoreRetriever backed by an existing Pinecone index.

The retriever is created once and can be reused across multiple queries.
"""

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_core.vectorstores import VectorStoreRetriever

from src import config


def build_retriever() -> VectorStoreRetriever:
    """
    Connect to the existing Pinecone index and return a retriever.

    Returns
    -------
    VectorStoreRetriever
        LangChain retriever configured to return the top-K most
        semantically similar chunks for a given query.

    Raises
    ------
    Exception
        If the Pinecone index does not exist or credentials are invalid.
    """
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBED_MODEL)

    vector_store = PineconeVectorStore(
        index_name=config.PINECONE_INDEX_NAME,
        embedding=embeddings,
        pinecone_api_key=config.PINECONE_API_KEY,
        namespace=config.PINECONE_NAMESPACE,
    )

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": config.TOP_K},
    )
