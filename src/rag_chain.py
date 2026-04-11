"""
rag_chain.py
------------
Assembles the RAG pipeline using LangChain Expression Language (LCEL).

Pipeline per query:
    question (str)
        -> retriever       (fetch relevant CV chunks from Pinecone)
        -> prompt          (inject context + question into template)
        -> ChatGroq        (generate answer)
        -> StrOutputParser (extract plain text)

The chain is built once via `build_chain()` and reused across calls.
"""

from dataclasses import dataclass
from typing import List

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

from src import config
from src.retriever import build_retriever

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "Eres un asistente especializado en responder preguntas sobre el CV de una persona. "
    "Usa EXCLUSIVAMENTE la información del contexto proporcionado para responder. "
    "Si la información no aparece en el contexto, responde que no tienes esa información. "
    "Sé conciso y preciso. Responde siempre en el mismo idioma que la pregunta."
)

_HUMAN_TEMPLATE = (
    "Contexto del CV:\n\n{context}\n\n"
    "Pregunta: {question}"
)

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM_PROMPT),
    MessagesPlaceholder("chat_history"),
    ("human", _HUMAN_TEMPLATE),
])


# ---------------------------------------------------------------------------
# Output dataclass
# ---------------------------------------------------------------------------

@dataclass
class RAGResult:
    """Container for a RAG pipeline response."""
    answer: str
    source_documents: List[Document]


# ---------------------------------------------------------------------------
# Chain builder
# ---------------------------------------------------------------------------

def build_chain():
    """
    Construct the LCEL RAG chain.

    Returns
    -------
    tuple[Runnable, VectorStoreRetriever]
        (chain, retriever) — the chain produces a str answer;
        the retriever is returned separately so the caller can
        fetch source documents for display.
    """
    retriever = build_retriever()

    llm = ChatGroq(
        model=config.GROQ_MODEL,
        api_key=config.GROQ_API_KEY,
        temperature=0.2,
    )

    def _format_docs(docs: List[Document]) -> str:
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {
            "context": (lambda x: x["question"]) | retriever | _format_docs,
            "question": lambda x: x["question"],
            "chat_history": lambda x: x["chat_history"],
        }
        | _PROMPT
        | llm
        | StrOutputParser()
    )

    return chain, retriever


# ---------------------------------------------------------------------------
# Public invoke function
# ---------------------------------------------------------------------------

def invoke(
    question: str,
    chain,
    retriever,
    chat_history: List = None,
) -> RAGResult:
    """
    Run the RAG pipeline for a single question.

    Parameters
    ----------
    question : str
        User's question in natural language.
    chain : Runnable
        Pre-built LCEL chain returned by `build_chain()`.
    retriever : VectorStoreRetriever
        Pre-built retriever returned by `build_chain()`.
    chat_history : list, optional
        List of HumanMessage / AIMessage objects representing prior turns.

    Returns
    -------
    RAGResult
        .answer          — generated text answer from the LLM
        .source_documents — list of Document chunks used as context
    """
    if chat_history is None:
        chat_history = []

    answer: str = chain.invoke({
        "question": question,
        "chat_history": chat_history,
    })
    source_docs: List[Document] = retriever.invoke(question)

    return RAGResult(answer=answer, source_documents=source_docs)
