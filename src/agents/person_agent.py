"""
person_agent.py
---------------
PersonAgent encapsulates the complete RAG pipeline for one individual.

Each agent:
    - reads from its own Qdrant collection (cv_{slug})
    - uses a system prompt personalized with the person's name
    - talks to the local vLLM server via the OpenAI-compatible API
    - maintains its retriever and chain in memory after the first build()

Usage:
    agent = PersonAgent("rodrigo")
    agent.build()
    result = agent.invoke("¿Qué experiencia tiene?", chat_history=[])
"""

from dataclasses import dataclass, field
from typing import List, Optional

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_openai import ChatOpenAI

from src import config
from src.agents.registry import get_collection, get_display_name
from src.retriever import build_retriever


@dataclass
class RAGResult:
    """Container for a single-agent RAG response."""
    agent_slug: str
    display_name: str
    answer: str
    source_documents: List[Document] = field(default_factory=list)


def _build_prompt(display_name: str) -> ChatPromptTemplate:
    system = (
        f"Eres un asistente especializado en responder preguntas sobre el CV de {display_name}. "
        "Usa EXCLUSIVAMENTE la información del contexto proporcionado para responder. "
        f"Si la pregunta menciona a otras personas además de {display_name}, responde ÚNICAMENTE "
        f"la parte que corresponde a {display_name}. No hables de otras personas ni intentes comparar. "
        "Si la información no aparece en el contexto, di explícitamente que no tienes esa información. "
        "Sé conciso y preciso. Responde siempre en el mismo idioma que la pregunta."
    )
    human = "Contexto del CV de {name}:\n\n{context}\n\nPregunta (respondé solo sobre {name}): {question}"
    return ChatPromptTemplate.from_messages([
        ("system", system),
        MessagesPlaceholder("chat_history"),
        ("human", human),
    ])


class PersonAgent:
    """
    RAG agent for a single person's CV.

    Parameters
    ----------
    slug : str
        Agent identifier, must be a key in config.AGENTS.
    """

    def __init__(self, slug: str) -> None:
        if slug not in config.AGENTS:
            raise ValueError(f"Unknown agent slug: '{slug}'")
        self.slug = slug
        self.display_name = get_display_name(slug)
        self._retriever: Optional[VectorStoreRetriever] = None
        self._chain = None

    def build(self) -> "PersonAgent":
        """
        Initialize the retriever and LCEL chain.  Call once before invoke().
        Safe to call multiple times (idempotent).
        """
        if self._chain is not None:
            return self

        self._retriever = build_retriever(self.slug)

        llm = ChatOpenAI(
            base_url=config.VLLM_BASE_URL,
            api_key=config.VLLM_API_KEY,
            model=config.VLLM_MODEL,
            temperature=0.2,
        )

        prompt = _build_prompt(self.display_name)

        def _format_docs(docs: List[Document]) -> str:
            seen: set = set()
            unique: List[Document] = []
            for doc in docs:
                key = doc.page_content.strip()
                if key not in seen:
                    seen.add(key)
                    unique.append(doc)
            return "\n\n".join(doc.page_content for doc in unique)

        self._chain = (
            {
                "context": (lambda x: x["question"]) | self._retriever | _format_docs,
                "question": lambda x: x["question"],
                "chat_history": lambda x: x["chat_history"],
                "name": lambda x: self.display_name,
            }
            | prompt
            | llm
            | StrOutputParser()
        )
        return self

    def invoke(
        self,
        question: str,
        chat_history: Optional[List[BaseMessage]] = None,
    ) -> RAGResult:
        """
        Run the RAG pipeline for this agent.

        Parameters
        ----------
        question : str
            User's question.
        chat_history : list[BaseMessage], optional
            LangChain message history for conversational context.

        Returns
        -------
        RAGResult
            Contains the answer and retrieved source documents.
        """
        if self._chain is None:
            raise RuntimeError("Call build() before invoke().")
        if chat_history is None:
            chat_history = []

        answer = self._chain.invoke({
            "question": question,
            "chat_history": chat_history,
        })
        # Retrieve docs and deduplicate for display (same dedup logic as _format_docs)
        raw_docs = self._retriever.invoke(question)
        seen: set = set()
        source_docs: List[Document] = []
        for doc in raw_docs:
            key = doc.page_content.strip()
            if key not in seen:
                seen.add(key)
                source_docs.append(doc)

        return RAGResult(
            agent_slug=self.slug,
            display_name=self.display_name,
            answer=answer,
            source_documents=source_docs,
        )
