"""
orchestrator.py
---------------
Coordinates one or multiple PersonAgents to answer a user query.

Flow:
    1. router.detect_agents(query)  →  list of slugs
    2. Build / retrieve cached PersonAgent for each slug
    3. If 1 agent  → invoke directly, return [RAGResult]
    4. If N agents → invoke concurrently each agent (only their own CV),
                     then synthesize a unified answer from the individual results

Agent instances are cached in _agent_cache after the first build() so
that the embedding model is not reloaded on every request.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from src.agents.person_agent import PersonAgent, RAGResult
from src.agents.router import detect_agents

logger = logging.getLogger(__name__)

# Module-level cache: slug -> PersonAgent (already built)
_agent_cache: dict[str, PersonAgent] = {}


def _get_agent(slug: str) -> PersonAgent:
    """Return a built PersonAgent, constructing and caching it on first call."""
    if slug not in _agent_cache:
        logger.info("Initializing agent '%s'...", slug)
        agent = PersonAgent(slug).build()
        _agent_cache[slug] = agent
    return _agent_cache[slug]


def run(
    question: str,
    chat_history: List[BaseMessage] | None = None,
) -> List[RAGResult]:
    """
    Route the question and invoke the appropriate agent(s).

    Parameters
    ----------
    question : str
        User's question.
    chat_history : list[BaseMessage], optional
        Conversational context (LangChain message objects).

    Returns
    -------
    list[RAGResult]
        One result per detected agent, ordered by slug for consistency.
        Always contains at least one result.
    """
    if chat_history is None:
        chat_history = []

    slugs = detect_agents(question)

    if len(slugs) == 1:
        agent = _get_agent(slugs[0])
        return [agent.invoke(question, chat_history)]

    # Multiple agents — run concurrently, then synthesize
    results: dict[str, RAGResult] = {}

    def _invoke_one(slug: str) -> tuple[str, RAGResult]:
        agent = _get_agent(slug)
        return slug, agent.invoke(question, chat_history)

    with ThreadPoolExecutor(max_workers=len(slugs)) as executor:
        futures = {executor.submit(_invoke_one, slug): slug for slug in slugs}
        for future in as_completed(futures):
            slug, result = future.result()
            results[slug] = result

    # Ordered individual results
    ordered = [results[s] for s in sorted(results.keys())]

    # Synthesize: one final LLM call that receives all individual answers
    synthesis = _synthesize(question, ordered, chat_history)
    return [synthesis]


def _synthesize(
    question: str,
    individual_results: List[RAGResult],
    chat_history: List[BaseMessage],
) -> RAGResult:
    """
    Combine individual per-agent answers into a single unified response.

    Receives the ground-truth extracts from each person's CV (already
    retrieved and answered by their dedicated agent) and asks the LLM
    to compare / consolidate them without hallucinating.
    """
    from src import config  # avoid circular import at module load

    # Build context block from individual answers
    context_block = "\n\n".join(
        f"=== Información sobre {r.display_name} (extraída de su CV) ===\n{r.answer}"
        for r in individual_results
    )
    all_sources = [doc for r in individual_results for doc in r.source_documents]
    names_label = " vs ".join(r.display_name for r in individual_results)

    system = (
        "Eres un asistente que responde preguntas que involucran a varias personas. "
        "Se te proporcionan los datos extraídos individualmente del CV de cada persona. "
        "Usa EXCLUSIVAMENTE la información proporcionada. No inventes datos. "
        "Si falta información de alguna persona, indícalo claramente. "
        "Responde de forma estructurada y en el mismo idioma que la pregunta."
    )
    human = (
        "Información extraída de los CVs:\n\n{context}\n\n"
        "Pregunta: {question}\n\n"
        "Proporciona una respuesta completa basada únicamente en la información anterior."
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        MessagesPlaceholder("chat_history"),
        ("human", human),
    ])

    llm = ChatOpenAI(
        base_url=config.VLLM_BASE_URL,
        api_key=config.VLLM_API_KEY,
        model=config.VLLM_MODEL,
        temperature=0.2,
    )

    synthesis_answer = (prompt | llm | StrOutputParser()).invoke({
        "context": context_block,
        "question": question,
        "chat_history": chat_history,
    })

    logger.info("Synthesis complete for: %s", names_label)
    return RAGResult(
        agent_slug="synthesis",
        display_name=f"Comparación — {names_label}",
        answer=synthesis_answer,
        source_documents=all_sources,
    )


def preload_agents() -> None:
    """
    Pre-build all registered agents (embed model + Qdrant connection).

    Call this once at startup to avoid first-query latency.
    """
    from src import config
    for slug in config.AGENTS:
        _get_agent(slug)
