"""
graph.py
--------
LangGraph StateGraph that orchestrates the multi-agent RAG pipeline.

Diagrama de flujo
-----------------

    __START__
        │
        ▼
    route_node          ← re.search() detecta slugs en la query
        │
        │  conditional_edge  (re.match para decidir la rama)
        ├─── route_type == "single" ──► rag_single_node
        │                                       │
        └─── route_type == "multi"  ──► rag_multi_node
                                                │
                                        synthesize_node
                                                │
                                         __END__ ◄──────────────┘

Nodos:
    route_node      — Detecta qué agentes responden (re.search sobre aliases).
    rag_single_node — Invoca 1 PersonAgent con su contexto propio.
    rag_multi_node  — Invoca N PersonAgents en paralelo (ThreadPoolExecutor).
    synthesize_node — LLM combina respuestas individuales en una única respuesta.

Conditional edge:
    _edge_decision(state) → usa re.match(r'^single$', state["route_type"])
    para elegir la rama correcta.
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Literal

from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from src import config
from src.agents.person_agent import PersonAgent, RAGResult
from src.agents.registry import get_all_slugs, get_default_slug, get_display_name

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class GraphState(TypedDict):
    """
    Shared state that flows between nodes.

    Fields
    ------
    question          : The user's original query.
    chat_history      : LangChain BaseMessage list for conversational memory.
    target_slugs      : Slugs of the agents that should respond (set by route_node).
    route_type        : "single" | "multi" (set by route_node, read by edge).
    individual_results: Per-agent RAGResult list (set by rag_* nodes).
    final_results     : Final list returned to the caller (set by synthesize or
                        passed through from rag_single_node).
    """
    question: str
    chat_history: List[BaseMessage]
    target_slugs: List[str]
    route_type: str
    individual_results: List[RAGResult]
    final_results: List[RAGResult]


# ---------------------------------------------------------------------------
# Agent cache  (shared with orchestrator for zero-cost reuse)
# ---------------------------------------------------------------------------

_agent_cache: dict[str, PersonAgent] = {}


def _get_agent(slug: str) -> PersonAgent:
    """Return a built PersonAgent, building and caching it on first call."""
    if slug not in _agent_cache:
        logger.info("Initializing agent '%s'...", slug)
        _agent_cache[slug] = PersonAgent(slug).build()
    return _agent_cache[slug]


# ---------------------------------------------------------------------------
# Alias patterns (used by route_node with re.search)
# ---------------------------------------------------------------------------

_ALIAS_PATTERNS: dict[str, str] = {
    "rodrigo": r"\brodrigo\b",
    "tomas":   r"\bto(?:m(?:á|a)s?)\b",
}


# ---------------------------------------------------------------------------
# Paso 2 — Conditional edge: tomador de la decisión
# ---------------------------------------------------------------------------

def _edge_decision(state: GraphState) -> Literal["rag_single", "rag_multi"]:
    """
    Conditional edge that decides the execution branch.

    Uses re.match to check the route_type token written by route_node.

        re.match(r'^single$', route_type)  →  "rag_single"
        otherwise                          →  "rag_multi"
    """
    if re.match(r"^single$", state["route_type"]):
        logger.debug("Edge decision → rag_single (slugs: %s)", state["target_slugs"])
        return "rag_single"
    logger.debug("Edge decision → rag_multi (slugs: %s)", state["target_slugs"])
    return "rag_multi"


# ---------------------------------------------------------------------------
# Paso 3a — Nodo: route_node
# ---------------------------------------------------------------------------

def route_node(state: GraphState) -> dict:
    """
    Detecta qué agentes deben responder usando re.search sobre la query.

    Para cada slug registrado se compila un patrón de alias y se busca
    en la pregunta.  Si ninguno hace match se usa el DEFAULT_AGENT.
    Escribe target_slugs y route_type en el estado.
    """
    query = state["question"].lower()
    matched: list[str] = []

    for slug in get_all_slugs():
        pattern = _ALIAS_PATTERNS.get(slug, rf"\b{re.escape(slug)}\b")
        if re.search(pattern, query, re.IGNORECASE):
            matched.append(slug)

    if not matched:
        matched = [get_default_slug()]

    route_type = "single" if len(matched) == 1 else "multi"

    logger.info("route_node → slugs=%s  type=%s", matched, route_type)
    return {"target_slugs": matched, "route_type": route_type}


# ---------------------------------------------------------------------------
# Paso 3b — Nodo: rag_single_node
# ---------------------------------------------------------------------------

def rag_single_node(state: GraphState) -> dict:
    """
    Invoca un único PersonAgent y escribe los resultados finales en el estado.
    """
    slug = state["target_slugs"][0]
    agent = _get_agent(slug)
    result = agent.invoke(state["question"], state["chat_history"])
    logger.info("rag_single_node → %s respondió (%d chars)", slug, len(result.answer))
    return {
        "individual_results": [result],
        "final_results": [result],
    }


# ---------------------------------------------------------------------------
# Paso 3c — Nodo: rag_multi_node
# ---------------------------------------------------------------------------

def rag_multi_node(state: GraphState) -> dict:
    """
    Invoca múltiples PersonAgents en paralelo (ThreadPoolExecutor).
    Cada agente responde SOLO sobre su propia persona.
    Los resultados individuales se pasan al nodo de síntesis.
    """
    def _invoke_one(slug: str) -> tuple[str, RAGResult]:
        agent = _get_agent(slug)
        return slug, agent.invoke(state["question"], state["chat_history"])

    results: dict[str, RAGResult] = {}
    slugs = state["target_slugs"]

    with ThreadPoolExecutor(max_workers=len(slugs)) as executor:
        futures = {executor.submit(_invoke_one, slug): slug for slug in slugs}
        for future in as_completed(futures):
            slug, result = future.result()
            results[slug] = result

    ordered = [results[s] for s in sorted(results.keys())]
    logger.info("rag_multi_node → %d agentes respondieron", len(ordered))
    return {"individual_results": ordered}


# ---------------------------------------------------------------------------
# Paso 3d — Nodo: synthesize_node
# ---------------------------------------------------------------------------

def synthesize_node(state: GraphState) -> dict:
    """
    Recibe las respuestas individuales de rag_multi_node y las combina
    en una única respuesta comparativa sin alucinar.

    El LLM recibe como contexto los fragmentos ya extraídos por cada agente,
    por lo que no puede inventar información que no esté en los CVs.
    """
    individual = state["individual_results"]

    context_block = "\n\n".join(
        f"=== Información sobre {r.display_name} (extraída de su CV) ===\n{r.answer}"
        for r in individual
    )
    all_sources = [doc for r in individual for doc in r.source_documents]
    names_label = " vs ".join(r.display_name for r in individual)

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
        "question": state["question"],
        "chat_history": state["chat_history"],
    })

    logger.info("synthesize_node → síntesis lista (%d chars)", len(synthesis_answer))

    synthesis_result = RAGResult(
        agent_slug="synthesis",
        display_name=f"Comparación — {names_label}",
        answer=synthesis_answer,
        source_documents=all_sources,
    )
    return {"final_results": [synthesis_result]}


# ---------------------------------------------------------------------------
# Paso 3e — Compilar el grafo
# ---------------------------------------------------------------------------

def build_graph():
    """
    Construye y compila el StateGraph con el flujo completo.

    Topología:
        START → route_node → (conditional_edge) → rag_single_node → END
                                               └→ rag_multi_node → synthesize_node → END
    """
    graph = StateGraph(GraphState)

    # Registrar nodos
    graph.add_node("route_node",     route_node)
    graph.add_node("rag_single_node", rag_single_node)
    graph.add_node("rag_multi_node",  rag_multi_node)
    graph.add_node("synthesize_node", synthesize_node)

    # Edges fijos
    graph.add_edge(START, "route_node")
    graph.add_edge("rag_multi_node", "synthesize_node")
    graph.add_edge("rag_single_node", END)
    graph.add_edge("synthesize_node", END)

    # Conditional edge: tomador de la decisión (usa re.match internamente)
    graph.add_conditional_edges(
        "route_node",
        _edge_decision,
        {
            "rag_single": "rag_single_node",
            "rag_multi":  "rag_multi_node",
        },
    )

    compiled = graph.compile()
    logger.info("LangGraph compilado correctamente.")
    return compiled


# Instancia única del grafo compilado (se construye al importar el módulo)
rag_graph = build_graph()
