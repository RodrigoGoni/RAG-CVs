"""
orchestrator.py
---------------
Delegates to the LangGraph StateGraph defined in graph.py.

Exposes the same public API that app.py and rag_chain.py expect:
    run(question, chat_history) -> list[RAGResult]
    preload_agents()

The actual routing logic (route_node → conditional_edge → rag_*_node →
synthesize_node) lives in graph.py.
"""

import logging
from typing import List

from langchain_core.messages import BaseMessage

from src.agents.graph import _agent_cache, _get_agent, rag_graph
from src.agents.person_agent import RAGResult

logger = logging.getLogger(__name__)


def run(
    question: str,
    chat_history: List[BaseMessage] | None = None,
) -> List[RAGResult]:
    """
    Invoca el StateGraph compilado con la pregunta y el historial de chat.

    El grafo se encarga de:
      1. Detectar qué agentes responden (route_node con re.search)
      2. Decidir la rama via conditional_edge (re.match)
      3. Invocar agente(s) y, si es necesario, sintetizar la respuesta

    Returns
    -------
    list[RAGResult]
        Siempre contiene al menos un resultado.
    """
    if chat_history is None:
        chat_history = []

    output = rag_graph.invoke({
        "question": question,
        "chat_history": chat_history,
        "target_slugs": [],
        "route_type": "",
        "individual_results": [],
        "final_results": [],
    })

    return output["final_results"]


def preload_agents() -> None:
    """
    Pre-construye todos los agentes registrados (modelo embed + conexión Qdrant).
    Llamar una vez al arrancar para evitar latencia en la primera query.
    """
    from src import config
    for slug in config.AGENTS:
        _get_agent(slug)
