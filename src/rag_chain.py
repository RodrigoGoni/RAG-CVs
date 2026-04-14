"""
rag_chain.py
------------
Compatibility shim — re-exports the multi-agent orchestrator interface.

The previous single-chain API (build_chain / invoke) is replaced by the
agent orchestration system. This module keeps the public surface minimal:
external code should use src.agents.orchestrator.run() directly.
"""

from src.agents.orchestrator import run, preload_agents
from src.agents.person_agent import RAGResult

__all__ = ["run", "preload_agents", "RAGResult"]
