"""
registry.py
-----------
Agent catalog.  Derives agent definitions from config.AGENTS so that
adding a new team member only requires updating config.py (or the .env).

Each entry exposes:
    slug         - unique lowercase key  (e.g. "rodrigo")
    display_name - human-readable name   (e.g. "Rodrigo")
    collection   - Qdrant collection     (e.g. "cv_rodrigo")
    pdf          - path to source PDF
"""

from src import config


def get_all_slugs() -> list[str]:
    """Return all registered agent slugs."""
    return list(config.AGENTS.keys())


def get_display_name(slug: str) -> str:
    """Return the display name for an agent slug."""
    return config.AGENTS[slug]["display_name"]


def get_collection(slug: str) -> str:
    """Return the Qdrant collection name for an agent slug."""
    return f"{config.QDRANT_COLLECTION_PREFIX}_{slug}"


def get_default_slug() -> str:
    """Return the default agent slug (used when no person is mentioned)."""
    return config.DEFAULT_AGENT
