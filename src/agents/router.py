"""
router.py
---------
Detects which agent(s) should respond to a user query.

Strategy (two-layer, in order of priority):
    1. Keyword matching  — fast, zero-latency name detection in the query text.
    2. LLM routing       — calls vLLM with a structured prompt for ambiguous cases.
       (disabled if vLLM is unavailable; falls back to keyword result)

If no agent is detected by either layer, the DEFAULT_AGENT is returned.
"""

import json
import logging
from typing import Optional

import requests

from src import config
from src.agents.registry import get_all_slugs, get_default_slug, get_display_name

logger = logging.getLogger(__name__)

# Extra aliases per agent (lowercase).  Extend this dict if someone's name
# appears differently in typical queries.
_ALIASES: dict[str, list[str]] = {
    "rodrigo": ["rodrigo"],
    "tomas": ["tomas", "tomás", "tom"],
}


def _keyword_detect(query: str) -> list[str]:
    """
    Fast substring search for agent names / aliases in the query.

    Returns list of matching slugs (may be empty).
    """
    q_lower = query.lower()
    matched = []
    for slug in get_all_slugs():
        aliases = _ALIASES.get(slug, [slug, get_display_name(slug).lower()])
        if any(alias in q_lower for alias in aliases):
            matched.append(slug)
    return matched


def _llm_detect(query: str) -> Optional[list[str]]:
    """
    Ask vLLM to identify which people from the registered agents are mentioned.

    Returns list of slugs, or None if the LLM call fails.
    """
    slugs = get_all_slugs()
    names_str = ", ".join(
        f"{slug} ({get_display_name(slug)})" for slug in slugs
    )
    prompt = (
        f"From this list of people: [{names_str}], "
        "identify which ones are mentioned or asked about in the following query. "
        "Reply with ONLY a JSON array of slugs (lowercase keys), e.g. [\"rodrigo\"] "
        "or [] if nobody is mentioned. Do not add any explanation.\n\n"
        f"Query: {query}"
    )
    try:
        response = requests.post(
            f"{config.VLLM_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {config.VLLM_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": config.VLLM_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 64,
            },
            timeout=10,
        )
        response.raise_for_status()
        raw = response.json()["choices"][0]["message"]["content"].strip()
        # Extract JSON array even if model adds surrounding text
        start = raw.find("[")
        end = raw.rfind("]") + 1
        if start == -1 or end == 0:
            return None
        detected: list[str] = json.loads(raw[start:end])
        # Validate slugs
        valid = [s for s in detected if s in slugs]
        return valid
    except Exception as exc:
        logger.warning("LLM routing failed (%s), using keyword fallback.", exc)
        return None


def detect_agents(query: str) -> list[str]:
    """
    Determine which agent(s) should handle the query.

    Returns
    -------
    list[str]
        One or more agent slugs.  Guaranteed to be non-empty:
        falls back to [DEFAULT_AGENT] if nothing is detected.
    """
    # Layer 1: keyword
    matched = _keyword_detect(query)
    if matched:
        logger.info("Router (keyword): %s", matched)
        return matched

    # Layer 2: LLM
    llm_result = _llm_detect(query)
    if llm_result:
        logger.info("Router (LLM): %s", llm_result)
        return llm_result

    # Fallback: default agent
    default = get_default_slug()
    logger.info("Router: no agent detected, using default '%s'.", default)
    return [default]
