"""Chat-model factory.

Providers (all free options):
    ollama  -- local open-weight models via Ollama (default when reachable)
    openai  -- any OpenAI-compatible endpoint: Groq free tier, LM Studio, vLLM
    mock    -- returns None; agents fall back to deterministic rule-based logic
               so the whole system runs with no LLM at all
    auto    -- ollama if reachable else mock

Agents must treat `get_chat_model() is None` as "mock mode".
"""
from __future__ import annotations

from functools import lru_cache

import requests

from .config import get_settings


def _ollama_reachable(base_url: str, timeout: float = 2.0) -> bool:
    try:
        r = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
        return r.ok
    except requests.RequestException:
        return False


@lru_cache
def get_chat_model():
    """Return a LangChain BaseChatModel, or None for mock mode."""
    s = get_settings()
    provider = s.llm_provider.lower()

    if provider == "auto":
        provider = "ollama" if _ollama_reachable(s.ollama_base_url) else "mock"

    if provider == "mock":
        return None

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=s.llm_model,
            base_url=s.ollama_base_url,
            temperature=s.llm_temperature,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=s.llm_model,
            base_url=s.openai_base_url,
            api_key=s.openai_api_key or "not-needed",
            temperature=s.llm_temperature,
        )

    raise ValueError(f"unknown LLM_PROVIDER: {s.llm_provider}")


def llm_available() -> bool:
    return get_chat_model() is not None


def active_provider() -> str:
    s = get_settings()
    if s.llm_provider.lower() == "auto":
        return "ollama" if llm_available() else "mock"
    return s.llm_provider.lower()
