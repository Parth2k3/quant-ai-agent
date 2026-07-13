"""Central configuration. Every knob is an environment variable (or .env entry).

Defaults are chosen so the entire system runs locally with ZERO external
services and ZERO API keys:
    - DuckDB file instead of a database server (set DATABASE_URL for PostgreSQL)
    - Qdrant embedded local mode (set QDRANT_URL for a Qdrant server)
    - LLM auto-detection: uses Ollama if it is running, otherwise a
      deterministic mock mode so the full pipeline still works.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # Quant layer (structured data).                                     #
    # PostgreSQL: DATABASE_URL=postgresql+psycopg2://user:pw@host:5432/db #
    # ------------------------------------------------------------------ #
    database_url: str = f"duckdb:///{(DATA_DIR / 'market.duckdb').as_posix()}"

    # ------------------------------------------------------------------ #
    # Fundamental layer (vector store).                                  #
    # Qdrant server: QDRANT_URL=http://localhost:6333                    #
    # ------------------------------------------------------------------ #
    qdrant_url: str | None = None
    qdrant_path: str = str(DATA_DIR / "qdrant")
    qdrant_collection: str = "filings"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # ------------------------------------------------------------------ #
    # LLM. Provider: auto | ollama | openai | mock                       #
    #   auto   -> use Ollama if reachable, else mock                     #
    #   openai -> any OpenAI-compatible endpoint (Groq, LM Studio, vLLM) #
    #   mock   -> deterministic rule-based agents, no LLM required       #
    # ------------------------------------------------------------------ #
    llm_provider: str = "auto"
    llm_model: str = "llama3.1"
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str | None = None
    openai_api_key: str | None = None
    llm_temperature: float = 0.1

    # ------------------------------------------------------------------ #
    # Data sources                                                       #
    # ------------------------------------------------------------------ #
    # SEC EDGAR requires a descriptive User-Agent with a contact address.
    sec_user_agent: str = "AlphaDesk research agent contact@example.com"
    news_max_items: int = 20

    # ------------------------------------------------------------------ #
    # Serving                                                            #
    # ------------------------------------------------------------------ #
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    # ------------------------------------------------------------------ #
    # Agent behaviour                                                    #
    # ------------------------------------------------------------------ #
    max_pm_revisions: int = 2
    sql_max_retries: int = 2
    rag_top_k: int = 6


@lru_cache
def get_settings() -> Settings:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # Corporate TLS-inspection support (no-op on open networks; see certs.py).
    from . import certs

    certs.configure_certificates(DATA_DIR)
    return Settings()
