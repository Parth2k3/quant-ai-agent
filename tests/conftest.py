"""Shared pytest fixtures for the AlphaDesk test suite.

Every test is fully OFFLINE and fully ISOLATED:
    - a throwaway DuckDB file and a throwaway Qdrant local directory under
      pytest's tmp_path, so tests never touch ./data or a real server;
    - LLM_PROVIDER=mock, so no Ollama probe and no chat-model network calls;
    - the fastembed model is replaced by the deterministic HashingEmbedder,
      so no embedding-model download is ever attempted.

Teardown disposes the SQLAlchemy engine and closes the Qdrant local client.
This matters on Windows: both DuckDB and Qdrant local mode hold exclusive
file locks, and pytest cannot clean tmp directories while they are open.
"""
from __future__ import annotations

import pytest

import alphadesk.config as config
import alphadesk.db as db
import alphadesk.llm as llm
import alphadesk.vectorstore as vectorstore


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    """Isolate every test in a temp DuckDB + temp Qdrant + mock LLM sandbox."""
    monkeypatch.setenv("DATABASE_URL", f"duckdb:///{tmp_path.as_posix()}/test.duckdb")
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    # Drop every cached singleton so the new environment takes effect.
    config.get_settings.cache_clear()
    db.reset_engine()
    vectorstore.reset_client()
    llm.get_chat_model.cache_clear()

    # Force the offline embedder: no fastembed model download in tests.
    monkeypatch.setattr(
        vectorstore, "get_embedder", lambda: vectorstore.HashingEmbedder(384)
    )

    yield

    # Release file locks (DuckDB file, Qdrant local dir) before tmp cleanup.
    db.reset_engine()
    vectorstore.reset_client()
    config.get_settings.cache_clear()
    llm.get_chat_model.cache_clear()


@pytest.fixture
def seeded(sandbox):
    """Sandbox plus deterministic offline demo data for ticker TEST."""
    from alphadesk import sample_data

    sample_data.seed(["TEST"], days=400)
    return "TEST"
