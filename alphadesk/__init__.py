"""AlphaDesk: an autonomous multi-agent hedge fund analyst.

Layers:
    alphadesk.config       -- environment-driven settings (12-factor)
    alphadesk.schemas      -- Pydantic contracts for everything agents exchange
    alphadesk.db           -- structured quant store (DuckDB default, PostgreSQL optional)
    alphadesk.vectorstore  -- Qdrant (embedded local mode by default) + embeddings
    alphadesk.llm          -- chat-model factory (Ollama / OpenAI-compatible / mock)
    alphadesk.pipelines    -- data engineering: prices, macro, SEC filings
    alphadesk.agents       -- the four analyst personas + LangGraph orchestration
    alphadesk.api          -- FastAPI backend (JSON + NDJSON event stream)
    alphadesk.dashboard    -- Streamlit front-end
"""

__version__ = "0.1.0"
