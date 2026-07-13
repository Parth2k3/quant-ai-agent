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

# Configure corporate-proxy CA trust BEFORE any HTTP library issues a request
# (yfinance/curl_cffi read CURL_CA_BUNDLE per request, but only if it is set
# in the environment by then). Idempotent, cheap, and a no-op when the user
# already manages CA env vars or sets ALPHADESK_AUTO_CA=0.
from .certs import configure_certificates as _configure_certificates
from .config import DATA_DIR as _DATA_DIR

_configure_certificates(_DATA_DIR)
