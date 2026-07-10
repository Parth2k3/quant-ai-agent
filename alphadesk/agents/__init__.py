"""AlphaDesk analyst agents.

Four cooperating agents form the desk:

- fundamental: RAG analyst over indexed SEC filings (Qdrant).
- quant: text-to-SQL analyst over the price warehouse (DuckDB/PostgreSQL).
- sentiment: news sentiment analyst (VADER scoring, LLM commentary).
- portfolio_manager: synthesizer with a deterministic rubric and a
  self-correction validator loop.

Orchestration lives in :mod:`alphadesk.agents.graph` (LangGraph). Every agent
runs in two modes: LLM mode (a chat model is available) and mock mode
(deterministic rule-based logic over the same retrieved data), so the full
pipeline works with no LLM at all.
"""
