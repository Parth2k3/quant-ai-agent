"""Data engineering pipelines: the Big Data and Knowledge Layer.

Submodules:
    market_data  -- yfinance OHLCV bars -> prices table (DuckDB/PostgreSQL)
    macro_data   -- macro indicators (VIX, rates, dollar, oil, gold, S&P)
    sec_filings  -- SEC EDGAR filings -> chunked text -> Qdrant vector store
    run_all      -- CLI that orchestrates all three pipelines
"""
