# AlphaDesk

AlphaDesk is an autonomous, multi-agent hedge fund analyst desk that runs
entirely on your machine. A team of four specialized AI agents -- a
Fundamental Analyst, a Quantitative Analyst, a Sentiment Analyst, and a
Portfolio Manager -- collaborates through a LangGraph workflow to turn raw
market data, SEC filings, and news headlines into a single strictly-typed
`InvestmentThesis` JSON document. Every layer degrades gracefully: with zero
API keys, zero external services, and zero network access the whole system
still runs end to end using an embedded DuckDB warehouse, an embedded Qdrant
vector store, deterministic offline embeddings, synthetic sample data, and a
deterministic mock-LLM mode. Point the same code at PostgreSQL, a Qdrant
server, Airflow, and a real LLM and it becomes a small production stack.

## Architecture

```
      +-----------------------------------------------------------+
      |            Airflow DAGs   /   run_all CLI                 |
      |        (scheduled or one-shot data ingestion)             |
      +-----------------------------+-----------------------------+
                                    |
              +---------------------+---------------------+
              |                                           |
   +----------v-----------+                   +-----------v----------+
   |  yfinance            |                   |  SEC EDGAR           |
   |  prices + macro      |                   |  10-K / 10-Q filings |
   +----------+-----------+                   +-----------+----------+
              |                                           |
   +----------v-----------+                   +-----------v----------+
   |  DuckDB / PostgreSQL |                   |  Qdrant              |
   |  (price warehouse)   |                   |  (filing chunks +    |
   |                      |                   |   embeddings)        |
   +----------+-----------+                   +-----------+----------+
              |                                           |
              |     +-------------------------------+     |
              +----->        LangGraph desk         <-----+
                    |                               |
                    |  Quant       Fundamental      |
                    |  Analyst     Analyst (RAG)    |
                    |                               |
                    |        Sentiment Analyst      |
                    |               |               |
                    |      Portfolio Manager        |
                    |               |               |
                    |   Hallucination Validator     |
                    |        |            ^         |
                    |        |  fail:     |         |
                    |        +--revise----+         |
                    |        (self-correction loop) |
                    +---------------+---------------+
                                    |
                          +---------v---------+
                          |      FastAPI      |
                          |  /analyze  (JSON) |
                          |  /analyze/stream  |
                          +---------+---------+
                                    |
                          +---------v---------+
                          |     Streamlit     |
                          |     dashboard     |
                          +-------------------+
```

## The Agents

| Agent | Persona | Tool | What it does |
|---|---|---|---|
| Fundamental Analyst | Skeptical filings lawyer | RAG over Qdrant | Retrieves 10-K/10-Q chunks (risk factors, MD&A) from the vector store and produces a `FundamentalReport`: summary plus risk factors, each backed by verbatim citations with chunk ids. |
| Quantitative Analyst | Data-driven statistician | Text-to-SQL against the price warehouse | Generates SQL over the `prices`/`macro_indicators` tables and computes momentum, volatility, drawdown, and RSI metrics. Every query passes through a read-only guardrail (`validate_readonly`) that allows exactly one SELECT/WITH statement and rejects any write keyword or statement stacking. |
| Sentiment Analyst | News-desk speed reader | Yahoo Finance news + RSS, scored by VADER | Pulls recent headlines, scores each with the VADER compound score, and aggregates into a `SentimentReport` with a labeled score in [-1, 1]. |
| Portfolio Manager | Decision maker of last resort | Synthesis + Pydantic-enforced JSON + hallucination validator | Merges the three reports into a strict `InvestmentThesis` (BUY/HOLD/SELL, confidence, bull/bear case). A validator then checks every citation's chunk id against the chunks that were actually retrieved; a fabricated citation sends the thesis back around the revision loop (up to `MAX_PM_REVISIONS` times). |

## Quickstart (Windows PowerShell)

The scripted path:

```powershell
scripts\setup.ps1     # create .venv and install requirements
scripts\demo.ps1      # seed offline data, run an analysis, start the API + dashboard
```

The manual path:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Option A: fully offline synthetic demo data (no network needed)
python -m alphadesk.sample_data --tickers NVDA

# Option B: real market data + SEC filings
python -m alphadesk.pipelines.run_all --tickers NVDA AAPL --period 5y
# (add --skip-filings to skip EDGAR)

# Run one analysis from the command line
python -m alphadesk.analyze NVDA

# Serve the API (http://127.0.0.1:8000) ...
python -m alphadesk.api

# ... and, in a second terminal, the dashboard
streamlit run alphadesk/dashboard.py
```

The same on Linux/macOS (bash):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m alphadesk.sample_data --tickers NVDA        # offline demo data
# or: python -m alphadesk.pipelines.run_all --tickers NVDA AAPL --period 5y

python -m alphadesk.analyze NVDA
python -m alphadesk.api
streamlit run alphadesk/dashboard.py
```

API surface:

| Endpoint | Description |
|---|---|
| `GET /health` | Liveness plus active configuration summary |
| `GET /tickers` | Tickers currently available in the warehouse |
| `GET /prices/{ticker}?days=365` | Recent price history for charting |
| `POST /analyze` | Body `{"ticker": "NVDA"}`; returns a full `InvestmentThesis` JSON |
| `GET /analyze/stream?ticker=NVDA` | NDJSON stream, one `AgentEvent` per line; the last event has `type="final"` and carries the thesis in `payload` |

## LLM modes

Everything works with **no LLM at all** -- that is the default out of the box.

| Mode | Setup | Behavior |
|---|---|---|
| `mock` (default via `auto`) | None. Zero setup, zero keys. | Agents use deterministic rule-based logic: real SQL metrics, real retrieval, real VADER scores, and a rule-based Portfolio Manager. Perfect for demos, CI, and air-gapped machines. |
| `ollama` | Install Ollama, then `ollama pull llama3.1` | Local open-weight model. With `LLM_PROVIDER=auto`, AlphaDesk uses Ollama automatically whenever it is reachable at `OLLAMA_BASE_URL`. |
| `openai` | Any OpenAI-compatible endpoint | Works with the Groq free tier, LM Studio, vLLM, or OpenAI itself. Example for Groq: `LLM_PROVIDER=openai`, `OPENAI_BASE_URL=https://api.groq.com/openai/v1`, `OPENAI_API_KEY=gsk_...`, `LLM_MODEL=llama-3.1-8b-instant`. |

`LLM_PROVIDER=auto` (the default) picks Ollama if it is running, otherwise
falls back to mock mode -- the pipeline never fails because an LLM is missing.

## Configuration

All settings are environment variables (or entries in a `.env` file at the
project root). Defaults are chosen so the system runs with no configuration.

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `duckdb:///<project>/data/market.duckdb` | SQLAlchemy URL for the price warehouse. Set to `postgresql+psycopg2://user:pw@host:5432/db` for PostgreSQL. |
| `QDRANT_URL` | (unset) | Qdrant server URL, e.g. `http://localhost:6333`. When unset, embedded local mode is used. |
| `QDRANT_PATH` | `<project>/data/qdrant` | On-disk location for Qdrant embedded local mode. |
| `QDRANT_COLLECTION` | `filings` | Vector collection name. |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed (ONNX) embedding model. |
| `EMBEDDING_DIM` | `384` | Embedding dimensionality. |
| `LLM_PROVIDER` | `auto` | `auto`, `ollama`, `openai`, or `mock`. |
| `LLM_MODEL` | `llama3.1` | Model name for the active provider. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint. |
| `OPENAI_BASE_URL` | (unset) | Base URL of any OpenAI-compatible endpoint. |
| `OPENAI_API_KEY` | (unset) | API key for the OpenAI-compatible endpoint. |
| `LLM_TEMPERATURE` | `0.1` | Sampling temperature. |
| `SEC_USER_AGENT` | `AlphaDesk research agent contact@example.com` | Required by SEC EDGAR: a descriptive User-Agent with a contact address. Set your own before ingesting filings. |
| `NEWS_MAX_ITEMS` | `20` | Maximum headlines fetched per ticker. |
| `API_HOST` | `127.0.0.1` | FastAPI bind host. |
| `API_PORT` | `8000` | FastAPI bind port. |
| `MAX_PM_REVISIONS` | `2` | Maximum self-correction loops after a failed validation. |
| `SQL_MAX_RETRIES` | `2` | Retries for the quant agent's generated SQL. |
| `RAG_TOP_K` | `6` | Chunks retrieved per fundamental query. |

## Production topology

For a client/server setup, `docker compose up` starts:

- **postgres** -- the price warehouse (`DATABASE_URL` switches the app over);
- **qdrant** -- the vector store in server mode (`QDRANT_URL`);
- **airflow** (standalone) -- scheduled ingestion. The DAGs mirror the CLI
  pipelines: a daily market-data DAG (prices + macro via yfinance) and a
  filings DAG that pulls new 10-K/10-Q documents from EDGAR, chunks them,
  and upserts embeddings into Qdrant.

Add the serving layer with the `serve` profile:

```bash
docker compose --profile serve up
```

which additionally starts the **api** (FastAPI) and **dashboard** (Streamlit)
containers pointed at postgres and qdrant.

## Example output

`POST /analyze` with `{"ticker": "NVDA"}` returns an `InvestmentThesis`
(abbreviated):

```json
{
  "ticker_symbol": "NVDA",
  "generated_at": "2026-07-10T14:32:11Z",
  "quantitative_metrics": {
    "last_close": 172.41,
    "ma_50": 165.87,
    "ma_200": 148.02,
    "annualized_volatility": 0.44,
    "rsi_14": 61.3,
    "max_drawdown_1y": -0.21,
    "return_1m": 0.052,
    "return_3m": 0.118,
    "return_1y": 0.37,
    "avg_volume_30d": 41250000.0,
    "as_of": "2026-07-09"
  },
  "risk_factors": [
    {
      "title": "Supply chain concentration",
      "detail": "Reliance on a limited number of foundry partners for leading-edge nodes exposes revenue to single-source disruption.",
      "severity": "high",
      "citations": [
        {
          "chunk_id": "3f9d2c1e-8a41-5c77-9b02-6d5f4e8a1b23",
          "source": "10-K 2025 Item 1A",
          "quote": "we depend on a limited number of manufacturing partners",
          "score": 0.83
        }
      ]
    }
  ],
  "news_sentiment_score": 0.34,
  "news_sentiment_label": "positive",
  "fundamental_summary": "Filings emphasize supply concentration, export controls, and customer concentration...",
  "bull_case": "Price is above both the 50- and 200-day averages with positive news flow...",
  "bear_case": "Export-control risk and high volatility could compress multiples...",
  "final_recommendation": "BUY",
  "confidence": 0.72,
  "rationale": "Positive momentum and sentiment outweigh the cited filing risks at current levels.",
  "data_quality_warnings": []
}
```

## Project layout

```
alphadesk/
  config.py               central settings (env-driven, .env supported)
  schemas.py              Pydantic contracts for every agent artifact
  db.py                   SQL warehouse (DuckDB/PostgreSQL) + read-only SQL guardrail
  vectorstore.py          Qdrant + embeddings (fastembed, offline hashing fallback)
  llm.py                  chat-model factory (ollama / openai / mock / auto)
  sample_data.py          offline synthetic demo data (prices, macro, filing text)
  analyze.py              CLI: python -m alphadesk.analyze NVDA
  api.py                  FastAPI app: python -m alphadesk.api
  dashboard.py            Streamlit UI: streamlit run alphadesk/dashboard.py
  pipelines/
    market_data.py        yfinance price ingestion
    macro_data.py         macro indicator ingestion (VIX, US10Y, DXY, ...)
    sec_filings.py        EDGAR 10-K/10-Q -> chunk -> embed -> Qdrant
    run_all.py            CLI orchestrator for all pipelines
  agents/
    tools.py              shared agent tools (news fetching, retrieval, SQL)
    quant.py              Quantitative Analyst
    fundamental.py        Fundamental Analyst (RAG)
    sentiment.py          Sentiment Analyst (VADER)
    portfolio_manager.py  synthesis + hallucination validator
    graph.py              LangGraph wiring: run_analysis / stream_analysis
tests/                    offline pytest suite (no network required)
scripts/                  setup + demo scripts (PowerShell and bash)
docker-compose.yml        postgres + qdrant + airflow; --profile serve adds api + dashboard
requirements.txt
```

## Testing

```powershell
.venv\Scripts\Activate.ps1
pytest
```

The suite is fully offline: it uses a temporary DuckDB file, a temporary
embedded Qdrant directory, the deterministic hashing embedder (no model
download), canned news headlines, and the mock LLM. No test touches the
network or your `./data` directory.

## Troubleshooting

- **TLS errors on corporate networks** (`curl: (60) SSL certificate problem:
  unable to get local issuer certificate` from yfinance/EDGAR/model
  downloads). Corporate proxies re-sign HTTPS with an internal root CA that
  Python's certifi bundle does not know. On Windows, AlphaDesk handles this
  automatically at import time: `alphadesk/certs.py` merges the OS
  certificate store into `data/ca-bundle.pem` and exports
  `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, and `SSL_CERT_FILE` (verification
  stays ON). Disable with `ALPHADESK_AUTO_CA=0`, or pre-set any of those env
  vars to manage CA bundles yourself.
- **Corporate proxy blocks the embedding model download.** AlphaDesk already
  disables HuggingFace's Xet transfer backend (`HF_HUB_DISABLE_XET=1`), whose
  CAS endpoint many proxies block, and downloads over the plain CDN. If the
  download still fails, the vector store falls back to a deterministic
  hashing embedder with a warning: everything keeps working with reduced
  retrieval quality. If filings were ingested with one embedder and queried
  with another, a warning tells you to re-ingest (`python -m
  alphadesk.pipelines.run_all --tickers ...`).
- **SEC EDGAR returns 403 or blocks requests.** EDGAR requires a descriptive
  `User-Agent` including a contact address. Set `SEC_USER_AGENT` to something
  like `YourName your.email@example.com` before running the filings pipeline.
- **yfinance rate limits / empty frames.** Yahoo throttles aggressive
  clients. Re-run later, ingest fewer tickers per run, or use
  `python -m alphadesk.sample_data` for offline development.
- **"database is locked" / Qdrant storage already in use.** DuckDB files and
  Qdrant embedded local mode are single-process. Stop the API (and the
  dashboard) before re-running ingestion locally, or switch to PostgreSQL
  (`DATABASE_URL`) and a Qdrant server (`QDRANT_URL`), which support
  concurrent access.

## Disclaimer

AlphaDesk is an educational research demo of multi-agent LLM orchestration.
It is not investment advice, and its output must not be used to make
investment decisions.
