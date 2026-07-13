"""AlphaDesk Streamlit dashboard.

Run with:
    streamlit run alphadesk/dashboard.py

Talks to the FastAPI backend when it is reachable; otherwise falls back to
running the agent graph in-process so the demo works with a single command.
"""
# Streamlit puts the script's directory (alphadesk/) on sys.path, not the
# project root, so absolute `alphadesk.*` imports need this shim first.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
from typing import Any, Iterator

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

from alphadesk.config import get_settings
from alphadesk.schemas import AnalyzeRequest

PERSONAS: dict[str, str] = {
    "fundamental": "Fundamental Analyst",
    "quant": "Quantitative Analyst",
    "sentiment": "Sentiment Analyst",
    "portfolio_manager": "Portfolio Manager",
}
FEED_SNIPPET_CHARS = 600
PRICE_WINDOW_DAYS = 365


# --------------------------------------------------------------------------- #
# Backend access (API first, in-process fallback)                              #
# --------------------------------------------------------------------------- #
def check_api(api_base: str) -> dict[str, Any] | None:
    """Return /health JSON if the API answers within 2s, else None."""
    try:
        resp = requests.get(f"{api_base.rstrip('/')}/health", timeout=2)
        if resp.ok:
            return resp.json()
    except (requests.RequestException, ValueError):
        pass
    return None


def local_provider() -> str:
    """LLM provider name when running in-process (API offline)."""
    try:
        from alphadesk import llm

        return llm.active_provider()
    except Exception:
        return "unknown"


def iter_api_events(api_base: str, ticker: str) -> Iterator[dict[str, Any]]:
    """Yield AgentEvent dicts from the API's NDJSON stream."""
    url = f"{api_base.rstrip('/')}/analyze/stream"
    resp = requests.get(url, params={"ticker": ticker}, stream=True, timeout=(5, 600))
    if resp.status_code != 200:
        detail = ""
        try:
            detail = resp.json().get("detail", "")
        except ValueError:
            detail = resp.text[:200]
        raise RuntimeError(f"API stream returned HTTP {resp.status_code}: {detail}")
    for line in resp.iter_lines(decode_unicode=True):
        if not line or not line.strip():
            continue
        try:
            event = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(event, dict):
            yield event


def iter_local_events(ticker: str) -> Iterator[dict[str, Any]]:
    """Yield AgentEvent dicts by running the agent graph in-process."""
    from alphadesk.agents.graph import stream_analysis

    for event in stream_analysis(ticker):
        yield event.model_dump(mode="json")


def load_prices(ticker: str, api_base: str, api_online: bool) -> pd.DataFrame | None:
    """Last ~365 days of OHLCV rows via the API, else straight from the DB."""
    if api_online:
        try:
            resp = requests.get(
                f"{api_base.rstrip('/')}/prices/{ticker}",
                params={"days": PRICE_WINDOW_DAYS},
                timeout=10,
            )
            if resp.ok:
                rows = resp.json().get("rows", [])
                if rows:
                    return pd.DataFrame(rows)
                return None
        except (requests.RequestException, ValueError):
            pass  # fall back to the in-process path below
    try:
        from alphadesk import db

        df = db.run_sql(
            "SELECT trade_date, open, high, low, close, volume FROM prices "
            "WHERE ticker = :ticker ORDER BY trade_date ASC",
            {"ticker": ticker},
        )
    except Exception:
        return None
    if df.empty:
        return None
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    cutoff = df["trade_date"].max() - pd.Timedelta(days=PRICE_WINDOW_DAYS)
    return df[df["trade_date"] >= cutoff].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Live agent feed rendering                                                    #
# --------------------------------------------------------------------------- #
def _snippet(text: str, limit: int = FEED_SNIPPET_CHARS) -> str:
    flat = str(text).strip()
    if len(flat) > limit:
        return flat[:limit].rstrip() + "..."
    return flat


def render_event(container: Any, event: dict[str, Any]) -> None:
    """Append one event to a persona's st.status container."""
    etype = event.get("type", "status")
    content = str(event.get("content", ""))
    if etype == "tool_call":
        container.code(_snippet(content), language=None)
    elif etype == "warning":
        container.markdown(f"**[WARN]** {_snippet(content)}")
    elif etype == "final":
        container.markdown("Final thesis delivered.")
    elif content.strip():
        container.markdown(_snippet(content))


def consume_events(
    events_iter: Iterator[dict[str, Any]],
    containers: dict[str, Any],
    system_area: Any,
) -> dict[str, Any] | None:
    """Render events live into the persona containers; return the thesis dict.

    The agents run sequentially, so when a new persona starts emitting we mark
    the previous persona's container complete; the rest complete at the end.
    """
    thesis_payload: dict[str, Any] | None = None
    previous_agent: str | None = None
    for event in events_iter:
        st.session_state.events.append(event)
        agent = str(event.get("agent", "system"))
        if agent in containers:
            if previous_agent and previous_agent != agent:
                containers[previous_agent].update(state="complete")
            previous_agent = agent
            render_event(containers[agent], event)
        else:
            content = str(event.get("content", "")).strip()
            if content:
                system_area.warning(f"[{agent}] {_snippet(content)}")
        if event.get("type") == "final" and isinstance(event.get("payload"), dict):
            thesis_payload = event["payload"]
    for container in containers.values():
        container.update(state="complete")
    return thesis_payload


def replay_events(containers: dict[str, Any], system_area: Any) -> None:
    """Re-render the stored transcript after a Streamlit rerun."""
    for event in st.session_state.events:
        agent = str(event.get("agent", "system"))
        if agent in containers:
            render_event(containers[agent], event)
        else:
            content = str(event.get("content", "")).strip()
            if content:
                system_area.warning(f"[{agent}] {_snippet(content)}")
    if st.session_state.events:
        for container in containers.values():
            container.update(state="complete")


# --------------------------------------------------------------------------- #
# Results section                                                              #
# --------------------------------------------------------------------------- #
def _fmt_money(value: Any) -> str:
    return f"{float(value):,.2f}" if value is not None else "n/a"


def _fmt_pct(value: Any) -> str:
    return f"{float(value):.1%}" if value is not None else "n/a"


def _fmt_num(value: Any, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}" if value is not None else "n/a"


def price_chart(df: pd.DataFrame, ticker: str) -> go.Figure:
    """Candlestick chart with MA50/MA200 overlays computed in pandas."""
    df = df.copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date")
    df["ma_50"] = df["close"].rolling(50).mean()
    df["ma_200"] = df["close"].rolling(200).mean()
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=df["trade_date"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name=ticker,
        )
    )
    fig.add_trace(
        go.Scatter(x=df["trade_date"], y=df["ma_50"], mode="lines", name="MA50",
                   line=dict(width=1.5, color="#ff7f0e"))
    )
    fig.add_trace(
        go.Scatter(x=df["trade_date"], y=df["ma_200"], mode="lines", name="MA200",
                   line=dict(width=1.5, color="#9467bd"))
    )
    fig.update_layout(
        title=f"{ticker} price - last {PRICE_WINDOW_DAYS} days",
        height=450,
        xaxis_rangeslider_visible=False,
        margin=dict(l=40, r=20, t=50, b=30),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1.0),
    )
    return fig


def sentiment_gauge(score: float) -> go.Figure:
    """Gauge for the news sentiment compound score in [-1, 1]."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"valueformat": ".2f"},
            title={"text": "News sentiment"},
            gauge={
                "axis": {"range": [-1, 1], "tickvals": [-1, -0.5, 0, 0.5, 1]},
                "bar": {"color": "#1f77b4"},
                "steps": [
                    {"range": [-1, -0.15], "color": "#f5c6cb"},
                    {"range": [-0.15, 0.15], "color": "#e9ecef"},
                    {"range": [0.15, 1], "color": "#c3e6cb"},
                ],
            },
        )
    )
    fig.update_layout(height=320, margin=dict(l=30, r=30, t=60, b=10))
    return fig


def render_results(thesis: dict[str, Any], api_base: str, api_online: bool) -> None:
    """Recommendation banner, metrics, charts, risks, cases, raw JSON."""
    ticker = str(thesis.get("ticker_symbol", "?"))
    recommendation = str(thesis.get("final_recommendation", "HOLD"))
    confidence = float(thesis.get("confidence", 0.0) or 0.0)
    banner = f"{ticker}: {recommendation} (confidence {confidence:.0%})"
    if recommendation == "BUY":
        st.success(banner)
    elif recommendation == "SELL":
        st.error(banner)
    else:
        st.warning(banner)

    metrics = thesis.get("quantitative_metrics") or {}
    cols = st.columns(7)
    cols[0].metric("Last close", _fmt_money(metrics.get("last_close")))
    cols[1].metric("MA50", _fmt_money(metrics.get("ma_50")))
    cols[2].metric("MA200", _fmt_money(metrics.get("ma_200")))
    cols[3].metric("1y return", _fmt_pct(metrics.get("return_1y")))
    cols[4].metric("Ann. vol", _fmt_pct(metrics.get("annualized_volatility")))
    cols[5].metric("RSI 14", _fmt_num(metrics.get("rsi_14"), 1))
    cols[6].metric("Sentiment", _fmt_num(thesis.get("news_sentiment_score")))

    chart_col, gauge_col = st.columns([2, 1])
    with chart_col:
        prices_df = load_prices(ticker, api_base, api_online)
        if prices_df is None or prices_df.empty:
            st.info(f"No price history available for {ticker}.")
        else:
            st.plotly_chart(price_chart(prices_df, ticker), use_container_width=True)
    with gauge_col:
        score = float(thesis.get("news_sentiment_score", 0.0) or 0.0)
        st.plotly_chart(sentiment_gauge(score), use_container_width=True)
        st.caption(f"Label: {thesis.get('news_sentiment_label', 'neutral')}")

    summary = str(thesis.get("fundamental_summary", "")).strip()
    if summary:
        st.subheader("Fundamental summary")
        st.markdown(summary)

    st.subheader("Risk factors")
    risk_factors = thesis.get("risk_factors") or []
    if not risk_factors:
        st.info("No risk factors identified.")
    for i, factor in enumerate(risk_factors):
        title = str(factor.get("title") or f"Risk {i + 1}")
        severity = str(factor.get("severity", "medium"))
        with st.expander(f"{title} (severity: {severity})"):
            st.markdown(str(factor.get("detail", "")))
            for citation in factor.get("citations") or []:
                quote = str(citation.get("quote", "")).strip()
                source = str(citation.get("source", "")).strip()
                if quote or source:
                    st.markdown(f"> {quote}\n\nSource: {source or 'unknown'}")

    bull_col, bear_col, rationale_col = st.columns(3)
    with bull_col:
        st.subheader("Bull case")
        st.markdown(str(thesis.get("bull_case") or "n/a"))
    with bear_col:
        st.subheader("Bear case")
        st.markdown(str(thesis.get("bear_case") or "n/a"))
    with rationale_col:
        st.subheader("PM rationale")
        st.markdown(str(thesis.get("rationale") or "n/a"))

    for warning in thesis.get("data_quality_warnings") or []:
        st.warning(f"[Data quality] {warning}")

    payload = json.dumps(thesis, indent=2, default=str)
    with st.expander("Raw thesis JSON"):
        st.json(thesis)
    st.download_button(
        "Download thesis JSON",
        data=payload,
        file_name=f"{ticker}_thesis.json",
        mime="application/json",
    )


# --------------------------------------------------------------------------- #
# Page                                                                         #
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title="AlphaDesk - Autonomous Hedge Fund Analyst", layout="wide")
    settings = get_settings()

    if "events" not in st.session_state:
        st.session_state.events = []
    if "thesis" not in st.session_state:
        st.session_state.thesis = None

    with st.sidebar:
        st.title("AlphaDesk")
        ticker_input = st.text_input("Ticker", value="NVDA")
        api_base = st.text_input(
            "API base URL", value=f"http://{settings.api_host}:{settings.api_port}"
        )
        health = check_api(api_base)
        if health is not None:
            st.success("API online")
            provider = health.get("llm_provider") or "unknown"
        else:
            st.warning("API offline - running in-process")
            provider = local_provider()
        st.caption(f"LLM provider: {provider}")
        run_clicked = st.button("Run analysis", type="primary", use_container_width=True)

    st.title("AlphaDesk - Autonomous Hedge Fund Analyst Desk")

    clean_ticker: str | None = None
    if run_clicked:
        try:
            clean_ticker = AnalyzeRequest(ticker=ticker_input).ticker
        except Exception:
            st.error(f"Invalid ticker: {ticker_input!r}. Use 1-10 alphanumeric characters.")
            run_clicked = False
        if run_clicked:
            st.session_state.events = []
            st.session_state.thesis = None

    st.subheader("Agent desk feed")
    system_area = st.container()
    containers = {key: st.status(label, expanded=True) for key, label in PERSONAS.items()}

    if run_clicked and clean_ticker:
        try:
            if health is not None:
                events_iter = iter_api_events(api_base, clean_ticker)
            else:
                events_iter = iter_local_events(clean_ticker)
            thesis_payload = consume_events(events_iter, containers, system_area)
            st.session_state.thesis = thesis_payload
            if thesis_payload is None:
                st.error(
                    "Analysis finished without a final thesis. "
                    "Check the agent feed above for warnings (is data ingested for this ticker?)."
                )
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
    else:
        replay_events(containers, system_area)
        if not st.session_state.events:
            st.info("Enter a ticker in the sidebar and click 'Run analysis' to start the desk.")

    if st.session_state.thesis:
        st.divider()
        try:
            render_results(st.session_state.thesis, api_base, health is not None)
        except Exception as exc:
            st.error(f"Could not render results: {exc}")

    st.caption("Research demo. Not investment advice.")


main()
