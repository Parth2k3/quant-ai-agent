"""Fully OFFLINE synthetic demo data: prices, macro indicators, and 10-K risk text.

Everything here is generated deterministically from stable per-ticker seeds, so
the full AlphaDesk demo (SQL analytics + RAG retrieval + agents) works with
zero network access and reproduces identically across runs on the same day.

Usage:
    python -m alphadesk.sample_data --tickers NVDA AAPL MSFT --days 900
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from datetime import date

import numpy as np
import pandas as pd

from alphadesk import db, vectorstore


def _stable_seed(key: str) -> int:
    """Deterministic 64-bit seed from a string (Python's hash() is salted)."""
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


# --------------------------------------------------------------------------- #
# Prices: geometric brownian motion with per-ticker character                  #
# --------------------------------------------------------------------------- #
def _synthetic_prices(ticker: str, days: int) -> pd.DataFrame:
    """Deterministic GBM daily bars ending today, in the prices-table layout."""
    rng = np.random.default_rng(_stable_seed("prices:" + ticker))
    start_price = 50.0 + (_stable_seed("start:" + ticker) % 3500) / 10.0  # 50-400
    mu = float(rng.uniform(-0.05, 0.30))     # annual drift
    sigma = float(rng.uniform(0.18, 0.55))   # annual volatility
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    n = len(dates)
    dt = 1.0 / 252.0
    shocks = rng.standard_normal(n)
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * shocks
    close = start_price * np.exp(np.cumsum(log_returns))
    prev_close = np.concatenate(([start_price], close[:-1]))
    open_ = prev_close * (1.0 + rng.normal(0.0, 0.004, n))
    intraday = np.abs(rng.normal(0.0, 0.008, n))
    high = np.maximum(open_, close) * (1.0 + intraday)
    low = np.minimum(open_, close) * (1.0 - intraday)
    base_volume = 10.0 ** rng.uniform(5.5, 7.5)
    volume = rng.lognormal(math.log(base_volume), 0.4, n)
    return pd.DataFrame(
        {
            "ticker": ticker,
            "trade_date": [d.date() for d in dates],
            "open": np.round(open_, 4),
            "high": np.round(high, 4),
            "low": np.round(low, 4),
            "close": np.round(close, 4),
            "adj_close": np.round(close, 4),
            "volume": [int(v) for v in volume],
        }
    )


# --------------------------------------------------------------------------- #
# Macro: mean-reverting (Ornstein-Uhlenbeck) series for six indicators         #
# --------------------------------------------------------------------------- #
# indicator: (level, stationary_sd, reversion_speed, floor, daily_trend)
_MACRO_SPECS: dict[str, tuple[float, float, float, float, float]] = {
    "VIX": (18.0, 5.0, 0.06, 9.0, 0.0),
    "US10Y": (4.2, 0.5, 0.03, 0.5, 0.0),
    "DXY": (103.0, 3.5, 0.02, 70.0, 0.0),
    "WTI_OIL": (78.0, 10.0, 0.02, 20.0, 0.0),
    "GOLD": (2200.0, 180.0, 0.015, 900.0, 0.0002),
    "SP500": (4800.0, 350.0, 0.01, 1500.0, 0.0003),
}


def _synthetic_macro(days: int) -> pd.DataFrame:
    """Deterministic mean-reverting paths in the macro_indicators layout."""
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    n = len(dates)
    frames: list[pd.DataFrame] = []
    for indicator, (level, sd, speed, floor, trend) in _MACRO_SPECS.items():
        rng = np.random.default_rng(_stable_seed("macro:" + indicator))
        step_sd = sd * math.sqrt(2.0 * speed)
        values = np.empty(n)
        current = level * (1.0 - trend * n / 2.0) + float(rng.normal(0.0, sd * 0.5))
        for t in range(n):
            target = level * (1.0 + trend * (t - n / 2.0))
            current = current + speed * (target - current) + float(rng.normal(0.0, step_sd))
            current = max(current, floor)
            values[t] = current
        frames.append(
            pd.DataFrame(
                {
                    "indicator": indicator,
                    "trade_date": [d.date() for d in dates],
                    "value": np.round(values, 4),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Synthetic 10-K risk-factor prose (12 categories, ~90-150 words each)         #
# --------------------------------------------------------------------------- #
_RISK_TEMPLATES: dict[str, str] = {
    "supply chain concentration": (
        "We depend on a limited number of third-party suppliers and contract manufacturers "
        "for critical components used in {ticker}'s products. Approximately {pct1} percent "
        "of our component spend in the most recent fiscal year was concentrated with our top "
        "{n1} suppliers, several of which operate primarily in {region}. Any disruption at "
        "these suppliers, including capacity constraints, natural disasters, geopolitical "
        "conflict, export restrictions, or financial distress, could delay production and "
        "increase our costs. Qualifying alternative sources typically requires {n2} to {n3} "
        "months of engineering validation. If we are unable to obtain sufficient quantities "
        "of components on commercially reasonable terms, our revenue, gross margins, and "
        "customer relationships could be materially and adversely affected."
    ),
    "competition": (
        "The markets in which {ticker} operates are intensely competitive and characterized "
        "by rapid product cycles, aggressive pricing, and frequent introductions of new "
        "technologies. We compete against established companies with substantially greater "
        "financial, engineering, and marketing resources, as well as emerging entrants that "
        "may be willing to accept lower margins to gain share. During fiscal {year}, "
        "competitive pricing pressure reduced average selling prices in several of our "
        "product lines by approximately {pct2} percent. If our competitors introduce "
        "products that are more capable, more energy efficient, or less expensive than "
        "ours, or if they bundle competing offerings with complementary services we do not "
        "provide, we could lose design wins and market share, and our revenue and operating "
        "margins could decline materially."
    ),
    "regulation": (
        "Our business is subject to complex and evolving laws and regulations in the United "
        "States and the other jurisdictions in which {ticker} operates, including export "
        "controls, trade sanctions, data protection statutes, antitrust rules, and "
        "environmental requirements. Recent expansions of export licensing requirements "
        "affecting shipments to customers in {region} could restrict our ability to sell "
        "certain products, and we estimate that up to {pct2} percent of segment revenue "
        "could be affected under the most restrictive interpretation. Compliance "
        "obligations require significant management attention and expenditures, and "
        "violations could result in fines, injunctions, loss of export privileges, or "
        "reputational harm. New legislation or changed interpretations of existing law "
        "could force costly changes to our products, contracts, or supply chain."
    ),
    "cybersecurity": (
        "We rely on information technology systems, cloud services, and operational "
        "networks to develop products, manage our supply chain, and store proprietary and "
        "customer data. {ticker} is regularly the target of attempted cyber intrusions, "
        "including phishing, credential theft, ransomware, and sophisticated attacks that "
        "may be sponsored by state actors. Although we maintain layered defenses, a "
        "security program, and incident response procedures, our controls may fail to "
        "prevent or detect a breach. A successful attack could interrupt manufacturing for "
        "{n2} or more days, expose trade secrets or personal information, trigger "
        "notification obligations and regulatory penalties, and damage customer confidence. "
        "Remediation costs and litigation following a significant incident could materially "
        "and adversely affect our results of operations."
    ),
    "key personnel": (
        "Our future success depends to a significant degree on the continued service and "
        "motivation of our senior management team and highly skilled engineering personnel. "
        "Competition for experienced engineers in our industry is intense, particularly in "
        "the specialized disciplines on which {ticker} depends, and we have experienced "
        "rising compensation expense as a result. We employ approximately {n3}00 engineers "
        "across our development centers, and attrition in critical teams could delay "
        "product roadmaps. The loss of the services of our chief executive officer or "
        "other executive officers, and any failure to attract, integrate, and retain "
        "qualified replacements, could impair execution of our strategy and harm our "
        "business. We do not maintain key person life insurance on any of our employees."
    ),
    "liquidity and debt": (
        "As of the end of fiscal {year}, {ticker} had approximately {amount} billion "
        "dollars of aggregate principal indebtedness outstanding under senior notes and "
        "revolving credit facilities. Our debt service obligations require a portion of "
        "cash flow from operations to be dedicated to interest and principal payments, "
        "reducing funds available for research and development, capital expenditures, "
        "acquisitions, and share repurchases. Certain agreements contain covenants "
        "restricting additional indebtedness, liens, and asset dispositions. If our "
        "operating results deteriorate, or if credit markets tighten, we may be unable to "
        "refinance maturing obligations on favorable terms or at all. Rising interest "
        "rates increase the cost of our variable rate borrowings, and a downgrade of our "
        "credit ratings could further increase borrowing costs and limit market access."
    ),
    "intellectual property": (
        "Our success depends in part on our ability to obtain, maintain, and enforce "
        "patents, trademarks, copyrights, and trade secrets protecting the proprietary "
        "technology embodied in {ticker}'s products. We hold a substantial portfolio of "
        "issued patents and pending applications, but pending applications may not issue, "
        "and issued patents may be challenged, invalidated, or circumvented. Effective "
        "intellectual property protection may be unavailable or limited in some foreign "
        "jurisdictions, including certain markets in {region}. Third parties periodically "
        "assert infringement claims against us; defending such claims is costly, and an "
        "adverse outcome could require us to pay substantial damages, obtain licenses on "
        "unfavorable terms, or redesign products. Unauthorized use of our technology by "
        "competitors could erode our differentiation and pricing power."
    ),
    "macro demand": (
        "Demand for {ticker}'s products and services is sensitive to global macroeconomic "
        "conditions, including economic growth rates, inflation, interest rates, currency "
        "fluctuations, and business and consumer confidence. During prior downturns, "
        "customers reduced or deferred purchases, lengthened replacement cycles, and drew "
        "down existing inventory, and distributors reduced orders to manage working "
        "capital. A sustained economic slowdown in our largest markets, which together "
        "represented approximately {pct1} percent of revenue in fiscal {year}, could "
        "reduce demand across our portfolio. In addition, elevated inflation increases our "
        "input and labor costs, which we may be unable to pass through to customers. These "
        "factors, individually or in combination, could cause revenue and profitability to "
        "fall below expectations and could impair goodwill or other assets."
    ),
    "customer concentration": (
        "A significant portion of our revenue is derived from a small number of large "
        "customers. In fiscal {year}, our top {n1} customers accounted for approximately "
        "{pct1} percent of {ticker}'s total revenue, and one direct customer individually "
        "represented more than {pct2} percent. Our customer agreements generally do not "
        "contain long-term purchase commitments, and customers may cancel, reduce, or "
        "defer orders with limited notice and without penalty. The loss of, or a material "
        "reduction in purchases by, any of these customers, whether due to in-house "
        "development, a shift to competing suppliers, or their own demand weakness, could "
        "materially reduce our revenue. Concentration also increases our exposure to the "
        "credit risk of individual counterparties."
    ),
    "litigation": (
        "From time to time, {ticker} is involved in legal proceedings, regulatory "
        "inquiries, and disputes arising in the ordinary course of business, including "
        "matters relating to intellectual property, securities, employment, product "
        "liability, and commercial contracts. Litigation is inherently unpredictable, and "
        "regardless of merit, defending claims diverts management attention and results in "
        "significant legal expense. An unfavorable judgment or settlement in one or more "
        "pending or future matters could result in monetary damages, injunctive relief "
        "restricting the sale of key products, or mandatory changes to our business "
        "practices. Although we accrue for probable and estimable losses, actual outcomes "
        "may exceed established reserves by material amounts, which could adversely affect "
        "our financial condition and results of operations in a particular period."
    ),
    "international operations": (
        "We generate a substantial portion of our revenue outside the United States, and "
        "international markets accounted for approximately {pct1} percent of {ticker}'s "
        "revenue in fiscal {year}. Our international operations expose us to risks "
        "including currency exchange rate volatility, tariffs and trade barriers, "
        "geopolitical tension affecting {region}, differing tax regimes, restrictions on "
        "the repatriation of cash, longer collection cycles, and challenges staffing "
        "distant operations. Political instability or armed conflict in regions where we "
        "or our suppliers operate could disrupt manufacturing and logistics. A "
        "strengthening United States dollar reduces the reported value of foreign revenue "
        "and can make our products less price competitive abroad. Any of these factors "
        "could materially and adversely affect our business and results of operations."
    ),
    "technology obsolescence": (
        "The industries in which {ticker} competes are characterized by rapid "
        "technological change, evolving industry standards, and shifting customer "
        "architectures. Our future growth depends on our ability to anticipate these "
        "transitions and to invest in the right technologies years before broad market "
        "adoption. We invested approximately {pct2} percent of revenue in research and "
        "development during fiscal {year}, but there is no assurance that these "
        "investments will yield commercially successful products. If a disruptive "
        "technology, an alternative computing paradigm, or an open standard reduces demand "
        "for our current offerings faster than we can introduce competitive replacements, "
        "our inventory could become obsolete, requiring write-downs, and our revenue, "
        "margins, and brand could suffer material harm."
    ),
}

_REGIONS = ["East Asia", "Southeast Asia", "Europe", "Latin America", "Taiwan and South Korea"]


def _synthetic_risk_factors(ticker: str) -> tuple[list[str], list[str]]:
    """Return (paragraphs, category_names): 12 deterministic 10-K risk factors."""
    rng = np.random.default_rng(_stable_seed("filings:" + ticker))
    paragraphs: list[str] = []
    categories: list[str] = []
    for category, template in _RISK_TEMPLATES.items():
        values = {
            "ticker": ticker,
            "pct1": int(rng.integers(20, 61)),
            "pct2": int(rng.integers(10, 36)),
            "n1": int(rng.integers(2, 6)),
            "n2": int(rng.integers(6, 13)),
            "n3": int(rng.integers(14, 25)),
            "amount": round(float(rng.uniform(0.5, 8.0)), 1),
            "region": _REGIONS[int(rng.integers(0, len(_REGIONS)))],
            "year": date.today().year,
        }
        paragraphs.append(template.format(**values))
        categories.append(category)
    return paragraphs, categories


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #
def seed(tickers: list[str], days: int = 900, with_filings: bool = True) -> None:
    """Seed the warehouse and vector store with fully offline SYNTHETIC data.

    Writes deterministic GBM price bars and mean-reverting macro series to the
    SQL warehouse, and (optionally) synthetic 10-K risk-factor paragraphs to
    the vector store. No network access is required.
    """
    wanted = list(dict.fromkeys(t.strip().upper() for t in tickers if t and t.strip()))
    if not wanted:
        raise ValueError("seed() needs at least one ticker symbol")
    if days < 30:
        raise ValueError("seed() needs days >= 30 to produce a usable history")

    db.ensure_tables()
    print("[sample_data] Generating SYNTHETIC demo data (fully offline). "
          "This data is NOT real market data.")

    for tk in wanted:
        df = _synthetic_prices(tk, days)
        rows = db.replace_range(db.prices, df, "ticker")
        db.log_ingestion("sample_data.prices", tk, rows)
        print(f"[sample_data] {tk}: {rows} SYNTHETIC price rows "
              f"({df['trade_date'].min()} to {df['trade_date'].max()}).")

    macro_df = _synthetic_macro(days)
    rows = db.replace_range(db.macro_indicators, macro_df, "indicator")
    db.log_ingestion("sample_data.macro", "ALL", rows)
    print(f"[sample_data] macro: {rows} SYNTHETIC rows across "
          f"{len(_MACRO_SPECS)} indicators.")

    if with_filings:
        source = f"SYNTHETIC 10-K {date.today().year}"
        for tk in wanted:
            paragraphs, categories = _synthetic_risk_factors(tk)
            n = vectorstore.upsert_chunks(tk, "10-K", source, paragraphs, sections=categories)
            db.log_ingestion("sample_data.filings", tk, n)
            print(f"[sample_data] {tk}: {n} SYNTHETIC 10-K risk-factor chunks stored.")

    print("[sample_data] Done. All seeded data is SYNTHETIC and for demo use only.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m alphadesk.sample_data",
        description="Seed fully OFFLINE synthetic demo data (prices, macro, 10-K risk text).",
    )
    parser.add_argument("--tickers", nargs="+", default=["NVDA", "AAPL", "MSFT"],
                        metavar="TICKER", help="ticker symbols (default: NVDA AAPL MSFT)")
    parser.add_argument("--days", type=int, default=900,
                        help="business days of history to generate (default: 900)")
    parser.add_argument("--skip-filings", action="store_true",
                        help="skip synthetic 10-K risk-factor generation")
    args = parser.parse_args(argv)
    try:
        seed(args.tickers, days=args.days, with_filings=not args.skip_filings)
    except (ValueError, RuntimeError) as exc:
        print(f"[sample_data] ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
