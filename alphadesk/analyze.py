"""Terminal client for the analyst desk (in-process, no API server needed).

Usage:
    python -m alphadesk.analyze NVDA
    python -m alphadesk.analyze NVDA --json-only
    python -m alphadesk.analyze NVDA --no-stream

Streams agent events as single lines like:
    [quant] tool_call: SELECT close FROM prices WHERE ...
then pretty-prints the final InvestmentThesis JSON. With --json-only only the
JSON is printed; with --no-stream the desk runs silently and prints the JSON.
"""
from __future__ import annotations

import argparse
import sys

MAX_LINE_CHARS = 160


def _format_event(agent: str, type_: str, content: str) -> str:
    """One event per line, whitespace collapsed, content capped at ~160 chars."""
    flat = " ".join(str(content).split())
    if len(flat) > MAX_LINE_CHARS:
        flat = flat[:MAX_LINE_CHARS].rstrip() + "..."
    return f"[{agent}] {type_}: {flat}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m alphadesk.analyze",
        description="Run the AlphaDesk multi-agent analysis for one ticker and print the thesis JSON.",
    )
    parser.add_argument("ticker", help="Ticker symbol to analyze, e.g. NVDA")
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Suppress the live event feed and print only the final thesis JSON",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Run the desk without streaming events (single blocking call)",
    )
    args = parser.parse_args(argv)

    try:
        from alphadesk.agents import graph
        from alphadesk.schemas import InvestmentThesis
    except Exception as exc:
        print(
            f"error: could not load the agent graph ({exc}); "
            "check that dependencies from requirements.txt are installed",
            file=sys.stderr,
        )
        return 1

    thesis = None
    try:
        if args.no_stream:
            thesis = graph.run_analysis(args.ticker)
        else:
            for event in graph.stream_analysis(args.ticker):
                if event.type == "final":
                    if not event.payload:
                        print("error: final event carried no thesis payload", file=sys.stderr)
                        return 1
                    thesis = InvestmentThesis.model_validate(event.payload)
                elif not args.json_only:
                    print(_format_event(event.agent, event.type, event.content), flush=True)
    except KeyboardInterrupt:
        print("error: analysis interrupted", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"error: analysis failed for {args.ticker.strip().upper()}: {exc}", file=sys.stderr)
        return 1

    if thesis is None:
        print(
            "error: analysis finished without producing a thesis; "
            "check data ingestion (python -m alphadesk.sample_data --tickers "
            f"{args.ticker.strip().upper()})",
            file=sys.stderr,
        )
        return 1

    if not args.json_only:
        print("", flush=True)
        print("=== Investment Thesis ===", flush=True)
    print(thesis.model_dump_json(indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
