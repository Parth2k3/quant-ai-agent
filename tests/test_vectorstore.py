"""Tests for the vector store layer (alphadesk.vectorstore).

The sandbox fixture pins the deterministic HashingEmbedder (bag-of-words
feature hashing), so retrieval ranking is driven purely by keyword overlap.
The target chunk therefore carries distinctive tokens that appear nowhere
else in the corpus.
"""
from __future__ import annotations

from alphadesk import vectorstore

TEST_CHUNKS = [
    "Item 1A. Supply concentration: the company depends on one foundry "
    "partner for advanced process nodes.",
    "Item 1A. Export controls: accelerator shipment restrictions could "
    "reduce revenue in certain regions.",
    "Item 1A. The zephyr turbine subsidiary faces unresolved patent "
    "litigation in several jurisdictions.",
]
OTHER_CHUNK = (
    "The zephyr turbine unit of the other issuer disclosed patent "
    "litigation reserves last quarter."
)
QUERY = "zephyr turbine patent litigation"


def _populate() -> None:
    n_test = vectorstore.upsert_chunks(
        ticker="TEST",
        doc_type="10-K",
        source="10-K 2024",
        chunks=TEST_CHUNKS,
        filed_at="2024-08-01",
        sections=["Item 1A"] * len(TEST_CHUNKS),
    )
    assert n_test == len(TEST_CHUNKS)
    n_other = vectorstore.upsert_chunks(
        ticker="OTHER",
        doc_type="10-K",
        source="10-K 2024",
        chunks=[OTHER_CHUNK],
    )
    assert n_other == 1


def test_search_ranks_keyword_match_first() -> None:
    _populate()
    hits = vectorstore.search(QUERY, ticker="TEST", top_k=3)
    assert hits, "expected at least one hit"
    assert hits[0]["text"] == TEST_CHUNKS[2]
    # Result dicts must expose the documented keys.
    expected_keys = {"id", "score", "text", "source", "section", "doc_type", "filed_at"}
    assert expected_keys.issubset(hits[0].keys())
    assert hits[0]["source"] == "10-K 2024"
    assert hits[0]["doc_type"] == "10-K"


def test_ticker_filter_excludes_other_tickers() -> None:
    _populate()
    hits = vectorstore.search(QUERY, ticker="TEST", top_k=6)
    texts = [h["text"] for h in hits]
    assert OTHER_CHUNK not in texts
    assert len(hits) <= len(TEST_CHUNKS)

    # Sanity check: the OTHER chunk is retrievable without the filter.
    unfiltered = [h["text"] for h in vectorstore.search(QUERY, top_k=6)]
    assert OTHER_CHUNK in unfiltered


def test_count_totals_and_per_ticker() -> None:
    _populate()
    assert vectorstore.count() == len(TEST_CHUNKS) + 1
    assert vectorstore.count("TEST") == len(TEST_CHUNKS)
    assert vectorstore.count("OTHER") == 1


def test_reupsert_same_source_is_idempotent() -> None:
    _populate()
    before = vectorstore.count("TEST")
    vectorstore.upsert_chunks(
        ticker="TEST",
        doc_type="10-K",
        source="10-K 2024",
        chunks=TEST_CHUNKS,
        filed_at="2024-08-01",
        sections=["Item 1A"] * len(TEST_CHUNKS),
    )
    assert vectorstore.count("TEST") == before
