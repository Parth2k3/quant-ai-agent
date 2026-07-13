"""Fundamental (unstructured) data layer: Qdrant + embeddings.

Default is Qdrant *embedded local mode* (pure pip install, data on disk under
./data/qdrant). Point QDRANT_URL at a server (e.g. the docker-compose one) for
the client/server topology.

Embeddings use fastembed (ONNX, no PyTorch). If the model cannot be downloaded
(air-gapped/proxy environments) we fall back to a deterministic hashing
embedder so the demo still functions, with a clear warning.
"""
from __future__ import annotations

import atexit
import hashlib
import math
import os
import re
import uuid
import warnings
from functools import lru_cache
from typing import Iterable, Optional

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from .config import DATA_DIR, get_settings

_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        s = get_settings()
        if s.qdrant_url:
            _client = QdrantClient(url=s.qdrant_url)
        else:
            _client = QdrantClient(path=s.qdrant_path)
    return _client


def reset_client() -> None:
    global _client
    if _client is not None:
        try:
            _client.close()
        except Exception:
            pass
    _client = None


# Close the embedded Qdrant client before interpreter teardown; its __del__
# raises noisy ImportErrors when it runs during shutdown.
atexit.register(reset_client)


# --------------------------------------------------------------------------- #
# Embedders                                                                    #
# --------------------------------------------------------------------------- #
class HashingEmbedder:
    """Deterministic bag-of-words feature-hashing embedder (offline fallback).

    Not semantically strong, but keyword overlap still ranks relevant filing
    chunks, which keeps the end-to-end demo functional without downloads.
    """

    name = "hashing-fallback"

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        return re.findall(r"[a-z0-9]{2,}", text.lower())

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in self._tokens(text):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class FastEmbedEmbedder:
    def __init__(self, model_name: str):
        # HF's Xet transfer backend is blocked by many corporate proxies
        # (403 from cas-server.xethub.hf.co); the plain CDN path always works.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from fastembed import TextEmbedding  # lazy: heavy import

        self.name = model_name
        self._model = TextEmbedding(
            model_name=model_name,
            cache_dir=str(DATA_DIR / "model_cache"),  # persistent, not %TEMP%
        )

    def embed(self, texts: Iterable[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(list(texts))]


@lru_cache
def get_embedder():
    s = get_settings()
    try:
        return FastEmbedEmbedder(s.embedding_model)
    except Exception as exc:  # model download blocked / package issue
        warnings.warn(
            f"fastembed unavailable ({exc!r}); using deterministic hashing "
            "embedder. Retrieval quality will be reduced.",
            stacklevel=2,
        )
        return HashingEmbedder(dim=s.embedding_dim)


# --------------------------------------------------------------------------- #
# Collection operations                                                        #
# --------------------------------------------------------------------------- #
def ensure_collection() -> None:
    s = get_settings()
    client = get_client()
    if not client.collection_exists(s.qdrant_collection):
        client.create_collection(
            collection_name=s.qdrant_collection,
            vectors_config=qm.VectorParams(size=s.embedding_dim, distance=qm.Distance.COSINE),
        )


def chunk_point_id(ticker: str, source: str, index: int) -> str:
    """Stable id so re-ingestion is idempotent."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{ticker}|{source}|{index}"))


def upsert_chunks(
    ticker: str,
    doc_type: str,
    source: str,
    chunks: list[str],
    filed_at: Optional[str] = None,
    sections: Optional[list[str]] = None,
) -> int:
    """Embed and store text chunks with payload metadata. Returns count."""
    if not chunks:
        return 0
    ensure_collection()
    s = get_settings()
    embedder = get_embedder()
    vectors = embedder.embed(chunks)
    points = []
    for i, (text, vec) in enumerate(zip(chunks, vectors)):
        points.append(
            qm.PointStruct(
                id=chunk_point_id(ticker, source, i),
                vector=vec,
                payload={
                    "ticker": ticker.upper(),
                    "doc_type": doc_type,
                    "source": source,
                    "section": (sections[i] if sections and i < len(sections) else ""),
                    "filed_at": filed_at or "",
                    "chunk_index": i,
                    "text": text,
                    "embedder": getattr(embedder, "name", "unknown"),
                },
            )
        )
    client = get_client()
    for start in range(0, len(points), 128):
        client.upsert(collection_name=s.qdrant_collection, points=points[start : start + 128])
    return len(points)


def search(query: str, ticker: Optional[str] = None, top_k: int = 6) -> list[dict]:
    """Semantic search. Returns [{id, score, text, source, section, doc_type, filed_at}]."""
    ensure_collection()
    s = get_settings()
    vec = get_embedder().embed([query])[0]
    flt = None
    if ticker:
        flt = qm.Filter(
            must=[qm.FieldCondition(key="ticker", match=qm.MatchValue(value=ticker.upper()))]
        )
    hits = get_client().query_points(
        collection_name=s.qdrant_collection,
        query=vec,
        query_filter=flt,
        limit=top_k,
        with_payload=True,
    ).points
    out = []
    current = getattr(get_embedder(), "name", "unknown")
    for h in hits:
        p = h.payload or {}
        stored = p.get("embedder", "")
        if stored and stored != current:
            warnings.warn(
                f"chunks were embedded with '{stored}' but queried with "
                f"'{current}'; re-ingest filings for reliable retrieval.",
                stacklevel=2,
            )
        out.append(
            {
                "id": str(h.id),
                "score": float(h.score),
                "text": p.get("text", ""),
                "source": p.get("source", ""),
                "section": p.get("section", ""),
                "doc_type": p.get("doc_type", ""),
                "filed_at": p.get("filed_at", ""),
            }
        )
    return out


def count(ticker: Optional[str] = None) -> int:
    ensure_collection()
    s = get_settings()
    flt = None
    if ticker:
        flt = qm.Filter(
            must=[qm.FieldCondition(key="ticker", match=qm.MatchValue(value=ticker.upper()))]
        )
    return get_client().count(collection_name=s.qdrant_collection, count_filter=flt, exact=True).count
