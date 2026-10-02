"""Indicator corpus + retrieval (Typology Matcher) + the *support check* the verifier uses.

Retrieval is two-stage like the spec's embed -> rerank design, with offline stand-ins:
  stage 1  TF-IDF cosine between a plain-language description of the observed behaviour and each
           indicator text (stand-in for bge-small embeddings + pgvector),
  stage 2  rerank: boost indicators whose pattern tags match the pattern classified from features
           (stand-in for the bge-reranker cross-encoder).
Stage 1 is pluggable: ``BgeRetriever`` (real bge-small-en-v1.5 embeddings) or ``TfidfRetriever`` (offline
fallback), chosen by CASEFILE_RETRIEVER (DECISIONS.md D-05, D-14). The stage-2 rerank is still the
pattern-tag boost; no cross-encoder.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Indicator:
    id: str
    category: str
    text: str
    patterns: tuple[str, ...]
    support: dict[str, Any]


@lru_cache(maxsize=1)
def load_indicators() -> dict[str, Indicator]:
    raw = json.loads(resources.files("casefile").joinpath("data/indicators.json").read_text())
    return {i["id"]: Indicator(i["id"], i["category"], i["text"], tuple(i["patterns"]), i["support"])
            for i in raw["indicators"]}


def describe_behaviour(f: dict[str, Any]) -> str:
    """Plain-language description of the observed behaviour (no numbers; it is a retrieval query)."""
    parts = []
    if f["distinct_senders"] >= 5:
        parts.append("many unrelated senders paid into one account over a short period and funds were aggregated")
    if f["distinct_recipients"] >= 5:
        parts.append("large amount received then dispersed in smaller transfers to many different recipients")
    if f["has_cycle"]:
        parts.append("funds travelled in a circular loop through several accounts and returned to the origin")
    if f["near_threshold_count"] >= 3:
        parts.append("repeated transfers just under the reporting threshold to avoid a report, cash or wire")
    if f["out_in_ratio"] >= 0.8 and f["sum_in"] > 0:
        parts.append("funds moved in and out rapidly, pass-through account, little stays in the account")
    return ". ".join(parts) or "unremarkable account activity"


class TfidfRetriever:
    """Offline lexical retriever. Always available; the fallback for the embedding retriever."""
    name = "tfidf"

    def __init__(self) -> None:
        self.inds = list(load_indicators().values())
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.mat = self.vec.fit_transform([i.text for i in self.inds])

    def similarities(self, query: str) -> np.ndarray:
        return (self.mat @ self.vec.transform([query]).T).toarray().ravel()

    def search(self, query: str, pattern_hint: str | None = None, k: int = 3) -> list[tuple[Indicator, float]]:
        scored = []
        for ind, s in zip(self.inds, self.similarities(query)):
            boost = 0.5 if pattern_hint and pattern_hint in ind.patterns else 0.0  # stage-2 rerank
            scored.append((ind, float(s) + boost))
        scored.sort(key=lambda x: (-x[1], x[0].id))
        return scored[:k]


class BgeRetriever(TfidfRetriever):
    """Real BAAI/bge-small-en-v1.5 embeddings (ONNX via fastembed), cosine similarity.

    Same ``search`` interface and the same pattern-tag rerank as the TF-IDF retriever; only the
    similarity function differs. Index = 9 vectors in memory (no pgvector; see DECISIONS D-14)."""
    name = "bge-small-en-v1.5"
    MODEL = "BAAI/bge-small-en-v1.5"
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge's documented query instruction

    def __init__(self) -> None:
        self.inds = list(load_indicators().values())
        self.model = _load_embedder(self.MODEL)
        self.mat = np.asarray(list(self.model.embed([i.text for i in self.inds])))  # unit-norm vectors

    def similarities(self, query: str) -> np.ndarray:
        q = np.asarray(list(self.model.query_embed(self.QUERY_PREFIX + query)))[0]
        return self.mat @ q


def _load_embedder(model: str):
    from fastembed import TextEmbedding

    try:  # corporate TLS proxies break Python's bundled CA store; use the OS trust store when available
        import truststore
        truststore.inject_into_ssl()
    except ImportError:
        pass
    return TextEmbedding(model, cache_dir=str(config.DATA_DIR / "models"))


@lru_cache(maxsize=1)
def get_retriever() -> TfidfRetriever:
    """CASEFILE_RETRIEVER=auto (default) | bge | tfidf. ``auto`` uses bge-small when it can be loaded and
    silently falls back to TF-IDF; ``bge`` fails loudly; ``tfidf`` never touches the network."""
    mode = config.RETRIEVER
    if mode == "tfidf":
        return TfidfRetriever()
    try:
        return BgeRetriever()
    except Exception as e:  # missing extra, no model cache and no network, ...
        if mode == "bge":
            raise
        log.warning("bge-small unavailable (%s: %s); falling back to TF-IDF", type(e).__name__, e)
        return TfidfRetriever()


def check_support(ind: Indicator, f: dict[str, Any]) -> list[str]:
    """Deterministically test whether features (computed from the CITED transactions only) satisfy
    the indicator's support conditions. Returns a list of human-readable failures (empty = supported)."""
    s, bad = ind.support, []
    if f["distinct_senders"] < s.get("min_distinct_senders", 0):
        bad.append(f"needs >= {s['min_distinct_senders']} distinct senders, cited transactions show {f['distinct_senders']}")
    if f["distinct_recipients"] < s.get("min_distinct_recipients", 0):
        bad.append(f"needs >= {s['min_distinct_recipients']} distinct recipients, cited transactions show {f['distinct_recipients']}")
    if s.get("require_cycle") and not f["has_cycle"]:
        bad.append("needs a closed loop of transfers through the account, none found in cited transactions")
    if f["near_threshold_count"] < s.get("min_near_threshold", 0):
        bad.append(f"needs >= {s['min_near_threshold']} sub-threshold transfers, cited transactions show {f['near_threshold_count']}")
    if "min_out_in_ratio" in s and f["out_in_ratio"] < s["min_out_in_ratio"]:
        bad.append(f"needs outflow/inflow >= {s['min_out_in_ratio']}, cited transactions show {f['out_in_ratio']}")
    if "max_pass_hours" in s and not (0 <= f["pass_through_hours"] <= s["max_pass_hours"]):
        bad.append(f"needs money to leave within {s['max_pass_hours']}h of arriving")
    if f["sum_in"] < s.get("min_sum_in", 0):
        bad.append(f"needs inflow >= {s['min_sum_in']}")
    if f["n_cash_or_wire"] < s.get("min_cash_or_wire", 0):
        bad.append(f"needs >= {s['min_cash_or_wire']} cash/wire transfers")
    return bad
