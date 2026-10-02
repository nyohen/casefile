"""Both retrievers share one interface; the bge test is skipped when the embeddings extra/model is unavailable."""
import pytest

from casefile.indicators import TfidfRetriever, load_indicators

QUERY = "funds travelled in a circular loop through several accounts and returned to the origin"


def test_corpus_is_marked_verbatim_with_source():
    import json
    from importlib import resources
    raw = json.loads(resources.files("casefile").joinpath("data/indicators.json").read_text())
    assert "VERBATIM" in raw["_note"] and "fintrac-canafe.canada.ca" in raw["_note"]
    assert len(load_indicators()) == 9


def test_tfidf_pattern_hint_reranks():
    hits = TfidfRetriever().search(QUERY, "cycle", k=2)
    assert all("cycle" in ind.patterns for ind, _ in hits)


def test_bge_same_interface_and_hint():
    pytest.importorskip("fastembed")
    from casefile.indicators import BgeRetriever
    try:
        r = BgeRetriever()
    except Exception as e:  # no cached model and no network
        pytest.skip(f"bge-small not loadable: {e}")
    hits = r.search(QUERY, "cycle", k=2)
    assert len(hits) == 2 and all("cycle" in ind.patterns for ind, _ in hits)
    assert r.name == "bge-small-en-v1.5"


def test_tracing_is_off_by_default(monkeypatch):
    from casefile import tracing
    monkeypatch.delenv("CASEFILE_TRACING", raising=False)
    assert tracing.setup() is False
