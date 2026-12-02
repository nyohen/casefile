"""The OpenAI-compatible writer (Gemini, Groq, OpenRouter), tested offline with a fake HTTP server."""
import json

import httpx
import pytest

from casefile.llm import OpenAICompatProvider, get_provider

DOSSIER = {"account": "A00001", "window": ["2026-02-01", "2026-02-03"], "txns": [{"id": 1}], "features": {}, "candidates": []}


def fake(reply_text, seen):
    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": reply_text}}],
                                         "usage": {"prompt_tokens": 11, "completion_tokens": 7}})
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_writes_claims_from_reply(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    seen = []
    reply = '```json\n[{"sentence": "A00002 sent $1,000.50 to A00001.", "transaction_ids": [1], "indicator_ids": []}]\n```'
    p = OpenAICompatProvider("gemini", client=fake(reply, seen))
    claims = p.write(DOSSIER, [], [], 0)
    assert [c.sentence for c in claims] == ["A00002 sent $1,000.50 to A00001."]
    assert claims[0].transaction_ids == [1]
    req = seen[0]
    assert str(req.url).startswith("https://generativelanguage.googleapis.com/") and str(req.url).endswith("/chat/completions")
    assert req.headers["authorization"] == "Bearer test-key"
    assert json.loads(req.content)["messages"][0]["role"] == "system"
    assert p.usage == {"input_tokens": 11, "output_tokens": 7}


def test_verifier_errors_are_sent_back_on_repair(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    seen = []
    p = OpenAICompatProvider("gemini", client=fake("[]", seen))
    p.write(DOSSIER, [], [{"code": "amount_mismatch", "detail": "x"}], 1)
    assert "amount_mismatch" in json.loads(seen[0].content)["messages"][1]["content"]


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        OpenAICompatProvider("openrouter")


def test_get_provider_knows_the_free_services(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    assert get_provider("groq").name == "groq"


def test_writer_gets_the_computed_facts_and_indicator_rules(monkeypatch):
    # The model should state facts code already computed, and know when an indicator applies
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    seen = []
    d = {**DOSSIER, "features": {"n_in": 22, "distinct_senders": 22, "sum_in": 72005.59, "cycle_txn_ids": [1]},
         "candidates": [{"id": "FIN-01", "category": "wire", "text": "Many senders", "support": {"min_distinct_senders": 10}}]}
    OpenAICompatProvider("gemini", client=fake("[]", seen)).write(d, [], [], 0)
    user = json.loads(json.loads(seen[0].content)["messages"][1]["content"])
    assert user["facts"]["distinct_senders"] == 22
    assert user["facts"]["cycle_txn_ids"] == [1]  # a round-trip indicator must cite exactly the loop's transfers
    assert user["candidate_indicators"][0]["support"] == {"min_distinct_senders": 10}


def test_busy_or_dropped_connections_are_retried(monkeypatch):
    # Free tiers are often busy (429/503) or slow; wait and retry instead of failing the case
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("casefile.llm.time.sleep", lambda s: None)
    replies = [httpx.Response(503), httpx.ConnectError("dns"), httpx.Response(200, json={"choices": [{"message": {"content": "[]"}}]})]

    def handler(request):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    p = OpenAICompatProvider("gemini", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert p.write(DOSSIER, [], [], 0) == [] and not replies


def test_gives_up_after_the_last_retry(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("casefile.llm.time.sleep", lambda s: None)
    p = OpenAICompatProvider("gemini", client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(429))))
    with pytest.raises(httpx.HTTPStatusError):
        p.write(DOSSIER, [], [], 0)


def test_a_wrong_key_is_not_retried(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = []
    p = OpenAICompatProvider("gemini", client=httpx.Client(transport=httpx.MockTransport(
        lambda r: calls.append(r) or httpx.Response(401))))
    with pytest.raises(httpx.HTTPStatusError):
        p.write(DOSSIER, [], [], 0)
    assert len(calls) == 1
