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
    assert user["facts"]["distinct_senders"] == 22 and "cycle_txn_ids" not in user["facts"]
    assert user["candidate_indicators"][0]["support"] == {"min_distinct_senders": 10}
