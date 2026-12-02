import json

import pytest
from fastapi.testclient import TestClient

from casefile import evalharness
from casefile.api import create_app
from casefile.llm import StubProvider


def test_eval_set_shape(built_db):
    from casefile import db
    alerts = evalharness.select_eval_alerts(db.rw(built_db))
    assert len(alerts) == 50 and sum(a["truth_suspicious"] for a in alerts) == 30
    assert len({a["account_id"] for a in alerts}) == 50
    assert all(a["split"] == "test" for a in alerts)  # held out from risk-model training


def test_ci_gate_citation_accuracy_is_100(built_db):
    """The spec's CI gate: whatever Casefile emits must be 100% ledger-verified, even with a faulty writer."""
    for rate in (0.0, 0.6):
        res = evalharness.evaluate(StubProvider(rate), built_db)
        assert res["casefile"]["citation_accuracy_pct"] == 100.0
    assert res["baseline_no_verifier"]["citation_accuracy_pct"] < 100.0  # the unverified baseline is not
    assert res["verifier_on_injected_faults"]["flagged_pct"] == 100.0


def test_api_flow(built_db):
    c = TestClient(create_app(built_db, StubProvider(0.0)))
    alerts = c.get("/api/alerts").json()
    assert alerts == sorted(alerts, key=lambda a: -a["risk_score"])
    assert not any(k.startswith("truth") for k in alerts[0])
    a = alerts[0]["id"]
    flow = c.get(f"/api/alerts/{a}/flow").json()
    assert flow["edges"] and flow["center"] in flow["nodes"]

    with c.stream("GET", f"/api/alerts/{a}/run") as r:
        body = "".join(r.iter_text())
    events = [l[7:] for l in body.splitlines() if l.startswith("event: ")]
    assert events[0] == "start" and events[-1] == "awaiting_decision" and "narrative" in events
    assert events.count("node") >= 5
    narrative = json.loads(body.split("event: narrative\ndata: ")[1].split("\n")[0])
    assert narrative["suggested_action"] in ("escalate", "close")  # regression: was null in the UI
    thread = json.loads(body.split("event: start\ndata: ")[1].split("\n")[0])["thread_id"]

    assert c.post(f"/api/cases/{thread}/decision", json={"decision": "bogus"}).status_code == 422
    ok = c.post(f"/api/cases/{thread}/decision", json={"decision": "close", "note": "fp"})
    assert ok.status_code == 200 and ok.json()["recorded"]["decision"] == "close"
    assert c.post(f"/api/cases/{thread}/decision", json={"decision": "close"}).status_code == 409
    assert c.get("/api/alerts/999999/run").status_code == 404


def test_anthropic_provider_needs_a_key(monkeypatch):
    from casefile.llm import get_provider
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        get_provider("anthropic")
    with pytest.raises(ValueError):
        get_provider("nope")


def test_real_run_picks_a_mixed_sample_and_reports_each_case(built_db):
    # `casefile real-run`: the per-case report behind the README's real-model table (stub here, so it runs offline)
    from casefile import realrun
    ids = realrun.pick_alerts(built_db, per_group=1)
    rows = realrun.run(StubProvider(0.0), built_db, ids)
    assert len(rows) == len(ids) and len(ids) >= 5  # one benign + one suspicious per rule, where both exist
    r = rows[0]
    assert r["status"] == "verified" and r["claims"] == r["verified"] > 0
    assert set(r["indicators"]) <= set(r["supported"])
    assert {"alert", "rule", "suspicious", "loops", "secs", "provider"} <= set(r)
    s = realrun.summary(rows)
    assert s["cases"] == len(rows) and s["verified"] == len(rows)
