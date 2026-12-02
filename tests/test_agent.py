"""Graph behaviour: the verifier loop, the 3-loop cap, and the human gate."""
import pytest

from casefile import agent, config, db
from casefile.llm import StubProvider


@pytest.fixture(scope="module")
def alert_id(built_db):
    con = db.rw(built_db)
    return con.execute("SELECT id FROM alerts WHERE rule='fan_in' AND truth_suspicious=1 LIMIT 1").fetchone()[0]


def test_clean_run_is_verified_with_zero_loops(built_db, alert_id):
    g = agent.build_graph(StubProvider(0.0), built_db, interactive=False)
    out = agent.run_case(g, alert_id)
    assert out["status"] == "verified" and out["loops"] == 0
    assert out["claims"] and all(c["verified"] for c in out["claims"])
    assert out["dossier"]["pattern"] == "fan_in"
    assert any(c["indicator_ids"] for c in out["claims"])  # indicator claims were produced


def test_loop_repairs_injected_faults(built_db, alert_id):
    """With moderate fault injection the verifier sends the case back and the repaired narrative passes."""
    repaired = 0
    for p in (0.3, 0.5):
        g = agent.build_graph(StubProvider(p), built_db, interactive=False)
        out = agent.run_case(g, alert_id, thread_id=f"t{p}")
        assert all(c["verified"] for c in out["claims"])  # never emits an unverified claim
        repaired += out["loops"] > 0 and out["status"] == "verified"
    assert repaired >= 1


def test_loop_cap_forces_manual_review(built_db, alert_id):
    """A writer that is always wrong must stop after the cap and withhold failed claims."""
    g = agent.build_graph(StubProvider(1.0), built_db, interactive=False)
    out = agent.run_case(g, alert_id)
    assert out["status"] == "needs_manual_review"
    assert out["loops"] == config.MAX_VERIFY_LOOPS + 1  # 3 repairs allowed, the 4th failure ends it
    assert all(c["verified"] for c in out["claims"])    # failed claims are withheld


def test_agent_never_sees_ground_truth(built_db, alert_id):
    g = agent.build_graph(StubProvider(0.0), built_db, interactive=False)
    out = agent.run_case(g, alert_id)
    assert not any(k.startswith("truth") for k in out["alert"])
    assert "is_laundering" not in str(out["dossier"]["txns"][0])


def test_human_gate_interrupts_and_resumes(built_db, alert_id):
    g = agent.build_graph(StubProvider(0.0), built_db, interactive=True)
    cfg = {"configurable": {"thread_id": "gate"}}
    g.invoke({"alert_id": alert_id}, cfg)
    assert g.get_state(cfg).next == ("analyst_decision",)  # paused, nothing decided yet
    out = agent.resume_case(g, "gate", {"decision": "escalate", "note": "test"})
    assert out["decision"]["decision"] == "escalate"
    con = db.rw(built_db)
    row = con.execute("SELECT decision, status FROM cases WHERE alert_id = ?", (alert_id,)).fetchone()
    assert row["decision"] == "escalate" and row["status"] == "verified"


class _FlakyWriter(StubProvider):
    """A real model sometimes replies with no JSON list, or an empty one. First reply is bad, then it behaves."""
    def __init__(self, bad):
        super().__init__(0.0)
        self.bad, self.calls = bad, 0

    def write(self, dossier, prior, errors, attempt):
        self.calls += 1
        if self.calls == 1:
            if self.bad == "unreadable":
                raise ValueError("substring not found")  # what _claims_from raises when there is no [...] in the reply
            return []
        return super().write(dossier, prior, errors, attempt)


@pytest.mark.parametrize("bad", ["unreadable", "empty"])
def test_bad_reply_is_a_failed_draft_not_a_crash_or_a_pass(built_db, alert_id, bad):
    w = _FlakyWriter(bad)
    out = agent.run_case(agent.build_graph(w, built_db, interactive=False), alert_id, thread_id=f"flaky-{bad}")
    assert out["status"] == "verified" and out["loops"] == 1  # one repair loop, then a real narrative
    assert out["claims"] and all(c["verified"] for c in out["claims"])


def test_always_empty_writer_never_counts_as_verified(built_db, alert_id):
    class Empty(StubProvider):
        def write(self, *a):
            return []
    out = agent.run_case(agent.build_graph(Empty(0.0), built_db, interactive=False), alert_id, thread_id="empty")
    assert out["status"] == "needs_manual_review"
