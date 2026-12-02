"""The cyclic LangGraph agent.

    load_alert -> investigator -> typology_matcher -> writer -> verifier --pass--------> analyst_decision
                       ^                                           |  \\--fail, loops<=3
                       +-------------------------------------------+      (back with specific errors)
                                                                   \\--fail, loops>3 --> manual_review -> analyst_decision

* investigator   : fixed plan of read-only parameterized SQL tools (tools.py). No LLM, no raw SQL.
* typology       : retrieve + rerank FINTRAC-style indicators, keep only ones the evidence supports.
* writer         : the only LLM step (llm.py). Emits claim-level citations.
* verifier       : deterministic ledger check (verifier.py). Max 3 repair loops.
* analyst_decision: ``interrupt()`` - a human picks escalate / close / more_info. Casefile never files.

Checkpointing: in-memory ``MemorySaver`` (spec says Postgres; see DECISIONS.md D-02).
"""
from __future__ import annotations

import time
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import config, db, tracing
from .claims import Claim
from .features import classify_pattern, compute_features, shift
from .indicators import check_support, describe_behaviour, get_retriever, load_indicators
from .llm import LLMProvider, evidence_for
from .tools import LedgerTools
from .verifier import verify_claims

NODES = ["load_alert", "investigator", "typology_matcher", "writer", "verifier", "manual_review", "analyst_decision"]
ESCALATE_THRESHOLD = 0.5  # advisory only: risk score at/above which Casefile *suggests* escalation


class CaseState(TypedDict, total=False):
    alert_id: int
    alert: dict[str, Any]
    dossier: dict[str, Any]
    claims: list[dict[str, Any]]
    errors: list[dict[str, str]]
    loops: int
    status: str            # verified | needs_manual_review
    suggested_action: str  # escalate | close  (advisory)
    decision: dict[str, Any]
    started: float
    latency_ms: int


def suggest_action(risk_score: float | None) -> str:
    """Advisory action from the risk score only (never from the LLM)."""
    return "escalate" if (risk_score or 0.0) >= ESCALATE_THRESHOLD else "close"


def build_graph(provider: LLMProvider, db_path=None, interactive: bool = True, checkpointer=None):
    tracing.setup()  # no-op unless CASEFILE_TRACING=phoenix
    """Compile the graph. ``interactive=False`` skips the human interrupt (used by the eval harness)."""

    def ro() -> LedgerTools:
        return LedgerTools(db.ledger_ro(db_path))

    # ---- nodes ---------------------------------------------------------------------------------
    def load_alert(state: CaseState) -> dict:
        con = db.ledger_ro(db_path)
        # NOTE: truth_* columns are intentionally not selected - the agent must not see labels.
        row = con.execute("SELECT id, account_id, rule, window_start, window_end, risk_score FROM alerts WHERE id = ?",
                          (state["alert_id"],)).fetchone()
        con.close()
        if row is None:
            raise ValueError(f"alert {state['alert_id']} not found")
        return {"alert": dict(row), "loops": 0, "started": time.time(), "claims": [], "errors": []}

    def investigator(state: CaseState) -> dict:
        a, t = state["alert"], ro()
        acct, s, e = a["account_id"], a["window_start"], a["window_end"]
        txns = t.account_txns(acct, s, e)
        # Cycles can close outside the alert window (each hop takes hours), so look +/- 7 days for 2-hop edges.
        ctx = t.two_hop(acct, shift(s, days=-7), shift(e, days=7))
        f = compute_features(acct, txns, ctx)
        dossier = {
            "alert_id": a["id"], "account": acct, "rule": a["rule"], "window": [s, e],
            "profile": t.account_profile(acct), "txns": txns, "counterparties": t.counterparties(acct, s, e)[:20],
            "context_txns": ctx,  # 2-hop edges; needed as evidence for cycle claims
            "two_hop_edges": len(ctx), "features": f, "pattern": classify_pattern(f),
            "feedback": state.get("errors", []),  # what the verifier objected to last time (empty first pass)
        }
        return {"dossier": dossier}

    def typology_matcher(state: CaseState) -> dict:
        d = dict(state["dossier"])
        inds = load_indicators()
        hits = get_retriever().search(describe_behaviour(d["features"]), d["pattern"], k=4)
        cands = []
        for ind, score in hits:
            ev_ids = set(evidence_for(ind.support, d))
            ev = [x for x in d["txns"] + d["context_txns"] if x["id"] in ev_ids]
            if not check_support(ind, compute_features(d["account"], ev)):  # only keep supported candidates
                cands.append({"id": ind.id, "category": ind.category, "text": ind.text,
                              "support": ind.support, "score": round(score, 3)})
        d["candidates"] = cands[:3]
        d["all_indicator_ids"] = list(inds)
        d["supported_ids"] = [c["id"] for c in d["candidates"]]
        return {"dossier": d}

    def writer(state: CaseState) -> dict:
        prior = [Claim.from_dict(c) for c in state.get("claims", [])]
        try:
            claims = provider.write(state["dossier"], prior, state.get("errors", []), state.get("loops", 0))
        except (ValueError, KeyError, TypeError):  # a reply with no readable JSON list: a failed draft, not a crash
            claims = []
        return {"claims": [c.to_dict() for c in claims]}

    def verifier(state: CaseState) -> dict:
        con = db.ledger_ro(db_path)
        claims, errors = verify_claims(con, state["alert"]["account_id"], [Claim.from_dict(c) for c in state["claims"]])
        con.close()
        if not claims:  # nothing to check must never count as verified
            errors = [{"code": "no_claims", "detail": "the draft had no readable claims; reply with a JSON list of claims",
                       "claim_key": ""}]
        out: dict[str, Any] = {"claims": [c.to_dict() for c in claims], "errors": errors}
        if errors:
            out["loops"] = state.get("loops", 0) + 1
        else:
            out["status"] = "verified"
        return out

    def route_after_verify(state: CaseState) -> str:
        if not state["errors"]:
            return "analyst_decision"
        return "investigator" if state["loops"] <= config.MAX_VERIFY_LOOPS else "manual_review"

    def manual_review(state: CaseState) -> dict:
        # Withhold everything that failed; keep only claims that passed.
        kept = [c for c in state["claims"] if c.get("verified")]
        return {"status": "needs_manual_review", "claims": kept}

    def analyst_decision(state: CaseState) -> dict:
        score = state["alert"].get("risk_score") or 0.0
        suggestion = suggest_action(score)
        latency = int((time.time() - state["started"]) * 1000)
        _persist(state, db_path, provider.name, latency, decision=None)
        out: dict[str, Any] = {"suggested_action": suggestion, "latency_ms": latency}
        if interactive:
            decision = interrupt({"alert_id": state["alert_id"], "status": state["status"],
                                  "suggested_action": suggestion})
            out["decision"] = decision
            _persist({**state, **out}, db_path, provider.name, latency, decision=decision)
        return out

    g = StateGraph(CaseState)
    for name, fn in [("load_alert", load_alert), ("investigator", investigator), ("typology_matcher", typology_matcher),
                     ("writer", writer), ("verifier", verifier), ("manual_review", manual_review),
                     ("analyst_decision", analyst_decision)]:
        g.add_node(name, fn)
    g.add_edge(START, "load_alert")
    g.add_edge("load_alert", "investigator")
    g.add_edge("investigator", "typology_matcher")
    g.add_edge("typology_matcher", "writer")
    g.add_edge("writer", "verifier")
    g.add_conditional_edges("verifier", route_after_verify,
                            {"investigator": "investigator", "manual_review": "manual_review",
                             "analyst_decision": "analyst_decision"})
    g.add_edge("manual_review", "analyst_decision")
    g.add_edge("analyst_decision", END)
    return g.compile(checkpointer=checkpointer or (MemorySaver() if interactive else None))


def _persist(state: dict, db_path, provider: str, latency_ms: int, decision: dict | None) -> None:
    """Write the case + its claims. Case id = alert id, so re-running replaces (idempotent on resume)."""
    con = db.rw(db_path)
    cid = f"case-{state['alert_id']}"
    narrative = " ".join(c["sentence"] for c in state["claims"])
    con.execute("DELETE FROM cases WHERE id = ?", (cid,))
    con.execute("INSERT INTO cases (id, alert_id, status, narrative, loops, decision, note, latency_ms, provider) VALUES (?,?,?,?,?,?,?,?,?)",
                (cid, state["alert_id"], state["status"], narrative, state.get("loops", 0),
                 (decision or {}).get("decision"), (decision or {}).get("note"), latency_ms, provider))
    con.executemany("INSERT INTO case_claims VALUES (?,?,?,?,?)",
                    [(cid, c["sentence"], ",".join(map(str, c["transaction_ids"])), ",".join(c["indicator_ids"]),
                      int(bool(c["verified"]))) for c in state["claims"]])
    con.commit(); con.close()


def run_case(graph, alert_id: int, thread_id: str | None = None) -> dict[str, Any]:
    """Run to completion (or to the human gate). Returns the final state values."""
    cfg = {"configurable": {"thread_id": thread_id or f"alert-{alert_id}"}}
    return graph.invoke({"alert_id": alert_id}, cfg)


def resume_case(graph, thread_id: str, decision: dict[str, Any]) -> dict[str, Any]:
    return graph.invoke(Command(resume=decision), {"configurable": {"thread_id": thread_id}})
