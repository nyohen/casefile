"""``casefile real-run``: run whole cases on a real LLM writer and report each one.

This is the run behind the README's real-model table. It picks a mixed sample (benign and suspicious
alerts for every rule), runs each case through the full graph, and records what came out. The truth
label is read here for reporting only; the agent never sees it.
"""
from __future__ import annotations

import time
from typing import Any

from . import agent, db
from .llm import LLMProvider


def pick_alerts(db_path=None, per_group: int = 2) -> list[int]:
    """The first ``per_group`` alerts of each (rule, benign/suspicious) group, by ID."""
    con = db.rw(db_path)
    rows = con.execute("SELECT id, rule, truth_suspicious FROM alerts ORDER BY rule, truth_suspicious, id").fetchall()
    con.close()
    taken: dict[tuple, int] = {}
    ids = []
    for r in rows:
        group = (r["rule"], r["truth_suspicious"])
        if taken.get(group, 0) < per_group:
            taken[group] = taken.get(group, 0) + 1
            ids.append(r["id"])
    return ids


def run(provider: LLMProvider, db_path, alert_ids: list[int]) -> list[dict[str, Any]]:
    graph = agent.build_graph(provider, db_path, interactive=False)
    con = db.rw(db_path)
    truth = {r["id"]: bool(r["truth_suspicious"]) for r in con.execute("SELECT id, truth_suspicious FROM alerts")}
    con.close()
    rows = []
    for aid in alert_ids:
        t = time.time()
        row: dict[str, Any] = {"alert": aid, "provider": provider.name, "model": getattr(provider, "model", ""),
                               "suspicious": truth[aid]}
        try:
            out = agent.run_case(graph, aid, thread_id=f"real-run-{aid}")
        except Exception as e:  # one failed case (e.g. the API is down for good) is reported, not fatal
            rows.append({**row, "error": f"{type(e).__name__}: {str(e)[:200]}"})
            continue
        claims = out["claims"]
        rows.append({**row, "rule": out["alert"]["rule"], "risk": out["alert"].get("risk_score"),
                     "status": out["status"], "loops": out["loops"], "secs": round(time.time() - t),
                     "claims": len(claims), "verified": sum(c["verified"] for c in claims),
                     "indicators": sorted({i for c in claims for i in c["indicator_ids"]}),
                     "supported": sorted(out["dossier"]["supported_ids"]),
                     "sentences": [c["sentence"] for c in claims]})
    return rows


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    done = [r for r in rows if "error" not in r]
    return {
        "cases": len(rows),
        "errors": len(rows) - len(done),
        "verified": sum(r["status"] == "verified" for r in done),
        "claims": sum(r["claims"] for r in done),
        "indicators_cited": sum(len(set(r["indicators"]) & set(r["supported"])) for r in done),
        "indicators_supported": sum(len(r["supported"]) for r in done),
        "indicators_extra": sum(len(set(r["indicators"]) - set(r["supported"])) for r in done),
        "cases_with_repair_loops": sum(r["loops"] > 0 for r in done),
    }
