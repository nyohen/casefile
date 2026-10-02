"""FastAPI backend.

GET  /api/alerts                 alert queue, highest risk first (never exposes ground-truth labels)
GET  /api/alerts/{id}/flow       money-flow graph (accounts = nodes, transfers = edges)
GET  /api/alerts/{id}/run        Server-Sent Events: one event per LangGraph node, then the narrative,
                                 then a pause at the human gate
POST /api/cases/{thread}/decision   resume the paused graph with escalate | close | more_info
"""
from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Iterator, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from . import agent, config, db
from .llm import LLMProvider, get_provider
from .tools import LedgerTools


class Decision(BaseModel):
    decision: Literal["escalate", "close", "more_info"]
    note: str = ""


def create_app(db_path=None, provider: LLMProvider | None = None) -> FastAPI:
    app = FastAPI(title="Casefile", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                       allow_methods=["*"], allow_headers=["*"])
    prov = provider or get_provider()
    graph = agent.build_graph(prov, db_path, interactive=True)

    def ro():
        return db.ledger_ro(db_path)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "provider": prov.name, "fault_rate": getattr(prov, "fault_rate", None)}

    @app.get("/api/alerts")
    def alerts(limit: int = Query(50, le=500)) -> list[dict[str, Any]]:
        con = ro()
        rows = con.execute("SELECT id, account_id, rule, window_start, window_end, risk_score FROM alerts "
                           "ORDER BY risk_score DESC, id LIMIT ?", (limit,)).fetchall()
        con.close()
        return [dict(r) for r in rows]

    @app.get("/api/alerts/{alert_id}/flow")
    def flow(alert_id: int) -> dict[str, Any]:
        con = ro()
        a = con.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        if a is None:
            raise HTTPException(404, "alert not found")
        t = LedgerTools(con)
        txns = t.account_txns(a["account_id"], a["window_start"], a["window_end"])
        ctx = t.two_hop(a["account_id"], a["window_start"], a["window_end"], limit=60)
        con.close()
        nodes = {a["account_id"]} | {x["from_account"] for x in txns + ctx} | {x["to_account"] for x in txns + ctx}
        return {"center": a["account_id"], "nodes": sorted(nodes),
                "edges": [{"id": x["id"], "from": x["from_account"], "to": x["to_account"], "amount": x["amount"],
                           "ts": x["ts"], "hop": 1 if a["account_id"] in (x["from_account"], x["to_account"]) else 2}
                          for x in txns + ctx]}

    def _events(alert_id: int, delay: float) -> Iterator[str]:
        thread = f"alert-{alert_id}-{uuid.uuid4().hex[:8]}"
        cfg = {"configurable": {"thread_id": thread}}
        sse = lambda ev, data: f"event: {ev}\ndata: {json.dumps(data, default=str)}\n\n"
        yield sse("start", {"thread_id": thread, "nodes": agent.NODES})
        import time
        for chunk in graph.stream({"alert_id": alert_id}, cfg, stream_mode="updates"):
            for node, upd in chunk.items():
                if node == "__interrupt__":
                    continue
                info = {"node": node, "loops": (upd or {}).get("loops"), "n_errors": len((upd or {}).get("errors", []) or [])}
                if upd and "errors" in upd:
                    info["errors"] = upd["errors"][:6]
                yield sse("node", info)
                if delay:
                    time.sleep(delay)
        state = graph.get_state(cfg).values
        yield sse("narrative", {"status": state.get("status"), "claims": state.get("claims", []),
                                "suggested_action": agent.suggest_action(state["alert"].get("risk_score")), "loops": state.get("loops"),
                                "pattern": state["dossier"]["pattern"], "risk_score": state["alert"]["risk_score"],
                                "candidates": [{k: c[k] for k in ("id", "category", "text")} for c in state["dossier"]["candidates"]]})
        yield sse("awaiting_decision", {"thread_id": thread})

    @app.get("/api/alerts/{alert_id}/run")
    def run(alert_id: int, delay: float = Query(0.0, ge=0, le=2)) -> StreamingResponse:
        con = ro()
        ok = con.execute("SELECT 1 FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        con.close()
        if not ok:
            raise HTTPException(404, "alert not found")
        return StreamingResponse(_events(alert_id, delay), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/cases/{thread_id}/decision")
    def decide(thread_id: str, body: Decision) -> dict[str, Any]:
        cfg = {"configurable": {"thread_id": thread_id}}
        if not graph.get_state(cfg).next:
            raise HTTPException(409, "no case awaiting a decision for this thread")
        out = agent.resume_case(graph, thread_id, body.model_dump())
        return {"recorded": out["decision"], "status": out["status"]}

    # Serve the built React app (npm run build) from the same origin if it exists.
    dist = config.ROOT / "frontend" / "dist"
    if dist.exists():
        from fastapi.staticfiles import StaticFiles
        app.mount("/", StaticFiles(directory=dist, html=True), name="ui")
    return app


app = create_app() if config.DB_PATH.exists() else None  # `uvicorn casefile.api:app`
