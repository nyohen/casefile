"""Pattern features computed from a set of transactions around one account.

This single function feeds three consumers, so they can never disagree:
  * the tabular risk model (training and inference),
  * the typology classifier used by the Typology Matcher,
  * the verifier's indicator-support check (does the cited evidence actually show the pattern?).
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Iterable

FMT = "%Y-%m-%d %H:%M:%S"
NEAR_LO, NEAR_HI = 9_000.0, 10_000.0  # "just under the reporting threshold" band


def _t(ts: str) -> datetime:
    return datetime.strptime(ts, FMT)


def shift(ts: str, days: int = 0) -> str:
    """Shift a ledger timestamp string by whole days."""
    return (_t(ts) + timedelta(days=days)).strftime(FMT)


def find_cycle(account: str, txns: Iterable[dict[str, Any]], max_len: int = 4,
               max_ratio: float = 1.25) -> list[int]:
    """Return ids of a directed cycle (len 3..max_len) through ``account``, else [].

    Edges must carry similar amounts (max/min <= max_ratio): a loop of 5-dollar and 5000-dollar
    transfers is not "round-tripping". Depth-first search over the (small) alert subgraph.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    for t in txns:
        out.setdefault(t["from_account"], []).append(t)

    def dfs(node: str, path: list[dict[str, Any]], seen: set[str]) -> list[int]:
        if len(path) >= max_len:
            return []
        for e in sorted(out.get(node, []), key=lambda x: (x["ts"], x["id"])):
            nxt = e["to_account"]
            amts = [p["amount"] for p in path] + [e["amount"]]
            if max(amts) / max(min(amts), 0.01) > max_ratio:
                continue
            if nxt == account and len(path) + 1 >= 3:
                return [p["id"] for p in path] + [e["id"]]
            if nxt not in seen and nxt != account:
                found = dfs(nxt, path + [e], seen | {nxt})
                if found:
                    return found
        return []

    return dfs(account, [], {account})


def compute_features(account: str, txns: list[dict[str, Any]],
                     context_txns: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """``txns``: transfers touching ``account`` in the alert window.
    ``context_txns``: 2-hop transfers (only used to find cycles)."""
    ins = [t for t in txns if t["to_account"] == account]
    outs = [t for t in txns if t["from_account"] == account]
    sum_in = sum(t["amount"] for t in ins)
    sum_out = sum(t["amount"] for t in outs)
    near = [t for t in txns if NEAR_LO <= t["amount"] < NEAR_HI]
    near_sent = [t for t in outs if NEAR_LO <= t["amount"] < NEAR_HI]
    times = sorted(_t(t["ts"]) for t in txns) or [datetime(2026, 1, 1)]
    span_h = (times[-1] - times[0]).total_seconds() / 3600
    # hours between first inbound and last outbound (how quickly money leaves)
    if ins and outs:
        pass_h = (max(_t(t["ts"]) for t in outs) - min(_t(t["ts"]) for t in ins)).total_seconds() / 3600
    else:
        pass_h = -1.0
    cyc = find_cycle(account, txns + (context_txns or []))
    return {
        "n_txns": len(txns), "n_in": len(ins), "n_out": len(outs),
        "distinct_senders": len({t["from_account"] for t in ins}),
        "distinct_recipients": len({t["to_account"] for t in outs}),
        "sum_in": round(sum_in, 2), "sum_out": round(sum_out, 2),
        "out_in_ratio": round(sum_out / sum_in, 4) if sum_in else 0.0,
        "max_amount": max((t["amount"] for t in txns), default=0.0),
        "mean_amount": round(sum(t["amount"] for t in txns) / len(txns), 2) if txns else 0.0,
        "near_threshold_count": len(near_sent),
        "near_threshold_share": round(len(near) / len(txns), 4) if txns else 0.0,
        "span_hours": round(span_h, 2), "pass_through_hours": round(pass_h, 2),
        "cycle_txn_ids": cyc, "has_cycle": bool(cyc),
        "n_cash_or_wire": sum(1 for t in txns if t.get("payment_format") in ("Cash", "Wire")),
    }


def classify_pattern(f: dict[str, Any]) -> str:
    """Rule-based typology from observed features (never from dataset labels). Order matters:
    the most specific signature wins."""
    if f["has_cycle"]:
        return "cycle"
    if f["near_threshold_count"] >= 4 and f["near_threshold_share"] >= 0.6:
        return "structuring"
    if f["distinct_senders"] >= 10:
        return "fan_in"
    if f["distinct_recipients"] >= 10:
        return "fan_out"
    if f["out_in_ratio"] >= 0.9 and f["sum_in"] >= 5_000:
        return "pass_through"
    return "unclassified"


# Column order for the ML model (see risk.py)
MODEL_FEATURES = [
    "n_txns", "n_in", "n_out", "distinct_senders", "distinct_recipients", "sum_in", "sum_out",
    "out_in_ratio", "max_amount", "mean_amount", "near_threshold_count", "near_threshold_share",
    "span_hours", "pass_through_hours", "has_cycle", "n_cash_or_wire",
]
