"""Alert generation: classic rule-based transaction monitoring, in plain SQL. No LLM involved.

Each rule returns at most one alert per account (its strongest window). Rules deliberately fire on
benign look-alikes too (merchants, payroll, escrow...) - that is what makes this a false-positive
triage problem rather than a lookup.

Thresholds are demo values, not regulatory guidance.
"""
from __future__ import annotations

import sqlite3
from collections import Counter

from . import db
from .features import compute_features, shift
from .tools import LedgerTools

FAN_MIN = 12          # distinct counterparties inside 72h
RAPID_MIN_IN = 5_000  # CAD inflow inside 48h
RAPID_RATIO = 0.9     # share of that inflow that leaves again
STRUCT_MIN = 4        # transfers in [9k, 10k) inside 7 days

RULE_SQL: dict[str, str] = {
    "fan_in": f"""
        WITH w AS (
          SELECT t.to_account acct, datetime(t.ts, '-72 hours') ws, datetime(t.ts, '+48 hours') we, t.ts anchor,
                 (SELECT COUNT(DISTINCT u.from_account) FROM transactions u
                   WHERE u.to_account = t.to_account AND u.ts BETWEEN datetime(t.ts, '-72 hours') AND t.ts) n
          FROM transactions t),
        r AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY acct ORDER BY n DESC, anchor) rk FROM w WHERE n >= {FAN_MIN})
        SELECT acct, ws, we FROM r WHERE rk = 1""",
    "fan_out": f"""
        WITH w AS (
          SELECT t.from_account acct, datetime(t.ts, '-72 hours') ws, datetime(t.ts, '+24 hours') we, t.ts anchor,
                 (SELECT COUNT(DISTINCT u.to_account) FROM transactions u
                   WHERE u.from_account = t.from_account AND u.ts BETWEEN datetime(t.ts, '-72 hours') AND t.ts) n
          FROM transactions t),
        r AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY acct ORDER BY n DESC, anchor) rk FROM w WHERE n >= {FAN_MIN})
        SELECT acct, ws, we FROM r WHERE rk = 1""",
    "rapid_in_out": f"""
        WITH w AS (
          SELECT t.to_account acct, t.ts ws, datetime(t.ts, '+48 hours') we,
                 (SELECT SUM(amount) FROM transactions u WHERE u.to_account = t.to_account
                    AND u.ts BETWEEN t.ts AND datetime(t.ts, '+48 hours')) in_sum,
                 (SELECT COALESCE(SUM(amount), 0) FROM transactions v WHERE v.from_account = t.to_account
                    AND v.ts BETWEEN t.ts AND datetime(t.ts, '+48 hours')) out_sum
          FROM transactions t WHERE t.amount >= 1000),
        r AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY acct ORDER BY in_sum DESC, ws) rk FROM w
              WHERE in_sum >= {RAPID_MIN_IN} AND out_sum >= {RAPID_RATIO} * in_sum)
        SELECT acct, ws, we FROM r WHERE rk = 1""",
    "structuring": f"""
        WITH w AS (
          SELECT t.from_account acct, datetime(t.ts, '-7 days') ws, t.ts we,
                 (SELECT COUNT(*) FROM transactions u WHERE u.from_account = t.from_account
                    AND u.amount >= 9000 AND u.amount < 10000
                    AND u.ts BETWEEN datetime(t.ts, '-7 days') AND t.ts) n
          FROM transactions t WHERE t.amount >= 9000 AND t.amount < 10000),
        r AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY acct ORDER BY n DESC, we) rk FROM w WHERE n >= {STRUCT_MIN})
        SELECT acct, ws, we FROM r WHERE rk = 1""",
    # 3- and 4-hop round trips with similar amounts, each hop later than the last, within 7 days
    "round_trip": """
        SELECT acct, ws, we FROM (
          SELECT a.from_account acct, a.ts ws, c.ts we,
                 ROW_NUMBER() OVER (PARTITION BY a.from_account ORDER BY a.amount DESC, a.ts) rk
          FROM transactions a
          JOIN transactions b ON b.from_account = a.to_account AND b.ts > a.ts AND b.ts <= datetime(a.ts, '+7 days')
               AND b.amount BETWEEN 0.8 * a.amount AND 1.05 * a.amount
          JOIN transactions c ON c.from_account = b.to_account AND c.ts > b.ts AND c.ts <= datetime(a.ts, '+7 days')
               AND c.amount BETWEEN 0.8 * b.amount AND 1.05 * b.amount AND c.to_account = a.from_account
          WHERE a.amount >= 100
          UNION ALL
          SELECT a.from_account, a.ts, d.ts,
                 ROW_NUMBER() OVER (PARTITION BY a.from_account ORDER BY a.amount DESC, a.ts)
          FROM transactions a
          JOIN transactions b ON b.from_account = a.to_account AND b.ts > a.ts AND b.ts <= datetime(a.ts, '+7 days')
               AND b.amount BETWEEN 0.8 * a.amount AND 1.05 * a.amount
          JOIN transactions c ON c.from_account = b.to_account AND c.ts > b.ts AND c.ts <= datetime(a.ts, '+7 days')
               AND c.amount BETWEEN 0.8 * b.amount AND 1.05 * b.amount
          JOIN transactions d ON d.from_account = c.to_account AND d.ts > c.ts AND d.ts <= datetime(a.ts, '+7 days')
               AND d.amount BETWEEN 0.8 * c.amount AND 1.05 * c.amount AND d.to_account = a.from_account
          WHERE a.amount >= 100)
        WHERE rk = 1""",
}


def generate_alerts(con: sqlite3.Connection) -> int:
    """Run every rule, store alerts (replacing old ones) and attach ground-truth labels."""
    con.execute("DELETE FROM case_claims"); con.execute("DELETE FROM cases"); con.execute("DELETE FROM alerts")
    seen: set[tuple[str, str]] = set()
    for rule, sql in RULE_SQL.items():
        for r in con.execute(sql).fetchall():
            key = (r["acct"], rule)
            if key in seen:
                continue
            seen.add(key)
            con.execute("INSERT INTO alerts (account_id, rule, window_start, window_end) VALUES (?,?,?,?)",
                        (r["acct"], rule, r["ws"], r["we"]))
    con.commit()
    label_alerts(con)
    return con.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]


def label_alerts(con: sqlite3.Connection) -> None:
    """Ground truth for EVAL/TRAINING ONLY: an alert is truly suspicious when laundering-labelled
    transfers make up >= 50% of the money in its window (amount-weighted, so tiny background
    transfers do not dilute it). For round trips we look at the ring's own edges."""
    ro = db.ledger_ro(db.path_of(con))
    tools = LedgerTools(ro)
    for a in con.execute("SELECT * FROM alerts").fetchall():
        txns = tools.account_txns(a["account_id"], a["window_start"], a["window_end"])
        ctx = tools.two_hop(a["account_id"], shift(a["window_start"], -7), shift(a["window_end"], 7))
        f = compute_features(a["account_id"], txns, ctx)
        ids = list(f["cycle_txn_ids"]) if a["rule"] == "round_trip" and f["has_cycle"] else [t["id"] for t in txns]
        if not ids:
            continue
        q = ",".join("?" * len(ids))
        rows = con.execute(f"SELECT amount, is_laundering, pattern FROM transactions WHERE id IN ({q})", ids).fetchall()
        total = sum(r["amount"] for r in rows) or 1.0
        bad = [r for r in rows if r["is_laundering"]]
        share = sum(r["amount"] for r in bad) / total
        pat = Counter()
        for r in bad:
            pat[r["pattern"]] += r["amount"]
        suspicious = int(share >= 0.5)
        con.execute("UPDATE alerts SET truth_suspicious = ?, truth_pattern = ? WHERE id = ?",
                    (suspicious, pat.most_common(1)[0][0] if suspicious and pat else None, a["id"]))
    con.commit()
    ro.close()
