"""Read-only, parameterized ledger tools used by the Investigator.

The LLM never writes SQL (spec section E, Q3). It can only call these fixed functions, whose SQL is
reviewed here, always uses bound parameters, and runs on a read-only connection.
"""
from __future__ import annotations

import sqlite3
from typing import Any

# Columns the agent may see. is_laundering / pattern are deliberately NOT here.
_COLS = "id, ts, from_account, to_account, amount, currency, payment_format"


def _rows(cur: sqlite3.Cursor) -> list[dict[str, Any]]:
    return [dict(r) for r in cur.fetchall()]


class LedgerTools:
    def __init__(self, con: sqlite3.Connection):
        self.con = con

    def account_profile(self, account: str) -> dict[str, Any] | None:
        r = self.con.execute("SELECT id, bank, opened_ts FROM accounts WHERE id = ?", (account,)).fetchone()
        return dict(r) if r else None

    def account_txns(self, account: str, start: str, end: str) -> list[dict[str, Any]]:
        """All transfers into or out of ``account`` with start <= ts <= end, oldest first."""
        return _rows(self.con.execute(
            f"SELECT {_COLS} FROM transactions WHERE (from_account = ? OR to_account = ?) "
            "AND ts BETWEEN ? AND ? ORDER BY ts, id", (account, account, start, end)))

    def counterparties(self, account: str, start: str, end: str) -> list[dict[str, Any]]:
        """Per-counterparty totals (sent to / received from the account) in the window."""
        return _rows(self.con.execute(
            """SELECT CASE WHEN from_account = :a THEN to_account ELSE from_account END AS counterparty,
                      SUM(CASE WHEN to_account = :a THEN amount ELSE 0 END)  AS received,
                      SUM(CASE WHEN from_account = :a THEN amount ELSE 0 END) AS sent,
                      COUNT(*) AS n
               FROM transactions WHERE (from_account = :a OR to_account = :a) AND ts BETWEEN :s AND :e
               GROUP BY counterparty ORDER BY received + sent DESC""",
            {"a": account, "s": start, "e": end}))

    def two_hop(self, account: str, start: str, end: str, limit: int = 500) -> list[dict[str, Any]]:
        """Transfers touching any direct counterparty of ``account`` that do not touch the account
        itself, in the window. This is the "2-hop money flow" and what exposes cycles."""
        return _rows(self.con.execute(
            f"""WITH cp AS (SELECT DISTINCT CASE WHEN from_account = :a THEN to_account ELSE from_account END AS c
                            FROM transactions WHERE (from_account = :a OR to_account = :a) AND ts BETWEEN :s AND :e)
                SELECT {_COLS} FROM transactions
                WHERE ts BETWEEN :s AND :e AND from_account != :a AND to_account != :a
                  AND (from_account IN (SELECT c FROM cp) OR to_account IN (SELECT c FROM cp))
                ORDER BY ts, id LIMIT :lim""",
            {"a": account, "s": start, "e": end, "lim": limit}))
