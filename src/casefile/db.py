"""SQLite ledger: schema + connection helpers.

The spec calls for PostgreSQL + pgvector. We use SQLite so the whole project runs with zero
infrastructure (see DECISIONS.md D-02). The schema mirrors the spec's tables 1:1 so a Postgres
port is mechanical. Two kinds of connection exist on purpose:

* ``ledger_ro()``  - read-only (``mode=ro`` + ``query_only``). Used by agent tools and the verifier.
* ``rw()``         - read/write. Used only by data prep and by case persistence.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
  id TEXT PRIMARY KEY, bank TEXT, opened_ts TEXT
);
CREATE TABLE IF NOT EXISTS transactions (
  id INTEGER PRIMARY KEY,
  ts TEXT NOT NULL,                      -- 'YYYY-MM-DD HH:MM:SS' (synthetic, no timezone)
  from_account TEXT NOT NULL REFERENCES accounts(id),
  to_account   TEXT NOT NULL REFERENCES accounts(id),
  amount REAL NOT NULL,                  -- CAD, 2 dp. (REAL is fine for a synthetic demo; use NUMERIC in Postgres)
  currency TEXT NOT NULL DEFAULT 'CAD',
  payment_format TEXT,
  is_laundering INTEGER NOT NULL DEFAULT 0,  -- ground truth: EVAL/TRAINING ONLY, never shown to the agent
  pattern TEXT                               -- ground truth typology label: EVAL ONLY
);
CREATE INDEX IF NOT EXISTS ix_tx_from ON transactions(from_account, ts);
CREATE INDEX IF NOT EXISTS ix_tx_to   ON transactions(to_account, ts);

CREATE TABLE IF NOT EXISTS alerts (
  id INTEGER PRIMARY KEY,
  account_id TEXT NOT NULL REFERENCES accounts(id),
  rule TEXT NOT NULL,
  window_start TEXT NOT NULL,
  window_end TEXT NOT NULL,
  risk_score REAL,                       -- filled in by the risk model
  split TEXT,                            -- 'train' | 'test' (account-level split, for honest eval)
  truth_suspicious INTEGER,              -- ground truth: EVAL ONLY
  truth_pattern TEXT                     -- ground truth: EVAL ONLY
);
CREATE TABLE IF NOT EXISTS cases (
  id TEXT PRIMARY KEY, alert_id INTEGER REFERENCES alerts(id),
  status TEXT, narrative TEXT, loops INTEGER, decision TEXT, note TEXT,
  latency_ms INTEGER, provider TEXT, created_ts TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS case_claims (
  case_id TEXT REFERENCES cases(id) ON DELETE CASCADE,
  sentence TEXT, transaction_ids TEXT, indicator_ids TEXT, verified INTEGER
);
"""


def rw(path: Path | None = None) -> sqlite3.Connection:
    p = Path(path or config.DB_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(p)
    con.row_factory = sqlite3.Row
    return con


def ledger_ro(path: Path | None = None) -> sqlite3.Connection:
    """Read-only connection. Any INSERT/UPDATE/DELETE raises sqlite3.OperationalError."""
    p = Path(path or config.DB_PATH)
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only = ON")
    return con


def init_schema(con: sqlite3.Connection) -> None:
    con.executescript(SCHEMA)
    con.commit()


def path_of(con: sqlite3.Connection) -> str:
    """Filesystem path of an open connection's main database."""
    return con.execute("PRAGMA database_list").fetchone()["file"]
