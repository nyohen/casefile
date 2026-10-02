import sqlite3

import pytest

from casefile import db
from casefile.features import classify_pattern, compute_features, find_cycle
from casefile.tools import LedgerTools


def test_ledger_has_labelled_patterns(built_db):
    con = db.rw(built_db)
    pats = {r[0] for r in con.execute("SELECT DISTINCT pattern FROM transactions WHERE is_laundering = 1")}
    assert pats == {"fan_in", "fan_out", "cycle", "pass_through", "structuring"}
    n, = con.execute("SELECT COUNT(*) FROM transactions").fetchone()
    assert n > 10_000


def test_every_rule_fires_and_has_false_positives(built_db):
    con = db.rw(built_db)
    rows = con.execute("SELECT rule, COUNT(*) n, SUM(truth_suspicious) s FROM alerts GROUP BY rule").fetchall()
    assert {r["rule"] for r in rows} == {"fan_in", "fan_out", "rapid_in_out", "structuring", "round_trip"}
    total, sus = sum(r["n"] for r in rows), sum(r["s"] for r in rows)
    assert 0 < sus < total  # both true positives and false positives exist


def test_ledger_connection_is_read_only(built_db):
    con = db.ledger_ro(built_db)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM transactions")
    with pytest.raises(sqlite3.OperationalError):
        con.execute("UPDATE transactions SET amount = 1")


def test_tools_never_return_labels(built_db):
    con = db.ledger_ro(built_db)
    t = LedgerTools(con)
    a = con.execute("SELECT * FROM alerts LIMIT 1").fetchone()
    rows = t.account_txns(a["account_id"], a["window_start"], a["window_end"])
    assert rows and not ({"is_laundering", "pattern"} & set(rows[0]))


def test_tools_use_bound_parameters(built_db):
    t = LedgerTools(db.ledger_ro(built_db))
    # an injection-style account id is just a string that matches nothing
    assert t.account_txns("x' OR '1'='1", "2026-01-01 00:00:00", "2026-12-31 00:00:00") == []


def _tx(i, a, b, amt, ts="2026-02-01 10:00:00"):
    return {"id": i, "ts": ts, "from_account": a, "to_account": b, "amount": amt, "payment_format": "Wire"}


def test_find_cycle_and_classification():
    ring = [_tx(1, "A", "B", 1000), _tx(2, "B", "C", 990), _tx(3, "C", "A", 980)]
    assert sorted(find_cycle("A", ring)) == [1, 2, 3]
    assert classify_pattern(compute_features("A", [ring[0], ring[2]], [ring[1]])) == "cycle"
    # wildly different amounts are not a round trip
    assert find_cycle("A", [_tx(1, "A", "B", 5), _tx(2, "B", "C", 5000), _tx(3, "C", "A", 5)]) == []


def test_classify_structuring_and_fan_in():
    struct = [_tx(i, "A", "B", 9500 + i) for i in range(5)]
    assert classify_pattern(compute_features("A", struct)) == "structuring"
    fan = [_tx(i, f"S{i}", "A", 900) for i in range(12)] + [_tx(99, "A", "Z", 9000)]
    assert classify_pattern(compute_features("A", fan)) == "fan_in"
