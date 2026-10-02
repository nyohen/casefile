"""Shared fixtures: one small synthetic ledger built once per test session in a temp dir."""
import pytest

from casefile import config, db, generate, risk, rules


@pytest.fixture(scope="session")
def built_db(tmp_path_factory):
    d = tmp_path_factory.mktemp("casefile")
    path = d / "test.db"
    config.MODEL_PATH = d / "risk.joblib"  # keep tests from touching the real model
    generate.generate(path, n_accounts=2500, seed=5)
    con = db.rw(path)
    rules.generate_alerts(con)
    risk.train(con)
    con.close()
    return path


@pytest.fixture()
def tiny_db(tmp_path):
    """Hand-built 5-transfer ledger for exact verifier tests."""
    path = tmp_path / "tiny.db"
    con = db.rw(path)
    db.init_schema(con)
    con.executemany("INSERT INTO accounts VALUES (?,?,?)", [(f"A0000{i}", "Bank A", "2025-01-01 00:00:00") for i in range(1, 6)])
    rows = [  # id, ts, from, to, amount
        (1, "2026-02-01 10:00:00", "A00002", "A00001", 1000.50),
        (2, "2026-02-01 11:00:00", "A00003", "A00001", 2000.25),
        (3, "2026-02-02 09:00:00", "A00004", "A00001", 500.00),
        (4, "2026-02-03 09:00:00", "A00001", "A00005", 3000.00),
        (5, "2026-02-03 10:00:00", "A00001", "A00005", 9500.00),
    ]
    con.executemany("INSERT INTO transactions (id, ts, from_account, to_account, amount, currency, payment_format) "
                    "VALUES (?,?,?,?,?, 'CAD', 'Wire')", rows)
    con.commit(); con.close()
    return path
