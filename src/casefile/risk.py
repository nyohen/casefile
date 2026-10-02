"""Tabular risk model: scores each alert so the analyst queue is prioritized.

Gradient-boosted trees on the pattern features of the alert window (features.py). Trained on
alert labels derived from the synthetic ledger's ground truth.

Leakage control: the train/test split is by *connected laundering group* (accounts linked by
laundering transfers always land on the same side), so ring members / mules of one planted
scheme cannot appear in both train and test. See DECISIONS.md D-07.

Not done (spec "Hub publishing", a cut-first item): publishing the model via skops.
"""
from __future__ import annotations

import hashlib
import sqlite3

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config, db
from .features import MODEL_FEATURES, compute_features, shift
from .tools import LedgerTools


def alert_features(tools: LedgerTools, alert: sqlite3.Row | dict) -> dict:
    txns = tools.account_txns(alert["account_id"], alert["window_start"], alert["window_end"])
    ctx = tools.two_hop(alert["account_id"], shift(alert["window_start"], -7), shift(alert["window_end"], 7))
    return compute_features(alert["account_id"], txns, ctx)


def vectorize(f: dict) -> list[float]:
    return [float(f[k]) for k in MODEL_FEATURES]


def _groups(con: sqlite3.Connection) -> dict[str, str]:
    """Union-find over accounts linked by laundering transfers -> group id per account."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in con.execute("SELECT from_account a, to_account b FROM transactions WHERE is_laundering = 1"):
        parent[find(r["a"])] = find(r["b"])
    return {a: find(a) for a in list(parent)}


def assign_splits(con: sqlite3.Connection, test_fraction: float = 0.4, seed: int = 11) -> None:
    groups = _groups(con)
    for a in con.execute("SELECT id, account_id FROM alerts").fetchall():
        g = groups.get(a["account_id"], a["account_id"])
        h = int(hashlib.sha256(f"{seed}:{g}".encode()).hexdigest(), 16) % 1000 / 1000
        con.execute("UPDATE alerts SET split = ? WHERE id = ?", ("test" if h < test_fraction else "train", a["id"]))
    con.commit()


def train(con: sqlite3.Connection) -> dict:
    """Train on the 'train' split, report AUC / average precision on the 'test' split, score all alerts."""
    assign_splits(con)
    tools = LedgerTools(db.ledger_ro(db.path_of(con)))
    rows = con.execute("SELECT * FROM alerts").fetchall()
    X = np.array([vectorize(alert_features(tools, r)) for r in rows])
    y = np.array([r["truth_suspicious"] for r in rows])
    tr = np.array([r["split"] == "train" for r in rows])
    model = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0)
    model.fit(X[tr], y[tr])
    p_test = model.predict_proba(X[~tr])[:, 1]
    metrics = {
        "n_train": int(tr.sum()), "n_test": int((~tr).sum()),
        "test_positive_rate": round(float(y[~tr].mean()), 4),
        "test_auc": round(float(roc_auc_score(y[~tr], p_test)), 4),
        "test_average_precision": round(float(average_precision_score(y[~tr], p_test)), 4),
    }
    scores = model.predict_proba(X)[:, 1]
    for r, s in zip(rows, scores):
        con.execute("UPDATE alerts SET risk_score = ? WHERE id = ?", (round(float(s), 4), r["id"]))
    con.commit()
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": MODEL_FEATURES, "metrics": metrics}, config.MODEL_PATH)
    return metrics
