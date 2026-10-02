"""Synthetic AML ledger generator (the "kill signal" fallback from the spec).

Why synthetic: the IBM AML dataset could not be fetched offline, and the spec itself says to
generate a small ledger with planted patterns if slicing the real one is not feasible.
This is NOT the IBM data and makes no claim to match its distribution.

What it plants (ground truth, stored in ``is_laundering`` / ``pattern``):
  fan_in       many mules -> one account, which then drains most of it onward
  fan_out      one big inflow, then spread to many recipients
  cycle        money travels A->B->C(->D)->A with small "fees" shaved off each hop
  pass_through a few large inflows forwarded almost entirely within hours
  structuring  repeated transfers just under the 10,000 reporting threshold

And, importantly, benign look-alikes so that the alert rules produce false positives:
  merchants (many payers), payroll (many payees), escrow (in-and-out), big-purchase
  buyers (several ~9.5k payments) and friends settling debts in a triangle.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

import numpy as np

from . import db

START = datetime(2026, 1, 1)
DAYS = 90
FMT = "%Y-%m-%d %H:%M:%S"
PAYMENT_FORMATS = ["ACH", "Wire", "Cheque", "Credit Card", "Interac e-Transfer", "Cash"]


class _Ledger:
    """Accumulates accounts and transactions in memory, then bulk-inserts."""

    def __init__(self, rng: np.random.Generator, n_accounts: int):
        self.rng = rng
        self.rows: list[tuple] = []
        self.accounts = [f"A{i:05d}" for i in range(n_accounts)]

    def add(self, ts: datetime, src: str, dst: str, amount: float, fmt: str | None = None,
            label: str | None = None) -> None:
        if src == dst:
            return
        fmt = fmt or str(self.rng.choice(PAYMENT_FORMATS, p=[.3, .1, .05, .2, .3, .05]))
        self.rows.append((ts.strftime(FMT), src, dst, round(float(amount), 2), "CAD", fmt,
                          1 if label else 0, label))

    def t(self, day_lo: float = 2, day_hi: float = DAYS - 8) -> datetime:
        return START + timedelta(days=float(self.rng.uniform(day_lo, day_hi)))


def generate(path=None, n_accounts: int = 4000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    L = _Ledger(rng, n_accounts)
    pool = list(rng.permutation(L.accounts))

    def take(n: int) -> list[str]:
        out = [pool.pop() for _ in range(n)]
        return out

    merchants, payroll, escrow = take(25), take(12), take(8)
    buyers = take(14)           # benign structuring look-alikes
    ordinary_for_bg = list(pool)  # everything left (laundering roles are drawn from here too)

    # ---- Background: ordinary accounts pay each other and merchants ------------------------------
    for a in ordinary_for_bg:
        for _ in range(rng.poisson(14)):
            dst = rng.choice(merchants) if rng.random() < 0.35 else rng.choice(ordinary_for_bg)
            amt = float(np.clip(rng.lognormal(4.3, 1.0), 3, 4000))
            L.add(L.t(0, DAYS), a, str(dst), amt)

    # ---- Benign look-alikes (these should fire rules but are NOT suspicious) ---------------------
    for m in merchants:  # busy days: lots of distinct payers -> fan_in rule fires
        day = rng.uniform(5, DAYS - 8)
        for p in rng.choice(ordinary_for_bg, size=int(rng.integers(14, 30)), replace=False):
            L.add(START + timedelta(days=float(day + rng.uniform(0, 1.5))), str(p), m,
                  float(np.clip(rng.lognormal(4.0, .6), 8, 400)))
    for p in payroll:  # one payer -> many employees on payday -> fan_out fires
        day = int(rng.integers(5, DAYS - 8))
        for e in rng.choice(ordinary_for_bg, size=int(rng.integers(14, 35)), replace=False):
            L.add(START + timedelta(days=day, hours=float(rng.uniform(0, 3))), p, str(e),
                  float(rng.uniform(1500, 3800)), "ACH")
        for _ in range(3):  # payroll accounts are topped up by a corporate parent
            L.add(START + timedelta(days=day - 1), str(rng.choice(ordinary_for_bg)), p,
                  float(rng.uniform(20000, 60000)), "Wire")
    for e in escrow:  # lawyer trust style: money in from a few parties, out to a few within a day
        day = rng.uniform(5, DAYS - 8)
        total = 0.0
        for _ in range(int(rng.integers(2, 4))):
            amt = float(rng.uniform(15000, 90000))
            total += amt
            L.add(START + timedelta(days=float(day + rng.uniform(0, .4))), str(rng.choice(ordinary_for_bg)), e, amt, "Wire")
        for _ in range(int(rng.integers(1, 3))):
            L.add(START + timedelta(days=float(day + rng.uniform(.5, 1.2))), e, str(rng.choice(ordinary_for_bg)),
                  total * float(rng.uniform(.45, .5)), "Wire")
    for b in buyers:  # staged payments for a house/car: 4-5 payments just under 10k
        day = rng.uniform(5, DAYS - 12)
        seller = str(rng.choice(ordinary_for_bg))
        for i in range(int(rng.integers(4, 6))):
            L.add(START + timedelta(days=float(day + i * rng.uniform(.5, 1.2))), b, seller,
                  float(rng.uniform(9100, 9900)), "Wire")
    for _ in range(10):  # friends settling a debt in a triangle (benign cycle)
        a, b, c = (str(x) for x in rng.choice(ordinary_for_bg, size=3, replace=False))
        amt, day = float(rng.integers(50, 400)), rng.uniform(3, DAYS - 10)
        for i, (s, d) in enumerate([(a, b), (b, c), (c, a)]):
            L.add(START + timedelta(days=float(day + i * rng.uniform(.3, 2))), s, d, amt, "Interac e-Transfer")

    # ---- Planted laundering patterns --------------------------------------------------------------
    # Each planted scheme gets its OWN accounts (drawn without replacement) so schemes are
    # disjoint groups; the train/test split in risk.py relies on that to avoid leakage.
    launder_pool = list(rng.permutation(ordinary_for_bg))

    def roles(n: int) -> list[str]:
        return [str(launder_pool.pop()) for _ in range(n)]

    for _ in range(40):  # fan_in
        tgt, drain, *mules = roles(2 + int(rng.integers(12, 30)))
        t0, tot = L.t(), 0.0
        for m in mules:
            amt = float(rng.uniform(800, 4900)); tot += amt
            L.add(t0 + timedelta(hours=float(rng.uniform(0, 48))), m, tgt, amt, "Interac e-Transfer", "fan_in")
        L.add(t0 + timedelta(hours=float(rng.uniform(50, 80))), tgt, drain, tot * float(rng.uniform(.55, .97)), "Wire", "fan_in")
    for _ in range(30):  # fan_out
        src, funder, *outs = roles(2 + int(rng.integers(12, 30)))
        t0, amt = L.t(), float(rng.uniform(30000, 120000))
        L.add(t0, funder, src, amt, "Wire", "fan_out")
        for o in outs:
            L.add(t0 + timedelta(hours=float(rng.uniform(2, 48))), src, o,
                  amt * float(rng.uniform(.9, .97)) / len(outs), "Interac e-Transfer", "fan_out")
    for _ in range(30):  # cycle (length 3 or 4)
        ring = roles(int(rng.integers(3, 5)))
        amt, t0 = float(rng.uniform(8000, 60000)), L.t()
        for i in range(len(ring)):
            amt *= float(rng.uniform(.97, .995))
            L.add(t0 + timedelta(hours=float(i * rng.uniform(6, 30))), ring[i], ring[(i + 1) % len(ring)], amt, "Wire", "cycle")
    for _ in range(30):  # pass_through (rapid in/out)
        mid, *others = roles(1 + 2 + int(rng.integers(1, 3)))
        src, dst = others[0], others[1]
        t0, tot = L.t(), 0.0
        for _i in range(int(rng.integers(2, 5))):
            amt = float(rng.uniform(6000, 40000)); tot += amt
            L.add(t0 + timedelta(hours=float(rng.uniform(0, 10))), src, mid, amt, "Wire", "pass_through")
        L.add(t0 + timedelta(hours=float(rng.uniform(12, 30))), mid, dst, tot * float(rng.uniform(.93, .99)), "Wire", "pass_through")
    for _ in range(30):  # structuring
        a, b = roles(2)
        t0 = L.t()
        for i in range(int(rng.integers(4, 9))):
            L.add(t0 + timedelta(hours=float(i * rng.uniform(5, 24))), a, b, float(rng.uniform(9000, 9990)), "Cash" if rng.random() < .5 else "Wire", "structuring")

    # ---- Persist ----------------------------------------------------------------------------------
    con = db.rw(path)
    for t in ("case_claims", "cases", "alerts", "transactions", "accounts"):
        con.execute(f"DROP TABLE IF EXISTS {t}")
    db.init_schema(con)
    banks = [f"Bank {c}" for c in "ABCDEFGH"]
    con.executemany("INSERT INTO accounts VALUES (?,?,?)",
                    [(a, str(rng.choice(banks)), (START - timedelta(days=int(rng.integers(30, 3000)))).strftime(FMT))
                     for a in L.accounts])
    L.rows.sort()  # chronological ids
    con.executemany(
        "INSERT INTO transactions (ts, from_account, to_account, amount, currency, payment_format, is_laundering, pattern)"
        " VALUES (?,?,?,?,?,?,?,?)", L.rows)
    con.commit()
    stats = dict(con.execute("SELECT COUNT(*) n, SUM(is_laundering) laundering FROM transactions").fetchone())
    stats["accounts"] = n_accounts
    con.close()
    return stats
