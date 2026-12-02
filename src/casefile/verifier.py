"""The deterministic Verifier: the core of the project.

For every claim, plain Python + SQL (no LLM) checks that
  1. every cited transaction ID exists in the ledger,
  2. every ``#id`` mentioned in the sentence is among the cited IDs,
  3. every dollar amount equals a cited transfer, or the sum of cited inflows / outflows / all,
  4. every date is the date of a cited transfer (and a range like "between D1 and D2" or "D1 to D2" spans the cited transfers exactly),
  5. every account ID is the alert account or a party to a cited transfer, and "X sent ... to Y" /
     "Y received ... from X" matches the direction of a cited transfer,
  6. every "N transfers / distinct senders / distinct recipients" count matches the cited set,
  7. NO other numeral or number word appears (unknown numbers are rejected, not ignored),
  8. every cited indicator exists and its support conditions hold on the cited transfers.

The verifier reads the ledger by its own queries (it does not trust the dossier the writer saw), and
returns specific, machine-readable errors that are fed back to the Investigator/Writer.
"""
from __future__ import annotations

import re
import sqlite3
from typing import Any

from .claims import Claim
from .features import compute_features
from .indicators import check_support, load_indicators

# "$1,000.50" or a whole-dollar "$3,000" (which must then equal a transfer of exactly $3,000.00)
_MONEY = re.compile(r"\$((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{2})?)(?!\d)")
_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
# Who sent to whom. "_GAP" is any text in the same clause that doesn't name another account.
_GAP = r"(?:(?!\bA\d{5}\b)(?:[^.;]|\.(?=\d)))*?"  # a "." inside an amount like $1,000.50 doesn't end the clause
_SENT = re.compile(rf"\b(A\d{{5}})\b{_GAP}\b(?:sent|transferred|paid|wired|moved)\b{_GAP}\bto (A\d{{5}})\b")
_RECEIVED = re.compile(rf"\b(A\d{{5}})\b{_GAP}\breceived\b{_GAP}\bfrom (A\d{{5}})\b")
_D = r"(\d{4}-\d{2}-\d{2})"
# A date range: "between X and Y", or "X to / through / until Y" (with or without "from").
# Plain "X and Y" is two separate dates, not a range.
_RANGE = re.compile(rf"[Bb]etween {_D} and {_D}|{_D} (?:to|through|until) {_D}")
_ACCT = re.compile(r"\bA\d{5}\b")
_TXREF = re.compile(r"#(\d+)")
_COUNT = re.compile(r"\b(\d+) (distinct senders?|distinct recipients?|transfers?|transactions?)\b")
_IND = re.compile(r"\bFIN-\d+\b")
_ANY_NUM = re.compile(r"\d+(?:[.,]\d+)*")
# Numbers written as words can't be checked against the ledger, so they are rejected like unknown digits.
# "one" only counts before a counted noun, so "one of the senders" stays allowed.
_NUM_WORD = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen"
    r"|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundreds?"
    r"|thousands?|millions?|billions?|dozens?"
    r"|one(?= (?:distinct )?(?:senders?|recipients?|transfers?|transactions?)\b))\b", re.IGNORECASE)


def _cents(x: float) -> int:
    return int(round(x * 100))


def _err(code: str, detail: str, **extra: str) -> dict[str, str]:
    return {"code": code, "detail": detail, **extra}


def fetch_txns(con: sqlite3.Connection, ids: list[int]) -> list[dict[str, Any]]:
    if not ids:
        return []
    q = ",".join("?" * len(ids))
    return [dict(r) for r in con.execute(
        f"SELECT id, ts, from_account, to_account, amount, currency, payment_format FROM transactions WHERE id IN ({q})", ids)]


def verify_claim(con: sqlite3.Connection, account: str, claim: Claim) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    cited = sorted(set(claim.transaction_ids))
    txns = fetch_txns(con, cited)
    found = {t["id"] for t in txns}

    # (1) citations exist
    for i in cited:
        if i not in found:
            errors.append(_err("txn_not_found", f"cited transaction #{i} does not exist in the ledger"))
    if not cited:
        errors.append(_err("uncited", "claim cites no transactions"))

    s = claim.sentence
    # (2) inline #id references must be cited
    for m in _TXREF.finditer(s):
        if int(m.group(1)) not in found:
            errors.append(_err("txn_ref_not_cited", f"sentence mentions #{m.group(1)} which is not a cited, existing transaction"))

    ins = [t for t in txns if t["to_account"] == account]
    outs = [t for t in txns if t["from_account"] == account]
    # (3) amounts
    allowed = {_cents(t["amount"]) for t in txns}
    allowed |= {_cents(sum(t["amount"] for t in txns)), _cents(sum(t["amount"] for t in ins)), _cents(sum(t["amount"] for t in outs))}
    for m in _MONEY.finditer(s):
        if _cents(float(m.group(1).replace(",", ""))) not in allowed:
            errors.append(_err("amount_mismatch", f"${m.group(1)} matches no cited transfer or cited inflow/outflow/total"))
    # (4) dates
    dates = {t["ts"][:10] for t in txns}
    for m in _DATE.finditer(s):
        if m.group(1) not in dates:
            errors.append(_err("date_mismatch", f"date {m.group(1)} is not the date of any cited transfer"))
    # (4b) a date range must span exactly the earliest and latest cited transfer
    for m in _RANGE.finditer(s):
        start, end = [g for g in m.groups() if g]
        if dates and (start, end) != (min(dates), max(dates)):
            errors.append(_err("date_range_mismatch", f"'{m.group(0)}' but cited transfers span {min(dates)}..{max(dates)}"))
    # (5) accounts
    parties = {account} | {t["from_account"] for t in txns} | {t["to_account"] for t in txns}
    for m in _ACCT.finditer(s):
        if m.group(0) not in parties:
            errors.append(_err("account_mismatch", f"account {m.group(0)} is not a party to any cited transfer"))
    # (5b) direction: who sent to whom must match a cited transfer
    pairs = {(t["from_account"], t["to_account"]) for t in txns}
    for m in _SENT.finditer(s):  # "X sent ... to Y"
        if (m.group(1), m.group(2)) not in pairs:
            errors.append(_err("direction_mismatch", f"no cited transfer goes from {m.group(1)} to {m.group(2)}"))
    for m in _RECEIVED.finditer(s):  # "X received ... from Y": the sender is the second account
        if (m.group(2), m.group(1)) not in pairs:
            errors.append(_err("direction_mismatch", f"no cited transfer goes from {m.group(2)} to {m.group(1)}"))
    # (6) counts
    for m in _COUNT.finditer(s):
        n, what = int(m.group(1)), m.group(2)
        if what.startswith("distinct"):
            what = what.rstrip("s") + "s"  # singular "1 distinct sender" checks like the plural
        actual = {"distinct senders": len({t["from_account"] for t in ins}),
                  "distinct recipients": len({t["to_account"] for t in outs})}.get(what, len(txns))
        if n != actual:
            errors.append(_err("count_mismatch", f"sentence says {n} {what}, cited transfers show {actual}"))
    # (7) leftover numerals
    rest = s
    for pat in (_MONEY, _DATE, _ACCT, _TXREF, _COUNT, _IND):
        rest = pat.sub(" ", rest)
    for m in _ANY_NUM.finditer(rest):
        errors.append(_err("unverified_number", f"number '{m.group(0)}' is not tied to any checkable ledger fact"))
    for m in _NUM_WORD.finditer(s):
        errors.append(_err("unverified_number", f"number word '{m.group(0)}' can't be checked; write it as digits"))
    # (8) indicators
    inds = load_indicators()
    f = compute_features(account, txns) if txns else None
    for iid in claim.indicator_ids:
        if iid not in inds:
            errors.append(_err("indicator_unknown", f"indicator {iid} is not in the corpus", indicator_id=iid))
        elif f is not None:
            for why in check_support(inds[iid], f):
                errors.append(_err("indicator_unsupported", f"{iid}: {why}", indicator_id=iid))
    for m in _IND.finditer(s):  # an indicator named in prose must also be cited (and so checked)
        if m.group(0) not in claim.indicator_ids:
            errors.append(_err("indicator_not_cited", f"sentence names {m.group(0)} but does not cite it", indicator_id=m.group(0)))
    return errors


def verify_claims(con: sqlite3.Connection, account: str, claims: list[Claim]) -> tuple[list[Claim], list[dict[str, str]]]:
    """Annotate each claim (verified/errors) and return (claims, all errors)."""
    all_errors: list[dict[str, str]] = []
    for c in claims:
        c.errors = verify_claim(con, account, c)
        c.verified = not c.errors
        all_errors += [{**e, "claim_key": c.key} for e in c.errors]
    return claims, all_errors
