"""LLM provider interface + three implementations.

``StubProvider``       deterministic, offline, template-based "writer". It is NOT a language model:
                       it renders claims from the dossier with string templates. It exists so the
                       graph, verifier, API, UI and tests run with no API key. It can also inject
                       controlled faults (``fault_rate``) to prove the verifier catches errors.
``AnthropicProvider``  real model via the ``anthropic`` SDK (needs ANTHROPIC_API_KEY). Not exercised
                       by the test-suite or the published numbers (no key was available when built).
``OpenAICompatProvider`` real model over an OpenAI-compatible API: Gemini, Groq or OpenRouter (free tiers).

Only the *Writer* needs an LLM. Investigation tools, retrieval, verification and risk scoring are
deterministic code by design.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from typing import Any, Protocol

from . import config
from .claims import Claim, money
from .indicators import check_support, load_indicators


def _n(n: int, noun: str) -> str:
    """'1 transfer', '3 transfers' (the verifier accepts both forms)."""
    return f"{n} {noun}" + ("" if n == 1 else "s")


class LLMProvider(Protocol):
    name: str

    def write(self, dossier: dict[str, Any], prior: list[Claim], errors: list[dict], attempt: int) -> list[Claim]:
        """Return the full list of claims. ``prior``/``errors`` are the previous attempt and the
        verifier's complaints about it (empty on the first attempt)."""

    def baseline(self, dossier: dict[str, Any]) -> list[Claim]:
        """The spec's single-prompt baseline: raw transactions in, narrative out, no tools/verifier."""


# --------------------------------------------------------------------------------------------------
# Evidence selection shared by the stub and by tests: which transactions back which statement.
# --------------------------------------------------------------------------------------------------
def _ids(txns: list[dict]) -> list[int]:
    return [t["id"] for t in txns]


def evidence_for(ind_support: dict[str, Any], dossier: dict[str, Any]) -> list[int]:
    acct, txns, f = dossier["account"], dossier["txns"], dossier["features"]
    if ind_support.get("require_cycle"):
        return sorted(set(f["cycle_txn_ids"]))
    if "min_near_threshold" in ind_support:
        return _ids([t for t in txns if t["from_account"] == acct and 9000 <= t["amount"] < 10000])
    if "min_distinct_senders" in ind_support:
        return _ids([t for t in txns if t["to_account"] == acct])
    if "min_distinct_recipients" in ind_support:
        return _ids([t for t in txns if t["from_account"] == acct])
    return _ids(txns)  # pass-through style: need both directions


class StubProvider:
    name = "stub"

    def __init__(self, fault_rate: float | None = None):
        self.fault_rate = config.STUB_FAULT_RATE if fault_rate is None else fault_rate

    # -- claim templates ------------------------------------------------------------------------
    def _templates(self, d: dict[str, Any], include_indicators: bool, banned: set[str]) -> list[Claim]:
        acct, txns = d["account"], d["txns"]
        ins = [t for t in txns if t["to_account"] == acct]
        outs = [t for t in txns if t["from_account"] == acct]
        out: list[Claim] = []
        day = lambda ts: ts[:10]
        if ins:
            out.append(Claim(
                f"Between {day(ins[0]['ts'])} and {day(ins[-1]['ts'])}, account {acct} received {_n(len(ins), 'transfer')} "
                f"totalling {money(sum(t['amount'] for t in ins))} from {_n(len({t['from_account'] for t in ins}), 'distinct sender')}.",
                _ids(ins), key="inflow"))
        if outs:
            out.append(Claim(
                f"Between {day(outs[0]['ts'])} and {day(outs[-1]['ts'])}, account {acct} sent {_n(len(outs), 'transfer')} "
                f"totalling {money(sum(t['amount'] for t in outs))} to {_n(len({t['to_account'] for t in outs}), 'distinct recipient')}.",
                _ids(outs), key="outflow"))
        if txns:
            big = max(txns, key=lambda t: t["amount"])
            out.append(Claim(
                f"The largest single transfer was {money(big['amount'])} from {big['from_account']} to {big['to_account']} "
                f"on {day(big['ts'])} (#{big['id']}).", [big["id"]], key="largest"))
        if include_indicators:
            for c in d["candidates"]:
                if c["id"] in banned:
                    continue
                ev = evidence_for(c["support"], d)
                if ev:
                    out.append(Claim(
                        f"This activity is consistent with FINTRAC indicator {c['id']} ({c['category']}): {c['text']}",
                        ev, [c["id"]], key=f"ind:{c['id']}"))
        return out

    # -- fault injection ------------------------------------------------------------------------
    def _corrupt(self, c: Claim, rng: random.Random, d: dict[str, Any]) -> Claim:
        """Introduce ONE realistic LLM-style mistake. Kinds that do not apply are skipped."""
        s = c.sentence
        kinds = ["fake_number"]
        if re.search(r"\$[\d,]+\.\d{2}", s): kinds.append("amount")
        if re.search(r"\d{4}-\d{2}-\d{2}", s): kinds.append("date")
        if re.search(r"\bA\d{5}\b", s): kinds.append("account")
        if re.search(r"\d+ (?:transfers?|distinct senders?|distinct recipients?)", s): kinds.append("count")
        kinds.append("txn_id")
        if c.indicator_ids: kinds.append("bad_indicator")
        kind = rng.choice(kinds)
        if kind == "amount":
            m = re.search(r"\$([\d,]+\.\d{2})", s)
            v = float(m.group(1).replace(",", "")) * rng.choice([1.1, 0.9, 1.01]) + 0.37
            s = s[:m.start()] + money(v) + s[m.end():]
        elif kind == "date":
            m = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
            s = s[:m.start()] + f"{m.group(1)}-{m.group(2)}-{(int(m.group(3)) % 27) + 1:02d}" + s[m.end():]
            if s == c.sentence:  # day already matched the shifted value
                s = s.replace(m.group(0), f"{m.group(1)}-{m.group(2)}-28", 1)
        elif kind == "account":
            m = re.search(r"\bA\d{5}\b", s)
            s = s[:m.start()] + "A99999" + s[m.end():]
        elif kind == "count":
            m = re.search(r"(\d+) (transfers?|distinct senders?|distinct recipients?)", s)
            s = s[:m.start()] + f"{int(m.group(1)) + 3} {m.group(2)}" + s[m.end():]
        elif kind == "fake_number":
            s = s.rstrip(".") + ", within 14 hours."
        elif kind == "txn_id":
            c.transaction_ids = c.transaction_ids + [10_000_000 + rng.randint(0, 999)]
        elif kind == "bad_indicator":
            # a *real* fault: an indicator whose support conditions fail even on the whole alert window
            inds = load_indicators()
            wrong = [i for i in d["all_indicator_ids"] if i not in d["supported_ids"]
                     and check_support(inds[i], d["features"])]
            if wrong:
                c.indicator_ids = c.indicator_ids + [rng.choice(sorted(wrong))]
            else:
                c.transaction_ids = c.transaction_ids + [10_000_000]
                kind = "txn_id"
        c.sentence, c.meta["injected_fault"] = s, kind
        return c

    def _maybe_fault(self, claims: list[Claim], d: dict[str, Any], attempt: int) -> list[Claim]:
        for c in claims:
            seed = int(hashlib.sha256(f"{d['alert_id']}|{attempt}|{c.key}".encode()).hexdigest(), 16)
            rng = random.Random(seed)
            if rng.random() < self.fault_rate:
                self._corrupt(c, rng, d)
        return claims

    # -- interface ------------------------------------------------------------------------------
    def write(self, dossier, prior, errors, attempt):
        banned = {i for e in errors if e.get("code") == "indicator_unsupported" for i in [e.get("indicator_id", "")]}
        fresh = self._templates(dossier, True, banned)
        if not prior:
            return self._maybe_fault(fresh, dossier, attempt)
        # Repair: keep claims that passed, regenerate only the ones that failed (a real LLM would
        # rewrite the lot; keeping verified claims is the cheap deterministic equivalent).
        ok = {c.key: c for c in prior if c.verified}
        redo = [c for c in fresh if c.key not in ok]
        redo = self._maybe_fault(redo, dossier, attempt)
        merged = {c.key: c for c in fresh}
        merged.update({c.key: c for c in redo}); merged.update(ok)
        return [merged[c.key] for c in fresh]

    def baseline(self, dossier):
        claims = self._templates(dossier, False, set())
        return self._maybe_fault(claims, dossier, attempt=0)


SYSTEM_PROMPT = """You are an AML investigation assistant. Write a case narrative as a JSON list of claims:
[{"sentence": str, "transaction_ids": [int], "indicator_ids": [str]}]
A program checks every claim against the ledger, using ONLY the transactions that claim cites. Be specific: an
analyst needs exact counts, totals and dates, not "multiple" or "a short period".

Write these claims, in this order, where they apply:
1. Inflows: "Between <first date> and <last date>, account <A> received <N> transfers totalling $<sum> from
   <N> distinct senders." Cite every incoming transfer.
2. Outflows: the same shape with "sent", "to <N> distinct recipients". Cite every outgoing transfer.
3. The largest single transfer: amount, "from <A> to <B>", date and #<id>. Cite that one transfer.
4. One claim per candidate indicator whose "support" rule holds (e.g. min_distinct_senders: 10 needs at least
   10 distinct senders in the transfers you cite): "This activity is consistent with FINTRAC indicator <ID>: ..."
   Cite the indicator ID and the transfers that show it. Skip an indicator whose rule does not hold.
The "facts" field has the counts and totals for the whole window; use them when you cite all the matching transfers.

Format rules: money as $1,234.56, dates as YYYY-MM-DD, accounts as given, transactions as #<id>. Counts only as
"<N> transfers", "<N> distinct senders" or "<N> distinct recipients", always in digits (singular for 1:
"1 transfer", "1 distinct recipient"). A date range must run from
the first to the last cited transfer. No other numbers (no hours, percentages or ratios). Never recommend filing a
report; a human decides. Output JSON only."""


class AnthropicProvider:
    """Real-LLM writer. Untested against the live API in this repo (no key at build time)."""
    name = "anthropic"

    def __init__(self, model: str | None = None):
        # Check the key first: without it, the clear error must win even if the optional package is missing.
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        import anthropic  # optional dependency: pip install -e ".[anthropic]"
        self.client = anthropic.Anthropic()
        self.model = model or config.ANTHROPIC_MODEL
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def _call(self, user: str) -> list[Claim]:
        resp = self.client.messages.create(model=self.model, max_tokens=4000, system=SYSTEM_PROMPT,
                                           messages=[{"role": "user", "content": user}])
        self.usage["input_tokens"] += resp.usage.input_tokens
        self.usage["output_tokens"] += resp.usage.output_tokens
        return _claims_from("".join(b.text for b in resp.content if b.type == "text"))

    def write(self, dossier, prior, errors, attempt):
        return self._call(_write_message(dossier, errors))

    def baseline(self, dossier):
        return self._call(_baseline_message(dossier))


# Shared by every real-LLM writer, so they all see the same prompt and are read the same way.
def _write_message(dossier: dict[str, Any], errors: list[dict]) -> str:
    # Facts code already computed from these transactions (lists of IDs left out), so the model states them, not guesses
    facts = {k: v for k, v in dossier["features"].items() if not isinstance(v, list)}
    payload = {"account": dossier["account"], "window": dossier["window"], "facts": facts,
               "transactions": dossier["txns"][:200],
               "candidate_indicators": [{k: c[k] for k in ("id", "category", "text", "support")} for c in dossier["candidates"]]}
    msg = json.dumps(payload)
    if errors:
        msg += "\n\nYour previous draft failed verification. Fix these errors:\n" + json.dumps(errors)
    return msg


def _baseline_message(dossier: dict[str, Any]) -> str:
    return json.dumps({"account": dossier["account"], "transactions": dossier["txns"][:200]})


def _claims_from(text: str) -> list[Claim]:
    """The JSON list of claims in a reply (code fences or prose around it are ignored)."""
    data = json.loads(text[text.index("["): text.rindex("]") + 1])
    return [Claim(str(c["sentence"]), [int(i) for i in c.get("transaction_ids", [])],
                  [str(i) for i in c.get("indicator_ids", [])], key=f"c{n}") for n, c in enumerate(data)]


# Free-tier services that speak the OpenAI chat format: (base URL, key variable, default model).
OPENAI_COMPAT = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "gemini-3.8-flash"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openrouter/free"),
}


class OpenAICompatProvider:
    """Real-LLM writer over any OpenAI-compatible chat API (Gemini, Groq, OpenRouter). Model: CASEFILE_MODEL."""

    def __init__(self, service: str, model: str | None = None, client: Any = None):
        base, env, default_model = OPENAI_COMPAT[service]
        key = os.environ.get(env)
        if not key:
            raise RuntimeError(f"{env} is not set")
        import httpx  # optional dependency: pip install -e ".[openai-compat]"
        self.name, self.url = service, base + "/chat/completions"
        self.model = model or config.COMPAT_MODEL or default_model
        self.client = client or httpx.Client(timeout=300)  # free models can take minutes on a long case
        self.headers = {"Authorization": f"Bearer {key}"}
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def _call(self, user: str) -> list[Claim]:
        body = {"model": self.model, "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                                  {"role": "user", "content": user}]}
        data = self._post(body)
        usage = data.get("usage") or {}
        self.usage["input_tokens"] += usage.get("prompt_tokens") or 0
        self.usage["output_tokens"] += usage.get("completion_tokens") or 0
        return _claims_from(data["choices"][0]["message"]["content"] or "")

    def _post(self, body: dict, waits: tuple[int, ...] = (10, 30)) -> dict:
        """POST, retrying busy (429), server (5xx), timed-out and dropped requests after each wait."""
        import httpx
        for wait in (*waits, None):  # None = last try: errors are raised
            try:
                r = self.client.post(self.url, json=body, headers=self.headers)
            except httpx.TransportError:  # timed out or connection dropped
                if wait is None:
                    raise
                time.sleep(wait)
                continue
            if (r.status_code == 429 or r.status_code >= 500) and wait is not None:
                time.sleep(wait)
                continue
            r.raise_for_status()  # other errors, like 401 (wrong key), fail at once
            return r.json()

    def write(self, dossier, prior, errors, attempt):
        return self._call(_write_message(dossier, errors))

    def baseline(self, dossier):
        return self._call(_baseline_message(dossier))


def get_provider(name: str | None = None) -> LLMProvider:
    name = (name or config.PROVIDER).lower()
    if name == "anthropic":
        return AnthropicProvider()
    if name == "stub":
        return StubProvider()
    if name in OPENAI_COMPAT:
        return OpenAICompatProvider(name)
    raise ValueError(f"unknown provider {name!r}")
