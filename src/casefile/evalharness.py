"""Evaluation harness. Everything reported here is computed, nothing is hand-entered.

Eval set: 50 alerts from the held-out ('test') split - 30 truly suspicious (spread over the five
planted patterns) and 20 false positives. Ground truth comes from the synthetic ledger's labels.

Metrics (all deterministic - no LLM judge, so no Ragas; see README "limits"):
  citation_accuracy        % of emitted claims that pass the ledger check (CI gate: must be 100%)
  pattern_accuracy         classified pattern == planted pattern (suspicious alerts only)
  context_recall           share of suspicious alerts where >=1 indicator tagged to the true pattern was retrieved
  escalation precision/recall   risk-model suggestion vs ground truth
  verifier detection       of claims the stub deliberately corrupted, how many the verifier flagged
  baseline                 same writer, no tools/typology/verifier: % of claims that pass the ledger check

IMPORTANT: with the stub provider the "writer" is a template and faults are injected on purpose.
The baseline-vs-Casefile gap therefore measures the verifier loop's repair power on *synthetic,
injected* errors - NOT the error rate of any real LLM. Run with CASEFILE_PROVIDER=anthropic for that.
"""
from __future__ import annotations

import json
import random
import statistics
from typing import Any

from . import agent, config, db
from .claims import Claim
from .indicators import BgeRetriever, TfidfRetriever, describe_behaviour, get_retriever, load_indicators
from .llm import LLMProvider, StubProvider
from .tools import LedgerTools
from .verifier import verify_claim

N_SUSPICIOUS, N_BENIGN = 30, 20


def select_eval_alerts(con, seed: int = 3) -> list[dict]:
    rng = random.Random(seed)
    rows = [dict(r) for r in con.execute("SELECT * FROM alerts WHERE split = 'test' ORDER BY id")]
    rng.shuffle(rows)
    seen_acct: set[str] = set()
    by_pat: dict[str, list[dict]] = {}
    benign: list[dict] = []
    for r in rows:  # one alert per account
        if r["account_id"] in seen_acct:
            continue
        seen_acct.add(r["account_id"])
        if r["truth_suspicious"]:
            by_pat.setdefault(r["truth_pattern"], []).append(r)
        else:
            benign.append(r)
    sus: list[dict] = []
    pats = sorted(by_pat)
    while len(sus) < N_SUSPICIOUS and any(by_pat.values()):  # round-robin over patterns
        for p in pats:
            if by_pat[p] and len(sus) < N_SUSPICIOUS:
                sus.append(by_pat[p].pop())
    return sus + benign[:N_BENIGN]


class _Recorder:
    """Wraps a provider and remembers every claim list the writer produced (for fault accounting)."""
    def __init__(self, inner: LLMProvider):
        self.inner, self.name, self.produced = inner, inner.name, []

    def write(self, dossier, prior, errors, attempt):
        out = self.inner.write(dossier, prior, errors, attempt)
        self.produced += [Claim.from_dict(c.to_dict()) for c in out]
        return out

    def baseline(self, dossier):
        return self.inner.baseline(dossier)


def _pct(num: int, den: int) -> float | None:
    return round(100 * num / den, 2) if den else None


def _unhinted_retrieval(cases: list[tuple[str, str]], inds) -> dict[str, Any]:
    """Stage-1 retrieval quality with the pattern-tag rerank switched OFF: for each suspicious alert, is at
    least one of the top 4 retrieved indicators tagged to the true planted pattern? Reported for each
    available retriever so the TF-IDF vs bge-small difference is visible rather than hidden by the rerank."""
    out: dict[str, Any] = {}
    for name, make in (("tfidf", TfidfRetriever), ("bge-small-en-v1.5", BgeRetriever)):
        try:
            r = make()
        except Exception as e:  # embeddings extra not installed / model not cached
            out[name] = f"unavailable ({type(e).__name__})"
            continue
        top = [(truth, [ind for ind, _ in r.search(q, None, k=4)]) for q, truth in cases]
        out[name] = {"recall_at_1_pct": _pct(sum(truth in got[0].patterns for truth, got in top), len(top)),
                     "recall_at_4_pct": _pct(sum(any(truth in g.patterns for g in got) for truth, got in top), len(top)),
                     "n": len(top)}
    return out


def evaluate(provider: LLMProvider, db_path=None, label: str = "") -> dict[str, Any]:
    con = db.rw(db_path)
    alerts = select_eval_alerts(con)
    ro = db.ledger_ro(db_path)
    tools = LedgerTools(ro)
    inds = load_indicators()
    rec = _Recorder(provider)
    graph = agent.build_graph(rec, db_path, interactive=False)

    emitted_total = emitted_ok = 0
    base_total = base_ok = base_cases_clean = 0
    pat_ok = pat_n = recall_hits = recall_n = 0
    ind_recall_num = ind_recall_den = 0
    tp = fp = fn = tn = 0
    loops, latencies, statuses = [], [], []
    inj_total = inj_caught = clean_total = clean_flagged = 0
    retr_cases: list[tuple[str, str]] = []

    for a in alerts:
        before = len(rec.produced)
        out = agent.run_case(graph, a["id"])
        d = out["dossier"]
        statuses.append(out["status"]); loops.append(min(out["loops"], config.MAX_VERIFY_LOOPS))  # a 4th failure means manual review, not a 4th repair
        latencies.append(out["latency_ms"])
        # citation accuracy on what the analyst would actually see
        for c in out["claims"]:
            emitted_total += 1
            emitted_ok += not verify_claim(ro, a["account_id"], Claim.from_dict(c))
        # verifier quality: re-check every claim the writer ever produced for this alert
        for c in rec.produced[before:]:
            flagged = bool(verify_claim(ro, a["account_id"], c))
            if c.meta.get("injected_fault"):
                inj_total += 1; inj_caught += flagged
            else:
                clean_total += 1; clean_flagged += flagged
        # baseline: raw transactions in, narrative out, no verifier
        dossier = {**d, "candidates": []}
        base = provider.baseline(dossier)
        ok = [not verify_claim(ro, a["account_id"], c) for c in base]
        base_total += len(ok); base_ok += sum(ok); base_cases_clean += all(ok)
        # pattern + retrieval
        if a["truth_suspicious"]:
            pat_n += 1; pat_ok += d["pattern"] == a["truth_pattern"]
            retr_cases.append((describe_behaviour(d["features"]), a["truth_pattern"]))
            want = {i for i, x in inds.items() if a["truth_pattern"] in x.patterns}
            got = set(d["supported_ids"]) & want
            recall_n += 1; recall_hits += bool(got)
            ind_recall_num += len(got); ind_recall_den += len(want)
        # escalation
        pred = out["suggested_action"] == "escalate"
        truth = bool(a["truth_suspicious"])
        tp += pred and truth; fp += pred and not truth; fn += (not pred) and truth; tn += (not pred) and not truth

    n = len(alerts)
    srt = sorted(latencies)
    p99 = srt[min(n - 1, int(0.99 * n))]
    res = {
        "retriever": get_retriever().name,
        "retrieval_unhinted": _unhinted_retrieval(retr_cases, inds),
        "label": label, "provider": provider.name, "fault_rate": getattr(provider, "fault_rate", None),
        "n_alerts": n, "n_suspicious": sum(a["truth_suspicious"] for a in alerts),
        "casefile": {
            "citation_accuracy_pct": _pct(emitted_ok, emitted_total),
            "claims_emitted": emitted_total,
            "verified_cases_pct": _pct(statuses.count("verified"), n),
            "needs_manual_review_pct": _pct(statuses.count("needs_manual_review"), n),
            "mean_loops": round(statistics.mean(loops), 3), "max_loops": max(loops),
            "latency_ms_p50": int(statistics.median(latencies)), "latency_ms_p99": p99,
        },
        "baseline_no_verifier": {
            "citation_accuracy_pct": _pct(base_ok, base_total), "claims": base_total,
            "fully_correct_narratives_pct": _pct(base_cases_clean, n),
        },
        "pattern_accuracy_pct": _pct(pat_ok, pat_n),
        "context_recall": {"any_true_pattern_indicator_retrieved_pct": _pct(recall_hits, recall_n),
                           "indicator_level_recall_pct": _pct(ind_recall_num, ind_recall_den)},
        "escalation": {"precision_pct": _pct(tp, tp + fp), "recall_pct": _pct(tp, tp + fn),
                       "tp": tp, "fp": fp, "fn": fn, "tn": tn, "threshold": agent.ESCALATE_THRESHOLD},
        "verifier_on_injected_faults": {
            "claims_with_injected_fault": inj_total, "flagged_pct": _pct(inj_caught, inj_total),
            "clean_claims": clean_total, "false_alarm_pct": _pct(clean_flagged, clean_total)},
    }
    ro.close(); con.close()
    return res


def run_all(db_path=None) -> dict[str, Any]:
    runs = [evaluate(StubProvider(fault_rate=r), db_path, f"stub fault_rate={r}") for r in (0.0, 0.3, 0.6)]
    model = None
    try:
        import joblib
        model = joblib.load(config.MODEL_PATH)["metrics"]
    except Exception:  # model not trained yet
        pass
    out = {"risk_model_test_metrics": model, "runs": runs}
    config.EVAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    config.EVAL_OUT.write_text(json.dumps(out, indent=2))
    return out
