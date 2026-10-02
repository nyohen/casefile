# Casefile

An anti-money-laundering (AML) alert investigator where **every sentence in the write-up is backed by real transaction IDs, and every number in it is checked against the ledger by plain code, not by the LLM.**

It does the repetitive first pass an AML analyst does by hand: pull the account's history, trace where the money came from and went, match the pattern to regulator-style red flags, and write it up. A human analyst always makes the final call (escalate / close / request info). Casefile never files anything.

> Status: working vertical slice, built in a few hours. Runs fully offline with no API keys. Read **[Honest limits](#honest-limits)** before quoting any number below.

## Why

An investigation with one wrong amount is worse than none. LLMs write fluent text but get numbers wrong. So the design splits the job:

| Job | Done by |
|---|---|
| Find alerts, pull transactions, trace 2-hop flow | SQL (read-only, parameterized tools) |
| Score alert risk | gradient-boosted tabular model |
| Match behaviour to red-flag indicators | retrieval + rerank + deterministic support check |
| Write the narrative (sentence by sentence, with citations) | **LLM (the only LLM step)** |
| Check every amount, date, account, ID, count | **deterministic verifier** |
| Decide | **human** |

## Architecture

```mermaid
flowchart LR
    A[Alert<br/>SQL rules, no LLM] --> I[Investigator<br/>read-only SQL tools]
    I --> T[Typology Matcher<br/>retrieve + rerank + support filter]
    T --> W[Writer<br/>LLM or offline stub<br/>claim-level citations]
    W --> V{Verifier<br/>deterministic ledger check}
    V -- all claims pass --> H[/Analyst decision<br/>interrupt: human gate/]
    V -- errors, loops <= 3 --> I
    V -- still failing after 3 loops --> M[Manual review<br/>failed claims withheld]
    M --> H
    DB[(SQLite ledger<br/>read-only for agent)] -.-> I
    DB -.-> V
    R[(FINTRAC-style<br/>indicator corpus)] -.-> T
    K[Risk model<br/>GradientBoosting] -.-> A
```

Walkthrough of one case: `GET /api/alerts/{id}/run` streams one event per node, so the UI can draw the live execution graph, including the verifier-to-investigator loop.

### What the verifier checks (`src/casefile/verifier.py`)

For each claim (one sentence + the transaction and indicator IDs it relies on):

1. Every cited transaction exists. 2. Every `#id` in the text is cited.
3. Every `$amount` equals a cited transfer, or the sum of cited inflows / outflows / all.
4. Every date is the date of a cited transfer; "between D1 and D2" spans the cited transfers exactly.
5. Every account ID is a party to a cited transfer. 6. Every "N transfers / distinct senders / recipients" count is right.
7. **No other numeral is allowed** (an unrecognised number is rejected, not ignored).
8. Every cited indicator exists and its support conditions hold on the cited transfers (e.g. fan-in needs >= 10 distinct senders).

Failures go back to the investigator/writer as specific, machine-readable errors. After 3 repair loops the case becomes **needs manual review** and the failed claims are withheld.

## Repo layout

```
src/casefile/
  generate.py     synthetic AML ledger with planted, labelled laundering patterns + benign look-alikes
  rules.py        SQL alert rules (fan-in, fan-out, rapid in/out, structuring, round-trip)
  tools.py        read-only parameterized ledger tools (the LLM never writes SQL)
  features.py     pattern features, cycle finder, typology classifier (shared by model/matcher/verifier)
  risk.py         tabular risk model, leakage-controlled train/test split
  indicators.py   indicator corpus, TF-IDF retrieval + rerank, deterministic support check
  llm.py          provider interface: offline StubProvider + AnthropicProvider
  verifier.py     the deterministic ledger verifier
  agent.py        the cyclic LangGraph graph + human interrupt
  evalharness.py  50-alert eval + baseline + verifier fault-detection
  api.py          FastAPI (+ SSE stream) ; cli.py: build / eval / serve
frontend/         React + TypeScript + Vite UI
tests/            pytest (31 tests)
docs/             EXPLAIN-BACK.md, eval-results.json (real output of the eval run below)
DECISIONS.md      design decisions and trade-offs
```

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ".[anthropic]" for the real-LLM provider

python -m casefile.cli build       # generate ledger, alerts, train risk model  (~10 s)
pytest -q                          # 31 tests, ~10 s
python -m casefile.cli eval        # prints metrics, writes data/eval_results.json; exit 1 if citation accuracy < 100%
python -m casefile.cli serve       # API on http://127.0.0.1:8000

# UI (needs Node 18+)
cd frontend && npm install && npm run dev      # http://localhost:5173 (proxies /api to :8000)
#   or: npm run build  -> the API then serves the UI itself at http://127.0.0.1:8000
```

Useful env vars: `CASEFILE_PROVIDER=stub|anthropic` (default `stub`), `ANTHROPIC_API_KEY` (never commit it; `.env` is git-ignored), `CASEFILE_ANTHROPIC_MODEL`, and `CASEFILE_FAULT_RATE=0.4` (stub only: makes the writer deliberately wrong so you can watch the verifier loop in the UI).

## Measured results

Produced by `python -m casefile.cli eval` on this machine; raw output in [`docs/eval-results.json`](docs/eval-results.json). **Everything here is on a synthetic ledger, with the offline stub "writer" (a string template, not a language model).** 50 held-out alerts: 30 truly suspicious (spread across the 5 planted patterns), 20 false positives.

Ledger: 4,000 accounts, 58,256 transfers (1,909 labelled laundering, 3.3%), 349 alerts from 5 SQL rules.

| Metric | Result |
|---|---|
| Citation accuracy of what Casefile emits (all 3 configs below) | **100.0%** (CI gate passes; 245 / 242 / 216 claims) |
| Pattern accuracy vs planted label (30 suspicious alerts) | 96.67% (29/30) |
| Context recall: >=1 indicator tagged to the true pattern retrieved | 100% (30/30); indicator-level recall 96.97% |
| Escalation (risk score >= 0.5, untuned) precision / recall | 79.41% / 90.0% (TP 27, FP 7, FN 3, TN 13) |
| Risk model on held-out split (143 alerts) | AUC 0.984, average precision 0.996 |

Baseline vs Casefile, **with the stub writer deliberately corrupting claims at the given rate** (injected faults: wrong amount/date/account/count, fake transaction ID, invented number, unsupported indicator):

| Injected fault rate | Baseline (no verifier) citation accuracy | Baseline fully-correct narratives | Casefile emitted citation accuracy | Casefile cases verified / sent to manual review | Mean repair loops |
|---|---|---|---|---|---|
| 0.0 | 100.0% | 100.0% | 100.0% | 100% / 0% | 0.00 |
| 0.3 | 70.37% | 28.0% | 100.0% | 94% / 6% | 1.26 |
| 0.6 | 40.0% | 8.0% | 100.0% | 54% / 46% | 2.50 |

Verifier quality on those injected faults: of 101 (rate 0.3) and 310 (rate 0.6) deliberately corrupted claims, **100% were flagged**; **0 of 456 / 550 clean claims were falsely flagged.** (An earlier run caught only ~95%: the date check accepted any real date, so a wrong "between" endpoint slipped through. That is now rule 4 above and has a test.)

Latency (offline, no LLM calls): p50 4 ms / p99 11 ms per case at rate 0.0. Cost is $0 (no API).

## Honest limits

- **Synthetic data, not the IBM dataset.** The IBM AML dataset was not downloadable offline, so `generate.py` plants five patterns in a made-up ledger (the spec's own fallback). The patterns are crisp and the benign look-alikes are few, so the risk model and pattern classifier look far better than they would on real data. Treat AUC 0.98 as "the plumbing works", not "this detects money laundering".
- **The stub writer is a template, not an LLM.** The baseline-vs-Casefile gap above measures how well the verifier loop repairs *injected* mistakes. It says nothing about how often a real LLM errs. `AnthropicProvider` is implemented but was **never run against the live API** (no key at build time); its prompt and JSON parsing are untested.
- **100% citation accuracy is partly by construction**: Casefile emits only claims that passed the verifier, and the eval re-checks them with the same verifier. The meaningful numbers are the fault-detection rate, the manual-review rate, and the baseline gap. The verifier proves numbers match the ledger; it does not prove the narrative is *insightful* or that an indicator is *legally apt*.
- **Indicator corpus is paraphrased, not FINTRAC's text.** `src/casefile/data/indicators.json` is 9 author-written summaries in the style of FINTRAC's indicators and is marked unofficial. Swap in the real corpus before any serious use. The $10,000 threshold is likewise a demo value `[VERIFY]`.
- **Not built vs the spec:** PostgreSQL + pgvector (SQLite + TF-IDF instead), `bge-small` embeddings and `bge-reranker`, Ragas metrics (needs an LLM judge), Arize Phoenix tracing (latency is recorded per case; cost/tokens only tracked in the Anthropic provider), publishing the model to the HF Hub with skops, Docker Compose, AWS deploy, demo video, LLM entailment judge for indicators (support is checked by deterministic rules instead), LLM-planned tool use (the investigator runs a fixed tool plan).
- **UI was type-checked and production-built, and its API/SSE contract is tested, but I did not open it in a browser**, so layout polish and hover behaviour are unverified by eye.
- Checkpointing is in-memory (`MemorySaver`): a server restart loses paused cases (the case row is persisted to SQLite before the human gate).
- Escalation threshold 0.5 is not tuned. Eval set is 50 alerts: small; percentages move in 2% steps per alert.
- No authentication, audit trail or multi-user support. Production would need those plus drift monitoring and an analyst-feedback loop.

## License

MIT. Synthetic data only; no real customer data and nothing confidential is included.
