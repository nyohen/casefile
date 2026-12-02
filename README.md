# Casefile

An anti-money-laundering (AML) alert investigator where **every sentence in the write-up is backed by real transaction IDs, and every number in it is checked against the ledger by plain code, not by the LLM.**

It does the repetitive first pass an AML analyst does by hand: pull the account's history, trace where the money came from and went, match the pattern to regulator-style red flags, and write it up. A human analyst always makes the final call (escalate / close / request info). Casefile never files anything.

> Status: working vertical slice. Runs with no API keys by default (the writer is an offline stub), or on a real LLM: a free-tier run on 20 alerts is in [Real-model run](#real-model-run-2026-12-02). Indicator retrieval uses real `bge-small-en-v1.5` embeddings when the `embeddings` extra is installed (TF-IDF fallback otherwise). Read **[Honest limits](#honest-limits)** before quoting any number below.

## Why

An investigation with one wrong amount is worse than none. LLMs write fluent text but get numbers wrong. So the design splits the job:

| Job | Done by |
|---|---|
| Find alerts, pull transactions, trace 2-hop flow | SQL (read-only, parameterized tools) |
| Score alert risk | gradient-boosted tabular model |
| Match behaviour to red-flag indicators | bge-small embeddings (or TF-IDF) + pattern-tag rerank + deterministic support check |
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
    R[(FINTRAC indicator text<br/>9 verbatim sentences)] -.-> T
    K[Risk model<br/>GradientBoosting] -.-> A
```

Walkthrough of one case: `GET /api/alerts/{id}/run` streams one event per node, so the UI can draw the live execution graph, including the verifier-to-investigator loop.

### What the verifier checks (`src/casefile/verifier.py`)

For each claim (one sentence + the transaction and indicator IDs it relies on):

1. Every cited transaction exists. 2. Every `#id` in the text is cited.
3. Every `$amount` equals a cited transfer, or the sum of cited inflows / outflows / all ("$3,000" only if it is exactly $3,000.00).
4. Every date is the date of a cited transfer; a range ("between D1 and D2", "D1 to / through / until D2") spans the cited transfers exactly.
5. Every account ID is a party to a cited transfer, and "X sent ... to Y" / "Y received ... from X" matches a cited transfer's direction.
6. Every "N transfers / distinct senders / recipients" count is right.
7. **No other numeral is allowed**, and neither are numbers written as words ("twelve"): an unrecognised number is rejected, not ignored.
8. Every cited indicator exists and its support conditions hold on the cited transfers (e.g. fan-in needs >= 10 distinct senders).

An empty or unreadable draft is itself a failure, so it can never count as verified.

Failures go back to the investigator/writer as specific, machine-readable errors. After 3 repair loops the case becomes **needs manual review** and the failed claims are withheld.

## Repo layout

```
src/casefile/
  generate.py     synthetic AML ledger with planted, labelled laundering patterns + benign look-alikes
  rules.py        SQL alert rules (fan-in, fan-out, rapid in/out, structuring, round-trip)
  tools.py        read-only parameterized ledger tools (the LLM never writes SQL)
  features.py     pattern features, cycle finder, typology classifier (shared by model/matcher/verifier)
  risk.py         tabular risk model, leakage-controlled train/test split
  indicators.py   indicator corpus (verbatim FINTRAC text), bge-small / TF-IDF retrieval + rerank, deterministic support check
  tracing.py      optional Arize Phoenix tracing (CASEFILE_TRACING=phoenix)
  llm.py          writer providers: offline StubProvider, AnthropicProvider, OpenAICompatProvider (Gemini / Groq / OpenRouter)
  verifier.py     the deterministic ledger verifier
  agent.py        the cyclic LangGraph graph + human interrupt
  evalharness.py  50-alert eval + baseline + verifier fault-detection
  realrun.py      real-model run: mixed benign/suspicious sample, one report per case
  api.py          FastAPI (+ SSE stream) ; cli.py: build / eval / serve / real-run
frontend/         React + TypeScript + Vite UI
tests/            pytest (54 tests)
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
docs/             EXPLAIN-BACK.md, eval-results.json (real output of the eval run below), real-model-run-2026-12-02.jsonl
DECISIONS.md      design decisions and trade-offs
```

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,embeddings]"  # embeddings = fastembed (real bge-small); optional extras: anthropic, phoenix

python -m casefile.cli build       # generate ledger, alerts, train risk model  (~10 s)
pytest -q                          # 54 tests, ~15 s  (CASEFILE_RETRIEVER=tfidf for fully offline)
python -m casefile.cli eval        # prints metrics, writes data/eval_results.json; exit 1 if citation accuracy < 100%
python -m casefile.cli serve       # API on http://127.0.0.1:8000

# UI (needs Node 18+)
cd frontend && npm install && npm run dev      # http://localhost:5173 (proxies /api to :8000)
#   or: npm run build  -> the API then serves the UI itself at http://127.0.0.1:8000
```

Useful env vars: `CASEFILE_RETRIEVER=auto|bge|tfidf` (default `auto`: bge-small if loadable, else TF-IDF with a log warning; `bge` fails loudly), `CASEFILE_TRACING=phoenix` (+ `PHOENIX_COLLECTOR_ENDPOINT`), `CASEFILE_PROVIDER=stub|anthropic|gemini|groq|openrouter` (default `stub`), `ANTHROPIC_API_KEY` + `CASEFILE_ANTHROPIC_MODEL`, or for the free tiers (`pip install -e ".[openai-compat]"`) `GEMINI_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` + an optional `CASEFILE_MODEL` (never commit a key; `.env` is git-ignored), and `CASEFILE_FAULT_RATE=0.4` (stub only: makes the writer deliberately wrong so you can watch the verifier loop in the UI).

Docker (image **built and run locally 2026-10-02** on Rancher Desktop/arm64: `/api/health` returned OK and the UI returned 200; the CI `docker` job also passed on GitHub Actions on 2026-10-14). Behind a TLS-inspecting proxy add `--secret id=ca,src=<ca-bundle.pem>` to `docker build`:

```bash
docker compose up --build        # http://localhost:8000 ; ledger + risk model are built on first start into a volume
```

Behind a corporate TLS proxy the first bge-small download can fail with `CERTIFICATE_VERIFY_FAILED`; `truststore` (included in the `embeddings` extra) makes Python use the OS trust store, which `indicators.py` does when it is installed. If port 8000 is taken on your machine: `python -m casefile.cli serve --port 8765`.

## Measured results

Produced by `python -m casefile.cli eval` on this machine; raw output in [`docs/eval-results.json`](docs/eval-results.json). **Everything here is on a synthetic ledger, with the offline stub "writer" (a string template, not a language model). Retrieval in this run: real `BAAI/bge-small-en-v1.5` embeddings (ONNX via fastembed) over the real FINTRAC sentences.** 50 held-out alerts: 30 truly suspicious (spread across the 5 planted patterns), 20 false positives.

Ledger: 4,000 accounts, 58,256 transfers (1,909 labelled laundering, 3.3%), 349 alerts from 5 SQL rules.

| Metric | Result |
|---|---|
| Citation accuracy of what Casefile emits (all 3 configs below) | **100.0%** (CI gate passes; 244 / 241 / 214 claims) |
| Pattern accuracy vs planted label (30 suspicious alerts) | 96.67% (29/30) |
| Context recall: >=1 indicator tagged to the true pattern retrieved | 100% (30/30); indicator-level recall 95.45% |
| Escalation (risk score >= 0.5, untuned) precision / recall | 79.41% / 90.0% (TP 27, FP 7, FN 3, TN 13) |
| Risk model on held-out split (143 alerts) | AUC 0.984, average precision 0.996 |
| Stage-1 retrieval alone (pattern-tag rerank OFF): true-pattern indicator in top 1 / top 4 | TF-IDF 80% / 100%; **bge-small 80% / 100%** (30 suspicious alerts, 9-indicator corpus) |

The last row is the honest comparison between the two retrievers: **no measurable difference** on this tiny corpus (top-4 of 9 is nearly saturated and the retrieval query is a templated sentence). The end-to-end context-recall numbers above are mostly carried by the pattern-tag rerank and the deterministic support filter, not by the embeddings. bge-small is real, but it is not shown to be better here.

Baseline vs Casefile, **with the stub writer deliberately corrupting claims at the given rate** (injected faults: wrong amount/date/account/count, fake transaction ID, invented number, unsupported indicator):

| Injected fault rate | Baseline (no verifier) citation accuracy | Baseline fully-correct narratives | Casefile emitted citation accuracy | Casefile cases verified / sent to manual review | Mean repair loops |
|---|---|---|---|---|---|
| 0.0 | 100.0% | 100.0% | 100.0% | 100% / 0% | 0.00 |
| 0.3 | 70.37% | 28.0% | 100.0% | 94% / 6% | 1.26 |
| 0.6 | 40.0% | 8.0% | 100.0% | 52% / 48% | 2.50 |

Verifier quality on those injected faults: of 100 (rate 0.3) and 317 (rate 0.6) deliberately corrupted claims, **100% were flagged**; **0 of 455 / 539 clean claims were falsely flagged.** (An earlier run caught only ~95%: the date check accepted any real date, so a wrong "between" endpoint slipped through. That is now rule 4 above and has a test.)

Latency (no LLM calls, bge-small on CPU): p50 13 ms / p99 281 ms per case at rate 0.0 (the p99 is the first case paying the one-off embedding-model load; with TF-IDF the earlier run was p50 4 ms / p99 11 ms). Cost is $0 (no API).

### Real-model run (2026-12-02)

The writer was run on a real LLM for the first time: `nvidia/nemotron-3-ultra-550b-a55b:free` through OpenRouter's free tier (`CASEFILE_PROVIDER=openrouter`). 20 alerts, two benign and two suspicious for each of the five rules. Raw results: [`docs/real-model-run-2026-12-02.jsonl`](docs/real-model-run-2026-12-02.jsonl). To repeat it: `CASEFILE_PROVIDER=openrouter CASEFILE_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free python -m casefile.cli real-run --out run.jsonl` (with `OPENROUTER_API_KEY` set). Free models change and are rate-limited, so a repeat will not match exactly.

| | Result |
|---|---|
| Cases verified (none sent to manual review) | 20 / 20 |
| Claims emitted, all passing the verifier | 100 |
| Supported indicators cited | 44 / 44, none cited that did not hold |
| Repair loops | 18 cases needed none, 2 needed one |
| Time per case | median 96 s, max 872 s (free tier, including retries) |

What the first runs found, all fixed before this table: an unreadable reply crashed the case, and an empty reply counted as verified; the model wrote vague, number-free sentences until it was given the computed facts and the indicator rules; and round-trip cases lost FIN-03/FIN-08 until the model was given the cycle's transaction IDs (the 4 round-trip cases here are from the re-run after that fix; the other 16 ran just before it, which that change does not affect).

Read it with the limits below: 20 cases is small, it is one free model, and the indicator rules are my own mapping. Every claim checks out against the ledger, which is not the same as every narrative being useful (see "Correct facts can still point the wrong way").

## Honest limits

- **Synthetic data, not the IBM dataset.** The IBM AML dataset was not downloadable offline, so `generate.py` plants five patterns in a made-up ledger (the spec's own fallback). The patterns are crisp and the benign look-alikes are few, so the risk model and pattern classifier look far better than they would on real data. Treat AUC 0.98 as "the plumbing works", not "this detects money laundering".
- **The stub writer is a template, not an LLM.** The baseline-vs-Casefile gap above measures how well the verifier loop repairs *injected* mistakes. The real-model run above is the only measurement with an actual LLM, and it is 20 cases on one free model. `AnthropicProvider` is implemented but was **never run against the live API** (no key); the free-tier writer shares its prompt and parsing.
- **100% citation accuracy is partly by construction**: Casefile emits only claims that passed the verifier, and the eval re-checks them with the same verifier. The meaningful numbers are the fault-detection rate, the manual-review rate, and the baseline gap. The verifier proves numbers match the ledger; it does not prove the narrative is *insightful* or that an indicator is *legally apt*.
- **Correct facts can still point the wrong way.** An indicator is cited when its support rule holds on the cited transfers, and the rules describe a pattern, not intent. So a benign account can get a fully verified narrative saying it is "consistent with" an indicator: on the real-model run, alerts 3 and 4 (benign fan-in look-alikes, risk score 0.0001) were written up as consistent with FIN-01 and FIN-07, and every claim was true. The narrative alone does not say whether an account is suspicious: the UI shows the model risk score above it, and the analyst makes the call. A later fix could have the writer state the risk score in the narrative itself.
- **Indicator corpus: 9 real FINTRAC sentences, hand-mapped.** `src/casefile/data/indicators.json` holds verbatim sentences from FINTRAC's "ML/TF indicators - Financial entities" page (page dated 2025-11-24, fetched 2026-10-02), with FINTRAC's section heading as the category. That is only 9 of the page's many indicators. The `FIN-xx` ids, pattern tags and machine-checkable `support` thresholds are **my own mapping, not FINTRAC's**, and which red flag fits which ledger pattern is a judgement call (several real indicators are generic, e.g. "Transaction is unnecessarily complex for its stated purpose"). A narrative saying "consistent with FINTRAC indicator FIN-07" uses my id, not FINTRAC's. The $10,000 threshold is still a demo value `[VERIFY]`.
- **Retrieval uses real embeddings but is small.** bge-small over 9 short sentences; no vector database (in-memory matrix), no `bge-reranker` (the rerank stage is the pattern-tag boost). See the retrieval row above: no measured gain over TF-IDF.
- **Not built vs the spec:** PostgreSQL + pgvector (the Docker daemon was not running on the build machine, so I did not try; SQLite stays), `bge-reranker` cross-encoder, Ragas metrics (need an LLM judge; not built), publishing the model to the HF Hub with skops, AWS deploy, demo video, LLM entailment judge for indicators (support is checked by deterministic rules instead), LLM-planned tool use (the investigator runs a fixed tool plan).
- **UI was driven in headless Google Chrome (puppeteer-core)**: load, select an alert, watch the repair loop, hover a sentence, record a decision, with fault injection at 0.4 and 0.9. That found and fixed: the advisory action rendering blank (it was read from state before the human-gate node wrote it), the browser tab titled "RootCause", the loop label overlapping its arc, and "1 transfers" grammar. Not checked: other browsers, narrow screens, accessibility. The scripted check is not in the repo.
- **CI:** the GitHub Actions workflow (backend tests + eval gate, frontend build, docker build) passed on 2026-12-02, including the verifier and real-model-writer changes. The image was also built and smoke-tested locally on 2026-10-02 (health + UI). Under a corporate TLS proxy the npm step needs the optional `--secret id=ca,...` CA bundle.
- **Phoenix tracing works but is opt-in and thin**: with the stub there are no LLM calls, so traces show graph-node spans and latency only (verified: 3 cases produced 3 traces in a local Phoenix 20.19 server). No token/cost data exists until the Anthropic provider is run.
- Checkpointing is in-memory (`MemorySaver`): a server restart loses paused cases (the case row is persisted to SQLite before the human gate).
- Escalation threshold 0.5 is not tuned. Eval set is 50 alerts: small; percentages move in 2% steps per alert.
- No authentication, audit trail or multi-user support. Production would need those plus drift monitoring and an analyst-feedback loop.

## License

MIT. Synthetic data only; no real customer data and nothing confidential is included.
