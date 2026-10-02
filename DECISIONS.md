# Design decisions

Each entry: the decision, why, and what it costs. IDs are referenced from code comments.

**D-01. Deterministic verifier, LLM only writes.**
Every amount/date/account/ID/count is parsed from the sentence and compared with the ledger by code; the only LLM step is the Writer. Unknown numerals are rejected rather than ignored (rule 7), which makes the writer's allowed vocabulary small but closes the "invented figure" hole. Cost: the writer cannot say things like "within 14 hours" unless that becomes a checkable fact.

**D-02. SQLite instead of PostgreSQL + pgvector; MemorySaver instead of a Postgres checkpointer.**
Goal was a vertical slice that runs with zero infrastructure on a borrowed laptop. The schema mirrors the spec's tables so a port is mechanical. Cost: no real vector index, no multi-user concurrency, paused cases do not survive a restart. The "one database, one transaction boundary" argument from the spec is therefore *not* demonstrated here.

**D-03. Synthetic ledger with planted patterns, not the IBM dataset.**
Dataset not downloadable offline; the spec names this fallback. Gives exact ground truth. Added benign look-alikes (merchants, payroll, escrow, staged big purchases, friends' triangles) so rules produce real false positives. Cost: patterns are cleaner than reality, so model/classifier metrics are optimistic.

**D-04. Fixed, read-only, parameterized tools; the agent never sees labels.**
`tools.py` is the whole surface the Investigator can touch. The read-only connection uses `mode=ro` + `PRAGMA query_only`; tool queries never select `is_laundering`/`pattern`; alert reads exclude `truth_*`. Tests assert all three.

**D-05. Retrieval = (bge-small or TF-IDF) + pattern-tag rerank + deterministic support filter.**
Originally a TF-IDF stand-in for embeddings + cross-encoder (see D-14 for the bge upgrade; the cross-encoder is still not built). The support filter is the real safety net: an indicator is only offered to the writer if the evidence satisfies its machine-readable conditions, and the verifier re-checks it on the *cited* transactions. Cost: lexical retrieval is weak on paraphrase; indicator "entailment" is rule-based, not semantic.

**D-06. One feature function feeds model, typology and verifier.**
`features.compute_features` is shared so the risk model, the pattern classifier and the indicator-support check cannot disagree about what "fan-in" means.

**D-07. Leakage-controlled split.**
Train/test split is by connected laundering group (union-find over accounts linked by laundering transfers), and each planted scheme uses its own accounts. Otherwise mules of one scheme land in both splits and inflate the score. Eval alerts are drawn only from the test split, one alert per account.

**D-08. Stub provider with fault injection.**
Without an API key, the verifier loop would never fire. The stub can corrupt claims at a configurable rate with realistic mistakes, deterministically seeded per (alert, attempt, claim). This tests the machinery; it is not an LLM-quality measurement, and the README says so wherever numbers appear. Repair regenerates only failed claims (verified ones are kept), the cheap deterministic analogue of an LLM fixing specific errors.

**D-09. Loop semantics.**
`loops` counts failed verifications. Up to 3 sent back to the investigator; the 4th failure routes to `manual_review`, which drops failed claims and sets status `needs_manual_review`. The eval reports repair loops capped at 3.

**D-10. Human gate = LangGraph `interrupt()`.**
The case is persisted *before* the interrupt (idempotent id `case-<alert>`), then the graph pauses until `POST /api/cases/{thread}/decision`. The advisory "suggested action" comes from the risk score only, not from the LLM.

**D-11. Verifier strictness found by measurement.**
First eval run flagged only ~95% of injected faults: a corrupted "between D1 and D2" endpoint still matched *some* real cited date. Added the exact-span rule (4b). Also a fault-injection bug (an "unsupported" indicator that was actually supported) was caught because the verifier was right and the fault label was wrong; the injector now only picks indicators that fail on the whole window.

**D-12. UI: plain SVG, no graph library.**
Fewer dependencies and fully readable layout code (`AgentGraph.tsx`, `FlowGraph.tsx`). Cost: static ring layout, not force-directed; large 2-hop neighbourhoods are capped at 60 edges.

**D-13. Not done on purpose (cut order from the spec):** Hub publishing, Ragas (needs an LLM judge; no key), deployment. (CI workflow, Docker and opt-in Phoenix were added later; see D-15.)

**D-14. Real bge-small-en-v1.5 behind a retriever interface; TF-IDF stays as the fallback.**
`BgeRetriever` (fastembed ONNX, cosine, bge query-instruction prefix) subclasses `TfidfRetriever`, so `search()` and the pattern-tag rerank are shared and only the similarity differs. `CASEFILE_RETRIEVER=auto|bge|tfidf`; `auto` falls back with a warning, `bge` fails loudly (CI uses it for the eval; unit tests use `tfidf` for determinism). No pgvector: Docker's daemon was not running here, and a 9-row index gains nothing from a vector DB. Measured: bge and TF-IDF tie (80% top-1, 100% top-4 without the rerank), so this is a fidelity upgrade, not a demonstrated quality gain. Gotcha: behind the corporate TLS proxy Python 3.13 rejects the proxy CA ("Basic Constraints not critical"); exporting the keychain to a PEM did not help, `truststore` (OS trust store) did.

**D-15. Verbatim FINTRAC text, project-owned mapping.**
The 9 indicators are exact sentences from FINTRAC's published page (asserted present in the fetched page when the file was generated), but which sentence is attached to which ledger pattern, the `FIN-xx` ids and the support thresholds are mine. The verifier and support filter are unaffected. Also added: CI (`.github/workflows/ci.yml`: pytest, eval gate with real bge, frontend build, docker build + smoke test), Dockerfile/compose (unbuilt locally), opt-in Phoenix tracing (`tracing.py`).

**D-16. Bugs found by actually opening the UI.**
The advisory action was blank: the stream read `suggested_action` from graph state, but it is returned by the node that then calls `interrupt()`, so it is never written. Fix: one `agent.suggest_action(score)` used by both. Lesson: type-checking and API tests passed with this bug in place.
