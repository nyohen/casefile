# Explain-back questions

After each build phase, try to answer these out loud *without looking at the code*, then check yourself against the file named at the end of each question.

## Phase 1: Data (`generate.py`, `db.py`)
1. Why does the ledger have `is_laundering` and `pattern` columns, and who is NOT allowed to read them? (`tools.py`, `db.ledger_ro`)
2. Why plant benign look-alikes such as merchants and payroll accounts? What would the project demonstrate without them?
3. Why does each planted scheme get its own accounts, and what goes wrong in the model evaluation if they overlap? (`risk.assign_splits`)

## Phase 2: Alert rules and risk model (`rules.py`, `features.py`, `risk.py`)
1. Pick one SQL rule (say fan-in). What are its window and threshold, and why will it also fire on a merchant?
2. Why is one `compute_features` function shared by the model, the typology classifier and the verifier?
3. The model scores AUC 0.98. Give two reasons that number would not carry over to real bank data.

## Phase 3: Indicators and retrieval (`indicators.py`, `data/indicators.json`)
1. What are the two retrieval stages, and what real components do they stand in for?
2. What does `check_support` do, and why is a deterministic check safer than asking an LLM "is this indicator supported?"
3. The indicator sentences are verbatim FINTRAC text, but the ids, pattern tags and support thresholds are yours. Why does that distinction matter, and what must you do before real use?

## Phase 4: Agent and verifier (`agent.py`, `verifier.py`, `llm.py`)
1. Walk through what happens when the verifier finds a wrong amount: which node runs next, what does it receive, and when does the loop stop?
2. Rule 7 rejects any numeral the verifier cannot tie to a ledger fact. Why reject rather than ignore?
3. Why does the human decision use `interrupt()` and why is the case saved to the database *before* it? Who decides, and why is that a legal and not just a design choice?

## Phase 5: Evaluation and API (`evalharness.py`, `api.py`)
1. "Citation accuracy is 100%". Explain why that number is partly true by construction, and name the three metrics that are more informative.
2. What does the baseline-vs-Casefile table actually measure when the writer is the stub? What would you run to measure a real LLM?
3. The first eval found the verifier flagged only ~95% of injected faults. What was the hole and how was it closed?

## Phase 6: UI (`frontend/src`)
1. Which SSE events does the UI listen to, and how does it decide which node on the execution graph is "active"? (`App.tsx: nextAfter`)
2. How does hovering a sentence light up edges in the money-flow graph? What ties a sentence to an edge?
3. Name two things about the UI that were not verified (hint: README "Honest limits") and how you would verify them.
