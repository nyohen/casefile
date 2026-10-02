import { useCallback, useEffect, useRef, useState } from "react";
import { fetchAlerts, fetchFlow, postDecision, runCase } from "./api";
import AgentGraph from "./AgentGraph";
import FlowGraph from "./FlowGraph";
import type { Alert, Flow, Narrative, NodeEvent, NodeState } from "./types";

// Where the graph goes next after each node (verifier branches, see nextAfter()).
const NEXT: Record<string, string> = {
  load_alert: "investigator",
  investigator: "typology_matcher",
  typology_matcher: "writer",
  writer: "verifier",
  manual_review: "analyst_decision",
};

function nextAfter(e: NodeEvent): string | null {
  if (e.node === "verifier") {
    if (e.n_errors === 0) return "analyst_decision";
    return (e.loops ?? 0) <= 3 ? "investigator" : "manual_review";
  }
  return NEXT[e.node] ?? null;
}

export default function App() {
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [selected, setSelected] = useState<Alert | null>(null);
  const [flow, setFlow] = useState<Flow | null>(null);
  const [states, setStates] = useState<Record<string, NodeState>>({});
  const [runs, setRuns] = useState<Record<string, number>>({});
  const [loops, setLoops] = useState(0);
  const [errors, setErrors] = useState<string[]>([]);
  const [narrative, setNarrative] = useState<Narrative | null>(null);
  const [thread, setThread] = useState<string | null>(null);
  const [awaiting, setAwaiting] = useState(false);
  const [decided, setDecided] = useState<string | null>(null);
  const [highlight, setHighlight] = useState<Set<number>>(new Set());
  const [loadError, setLoadError] = useState<string | null>(null);
  const close = useRef<(() => void) | null>(null);

  useEffect(() => {
    fetchAlerts().then(setAlerts).catch((e) => setLoadError(String(e)));
    return () => close.current?.();
  }, []);

  const select = useCallback((a: Alert) => {
    close.current?.();
    setSelected(a); setFlow(null); setNarrative(null); setThread(null);
    setAwaiting(false); setDecided(null); setHighlight(new Set());
    setStates({ load_alert: "active" }); setRuns({}); setLoops(0); setErrors([]);
    fetchFlow(a.id).then(setFlow);
    close.current = runCase(a.id, 0.45, {
      onStart: setThread,
      onNode: (e) => {
        setRuns((r) => ({ ...r, [e.node]: (r[e.node] ?? 0) + 1 }));
        if (e.loops != null) setLoops(e.loops);
        if (e.errors?.length) setErrors(e.errors.map((x) => `${x.code}: ${x.detail}`));
        const nxt = nextAfter(e);
        setStates((s) => ({
          ...s,
          [e.node]: e.node === "verifier" && e.n_errors > 0 ? "failed" : "done",
          ...(nxt ? { [nxt]: "active" } : {}),
        }));
      },
      onNarrative: setNarrative,
      onAwaiting: () => setAwaiting(true),
      onError: () => setErrors((x) => [...x, "stream error"]),
    });
  }, []);

  const decide = async (d: string) => {
    if (!thread) return;
    await postDecision(thread, d, "");
    setDecided(d); setAwaiting(false);
    setStates((s) => ({ ...s, analyst_decision: "done" }));
  };

  return (
    <div className="app">
      <header>
        <h1>Casefile</h1>
        <span className="sub">Every sentence is checked against the ledger. A human decides.</span>
      </header>
      <aside className="queue">
        <h2>Alert queue <small>(by model risk)</small></h2>
        {loadError && <p className="err">Cannot reach API: {loadError}. Is `casefile serve` running?</p>}
        <ul>
          {alerts.map((a) => (
            <li key={a.id} className={selected?.id === a.id ? "sel" : ""} onClick={() => select(a)}>
              <b>{a.risk_score.toFixed(2)}</b> <span>{a.account_id}</span> <em>{a.rule}</em>
            </li>
          ))}
        </ul>
      </aside>
      <main>
        <section>
          <h2>Execution graph</h2>
          <AgentGraph states={states} runs={runs} loops={loops} />
          {errors.length > 0 && (
            <details open={!narrative}>
              <summary>Verifier objections ({errors.length})</summary>
              <ul className="errs">{errors.map((e, i) => <li key={i}>{e}</li>)}</ul>
            </details>
          )}
        </section>
        <section>
          <h2>Money flow {selected && <small>{selected.account_id}</small>}</h2>
          <FlowGraph flow={flow} highlight={highlight} />
          <p className="legend">Blue: transfers touching the account. Grey: 2-hop. Orange: evidence for the hovered sentence.</p>
        </section>
      </main>
      <aside className="case">
        <h2>Case write-up</h2>
        {!narrative && selected && <p className="placeholder">Investigating...</p>}
        {narrative && (
          <>
            <p className={`status ${narrative.status}`}>
              {narrative.status === "verified"
                ? `Verified against ledger (repair loops: ${Math.min(narrative.loops, 3)})`
                : "Needs manual review: verifier could not confirm every claim in 3 loops. Unverified claims withheld."}
            </p>
            <p className="meta">Pattern: <b>{narrative.pattern}</b> &middot; model risk: <b>{narrative.risk_score.toFixed(2)}</b></p>
            {narrative.claims.map((c) => (
              <p key={c.key} className="claim" onMouseEnter={() => setHighlight(new Set(c.transaction_ids))} onMouseLeave={() => setHighlight(new Set())}>
                {c.sentence}
                <small> [{c.transaction_ids.length} txn{c.transaction_ids.length === 1 ? "" : "s"}]</small>
                {c.indicator_ids.map((i) => <span key={i} className="chip">{i}</span>)}
              </p>
            ))}
            <div className="decision">
              <p>Casefile suggests: <b>{narrative.suggested_action}</b> (advisory only)</p>
              {decided ? <p className="done">Recorded: {decided}</p> : (
                <>
                  <button disabled={!awaiting} onClick={() => decide("escalate")}>Escalate</button>
                  <button disabled={!awaiting} onClick={() => decide("close")}>Close</button>
                  <button disabled={!awaiting} onClick={() => decide("more_info")}>Request info</button>
                </>
              )}
            </div>
          </>
        )}
      </aside>
    </div>
  );
}
