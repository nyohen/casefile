import type { Alert, Flow, Narrative, NodeEvent } from "./types";

async function getJson<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json() as Promise<T>;
}

export const fetchAlerts = () => getJson<Alert[]>("/api/alerts?limit=100");
export const fetchFlow = (id: number) => getJson<Flow>(`/api/alerts/${id}/flow`);

export interface RunHandlers {
  onStart: (threadId: string) => void;
  onNode: (e: NodeEvent) => void;
  onNarrative: (n: Narrative) => void;
  onAwaiting: () => void;
  onError: () => void;
}

/** Opens the SSE stream for one case run. Returns a function that closes it. */
export function runCase(alertId: number, delaySec: number, h: RunHandlers): () => void {
  const es = new EventSource(`/api/alerts/${alertId}/run?delay=${delaySec}`);
  const parse = <T,>(ev: Event) => JSON.parse((ev as MessageEvent).data) as T;
  es.addEventListener("start", (e) => h.onStart(parse<{ thread_id: string }>(e).thread_id));
  es.addEventListener("node", (e) => h.onNode(parse<NodeEvent>(e)));
  es.addEventListener("narrative", (e) => h.onNarrative(parse<Narrative>(e)));
  es.addEventListener("awaiting_decision", () => {
    h.onAwaiting();
    es.close(); // server closes the stream after this event; avoid EventSource auto-reconnect
  });
  es.onerror = () => {
    es.close();
    h.onError();
  };
  return () => es.close();
}

export async function postDecision(threadId: string, decision: string, note: string) {
  const r = await fetch(`/api/cases/${threadId}/decision`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ decision, note }),
  });
  if (!r.ok) throw new Error(`decision failed: ${r.status}`);
  return r.json();
}
