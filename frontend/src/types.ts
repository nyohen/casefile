// Shapes returned by the FastAPI backend (see src/casefile/api.py).

export interface Alert {
  id: number;
  account_id: string;
  rule: string;
  window_start: string;
  window_end: string;
  risk_score: number;
}

export interface FlowEdge {
  id: number;
  from: string;
  to: string;
  amount: number;
  ts: string;
  hop: 1 | 2;
}

export interface Flow {
  center: string;
  nodes: string[];
  edges: FlowEdge[];
}

export interface Claim {
  sentence: string;
  transaction_ids: number[];
  indicator_ids: string[];
  verified: boolean | null;
  key: string;
}

export interface Narrative {
  status: "verified" | "needs_manual_review";
  claims: Claim[];
  suggested_action: "escalate" | "close";
  loops: number;
  pattern: string;
  risk_score: number;
}

export interface NodeEvent {
  node: string;
  loops: number | null;
  n_errors: number;
  errors?: { code: string; detail: string; claim_key?: string }[];
}

export type NodeState = "idle" | "active" | "done" | "failed";
