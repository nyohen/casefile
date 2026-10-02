import type { NodeState } from "./types";

// Fixed layout of the LangGraph nodes (mirrors src/casefile/agent.py).
const POS: Record<string, [number, number]> = {
  load_alert: [60, 50],
  investigator: [190, 50],
  typology_matcher: [320, 50],
  writer: [450, 50],
  verifier: [580, 50],
  analyst_decision: [710, 50],
  manual_review: [580, 140],
};
const LABEL: Record<string, string> = {
  load_alert: "Alert",
  investigator: "Investigator",
  typology_matcher: "Typology",
  writer: "Writer",
  verifier: "Verifier",
  analyst_decision: "Analyst",
  manual_review: "Manual review",
};
const EDGES: [string, string][] = [
  ["load_alert", "investigator"],
  ["investigator", "typology_matcher"],
  ["typology_matcher", "writer"],
  ["writer", "verifier"],
  ["verifier", "analyst_decision"],
  ["verifier", "manual_review"],
  ["manual_review", "analyst_decision"],
];

/** Endpoints of the line between two boxes (boxes are 90x48, centred on POS). */
function edgeLine(a: string, b: string): [number, number, number, number] {
  const [ax, ay] = POS[a], [bx, by] = POS[b];
  if (a === "verifier" && b === "manual_review") return [ax, ay + 24, bx, by - 24];
  if (a === "manual_review") return [ax + 30, ay - 24, bx - 20, by + 24];
  return [ax + 45, ay, bx - 45, by];
}

interface Props {
  states: Record<string, NodeState>;
  runs: Record<string, number>;
  loops: number;
}

/** Live execution graph. The curved arrow is the verifier -> investigator repair loop. */
export default function AgentGraph({ states, runs, loops }: Props) {
  const color = (s: NodeState) =>
    ({ idle: "#2a3342", active: "#f5a623", done: "#2e8b57", failed: "#c0392b" })[s];
  return (
    <svg viewBox="0 -28 780 218" className="agent-graph" role="img" aria-label="Agent execution graph">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0 0 L10 5 L0 10 z" fill="#6b7a90" />
        </marker>
      </defs>
      {EDGES.map(([a, b]) => {
        const [x1, y1, x2, y2] = edgeLine(a, b);
        return <line key={a + b} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#6b7a90" markerEnd="url(#arrow)" />;
      })}
      <path d="M 580 26 C 580 -6, 190 -6, 190 26" fill="none" stroke={loops > 0 ? "#f5a623" : "#6b7a90"}
        strokeDasharray="5 4" markerEnd="url(#arrow)" />
      <text x="385" y="-12" textAnchor="middle" className="loop-label">
        verifier fails &rarr; back to investigator (loops used: {Math.min(loops, 3)}/3)
      </text>
      {Object.entries(POS).map(([n, [x, y]]) => (
        <g key={n}>
          <rect x={x - 45} y={y - 24} width={90} height={48} rx={8} fill="#161c27" stroke={color(states[n] ?? "idle")} strokeWidth={states[n] === "active" ? 3 : 2} />
          <text x={x} y={y + 4} textAnchor="middle" className="node-label">{LABEL[n]}</text>
          {runs[n] > 1 && <text x={x + 38} y={y - 28} className="badge">x{runs[n]}</text>}
        </g>
      ))}
    </svg>
  );
}
