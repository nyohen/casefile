import { useMemo } from "react";
import type { Flow } from "./types";

interface Props {
  flow: Flow | null;
  highlight: Set<number>;
}

const W = 560, H = 420, CX = W / 2, CY = H / 2;

/** Money-flow graph: accounts are nodes, transfers are edges. Edges whose transaction ID is in
 *  `highlight` (the sentence being hovered) are drawn bold; the rest fade back. */
export default function FlowGraph({ flow, highlight }: Props) {
  const layout = useMemo(() => {
    const pos = new Map<string, [number, number]>();
    if (!flow) return pos;
    pos.set(flow.center, [CX, CY]);
    const hop1 = new Set<string>();
    flow.edges.filter((e) => e.hop === 1).forEach((e) => {
      hop1.add(e.from === flow.center ? e.to : e.from);
    });
    const ring1 = [...hop1].sort();
    ring1.forEach((n, i) => {
      const a = (2 * Math.PI * i) / ring1.length - Math.PI / 2;
      pos.set(n, [CX + 120 * Math.cos(a), CY + 120 * Math.sin(a)]);
    });
    // 2-hop-only accounts sit on an outer ring, angled next to the hop-1 account they touch
    flow.nodes.filter((n) => !pos.has(n)).forEach((n, i) => {
      const nb = flow.edges.find((e) => (e.from === n && pos.has(e.to)) || (e.to === n && pos.has(e.from)));
      const anchor = nb ? pos.get(nb.from === n ? nb.to : nb.from)! : [CX, CY];
      const a = Math.atan2(anchor[1] - CY, anchor[0] - CX) + ((i % 5) - 2) * 0.08;
      pos.set(n, [CX + 190 * Math.cos(a), CY + 190 * Math.sin(a)]);
    });
    return pos;
  }, [flow]);

  if (!flow) return <div className="placeholder">Select an alert to see its money flow.</div>;
  const any = highlight.size > 0;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="flow-graph" role="img" aria-label="Money-flow graph">
      <defs>
        <marker id="in" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">
          <path d="M0 0 L10 5 L0 10 z" fill="#5aa9e6" />
        </marker>
        <marker id="hl" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto">
          <path d="M0 0 L10 5 L0 10 z" fill="#f5a623" />
        </marker>
      </defs>
      {flow.edges.map((e) => {
        const a = layout.get(e.from), b = layout.get(e.to);
        if (!a || !b) return null;
        const on = highlight.has(e.id);
        return (
          <line key={e.id} x1={a[0]} y1={a[1]} x2={b[0]} y2={b[1]}
            stroke={on ? "#f5a623" : e.hop === 1 ? "#5aa9e6" : "#3b4a5f"}
            strokeWidth={on ? 3 : Math.min(2.5, 0.6 + Math.log10(Math.max(e.amount, 10)) / 3)}
            opacity={any && !on ? 0.1 : e.hop === 1 ? 0.8 : 0.45}
            markerEnd={on ? "url(#hl)" : e.hop === 1 ? "url(#in)" : undefined}>
            <title>{`#${e.id} ${e.from} -> ${e.to}  $${e.amount.toLocaleString()}  ${e.ts}`}</title>
          </line>
        );
      })}
      {flow.nodes.map((n) => {
        const p = layout.get(n);
        if (!p) return null;
        const center = n === flow.center;
        return (
          <g key={n}>
            <circle cx={p[0]} cy={p[1]} r={center ? 11 : 5} fill={center ? "#f5a623" : "#8aa0bd"} />
            {center && <text x={p[0]} y={p[1] - 16} textAnchor="middle" className="node-label">{n}</text>}
          </g>
        );
      })}
    </svg>
  );
}
