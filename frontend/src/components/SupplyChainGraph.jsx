import { useMemo, useState } from "react";

export function SupplyChainGraph({ graph, onSelectVendor }) {
  const [hoverId, setHoverId] = useState(null);

  const layout = useMemo(() => {
    const nodes = graph?.nodes || [];
    const edges = graph?.edges || [];
    const companies = nodes.filter((n) => n.kind === "company").slice(0, 10);
    const inputs = nodes.filter((n) => n.kind === "input").slice(0, 10);
    const geos = nodes.filter((n) => n.kind === "geography").slice(0, 10);

    const colX = { company: 110, input: 390, geography: 670 };
    const height = Math.max(320, Math.max(companies.length, inputs.length, geos.length) * 38 + 44);
    const pos = {};

    const placeCol = (arr, x) => {
      const step = (height - 40) / Math.max(1, arr.length);
      arr.forEach((n, idx) => {
        pos[n.id] = { ...n, x, y: 28 + step * idx + step / 2 };
      });
    };

    placeCol(companies, colX.company);
    placeCol(inputs, colX.input);
    placeCol(geos, colX.geography);

    const visibleEdges = edges.filter((e) => pos[e.source] && pos[e.target]);
    return { pos, visibleEdges, height, companies, inputs, geos };
  }, [graph]);

  if (!layout.companies.length) {
    return <p className="muted small">No supply-chain graph edges available for this workspace.</p>;
  }

  return (
    <div className="graph-wrap">
      <div className="graph-legend">
        <span><i className="dot dot-co" />ERP Vendors ({layout.companies.length})</span>
        <span><i className="dot dot-in" />Shared Inputs ({layout.inputs.length})</span>
        <span><i className="dot dot-geo" />Geographies ({layout.geos.length})</span>
        <span className="muted tiny">Hover a node to trace multi-hop dependencies • Click a vendor to inspect</span>
      </div>
      <svg viewBox={`0 0 780 ${layout.height}`} className="graph-svg" role="img" aria-label="Supply chain dependency graph">
        <text x="110" y="16" textAnchor="middle" className="graph-col-title">ERP VENDORS</text>
        <text x="390" y="16" textAnchor="middle" className="graph-col-title">CRITICAL INPUTS</text>
        <text x="670" y="16" textAnchor="middle" className="graph-col-title">GEOGRAPHIES</text>

        {layout.visibleEdges.map((e, i) => {
          const a = layout.pos[e.source];
          const b = layout.pos[e.target];
          const active = hoverId && (e.source === hoverId || e.target === hoverId);
          const dimmed = hoverId && !active;
          return (
            <path
              key={`${e.source}-${e.target}-${i}`}
              d={`M ${a.x + 48} ${a.y} C ${(a.x + b.x) / 2} ${a.y}, ${(a.x + b.x) / 2} ${b.y}, ${b.x - 56} ${b.y}`}
              fill="none"
              stroke={active ? "#0f172a" : e.rel === "CONCENTRATED_IN" ? "#dc2626" : "#cbd5e1"}
              strokeWidth={active ? 2 : 1.15}
              strokeOpacity={dimmed ? 0.15 : active ? 0.95 : 0.7}
            />
          );
        })}

        {Object.values(layout.pos).map((n) => {
          const isCo = n.kind === "company";
          const isIn = n.kind === "input";
          const isActive = hoverId === n.id;
          const w = isCo ? 92 : 112;
          return (
            <g
              key={n.id}
              transform={`translate(${n.x - w / 2}, ${n.y - 12})`}
              className={isCo ? "graph-node is-clickable" : "graph-node"}
              onMouseEnter={() => setHoverId(n.id)}
              onMouseLeave={() => setHoverId(null)}
              onClick={() => isCo && onSelectVendor?.(n.label)}
            >
              <rect
                width={w}
                height={24}
                rx={5}
                fill={isCo ? "#0f172a" : isIn ? "#f1f5f9" : "#fef2f2"}
                stroke={isActive ? "#2563eb" : isCo ? "#0f172a" : isIn ? "#cbd5e1" : "#fecaca"}
                strokeWidth={isActive ? 1.8 : 1}
              />
              <text
                x={w / 2}
                y={15.5}
                textAnchor="middle"
                fontSize={10.5}
                fontWeight={isCo ? 700 : 500}
                fill={isCo ? "#ffffff" : isIn ? "#0f172a" : "#991b1b"}
              >
                {n.label.length > 15 ? `${n.label.slice(0, 14)}…` : n.label}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
