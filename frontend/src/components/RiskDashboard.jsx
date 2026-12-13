import { useMemo, useState } from "react";
import { SupplyChainGraph } from "./SupplyChainGraph";

const fmtUsd = (n) =>
  new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(Number(n || 0));

const fmtShortUsd = (n) => {
  const v = Number(n || 0);
  if (v >= 1e9) return `$${(v / 1e9).toFixed(1)}B`;
  if (v >= 1e6) return `$${(v / 1e6).toFixed(1)}M`;
  if (v >= 1e3) return `$${(v / 1e3).toFixed(0)}K`;
  return `$${v}`;
};

const tierClass = (tier) => {
  const t = (tier || "low").toLowerCase();
  if (t === "critical") return "badge badge-critical";
  if (t === "high") return "badge badge-high";
  if (t === "medium") return "badge badge-medium";
  return "badge badge-low";
};

const tierColor = (tier) => {
  const t = (tier || "low").toLowerCase();
  if (t === "critical") return "#b91c1c";
  if (t === "high") return "#ea580c";
  if (t === "medium") return "#0284c7";
  return "#15803d";
};

export function RiskDashboard({ data, loading, error, onRefresh, onSelectVendor, onDeepAsk }) {
  const [search, setSearch] = useState("");
  const [tierFilter, setTierFilter] = useState("ALL");
  const [sortBy, setSortBy] = useState("risk_score");
  const [hoveredTicker, setHoveredTicker] = useState(null);

  const vendors = data?.vendors || [];
  const kpis = data?.kpis || {};
  const sig = data?.signals || {};
  const tenant = data?.tenant || {};
  const geos = data?.geo_concentration || [];
  const cats = data?.category_breakdown || [];
  const macros = data?.macro_signals || [];
  const marketSignals = data?.market_signals || [];

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return vendors
      .filter((v) => {
        if (tierFilter !== "ALL" && v.risk_tier !== tierFilter) return false;
        if (!q) return true;
        return (
          (v.vendor_name || "").toLowerCase().includes(q) ||
          (v.ticker || "").toLowerCase().includes(q) ||
          (v.category || "").toLowerCase().includes(q)
        );
      })
      .sort((a, b) => {
        if (sortBy === "spend") return (b.total_spend_usd || 0) - (a.total_spend_usd || 0);
        if (sortBy === "lead") return (b.lead_time_days || 0) - (a.lead_time_days || 0);
        return (b.risk_score || 0) - (a.risk_score || 0) || (b.total_spend_usd || 0) - (a.total_spend_usd || 0);
      });
  }, [vendors, search, tierFilter, sortBy]);

  const maxSpend = Math.max(1, ...vendors.map((v) => v.total_spend_usd || 0));
  const maxCatSpend = Math.max(1, ...cats.map((c) => c.spend_usd || 0));

  if (loading && !data) {
    return <div className="corp-empty">Loading procurement &amp; risk intelligence...</div>;
  }

  if (error && !data) {
    return (
      <div className="error-box" role="alert">
        <p>{error}</p>
        <button type="button" className="btn-secondary" onClick={onRefresh}>Retry</button>
      </div>
    );
  }

  return (
    <div className="corp-stack">
      <header className="corp-header">
        <div>
          <div className="corp-eyebrow">
            {tenant.company_name || "Workspace"} • {tenant.industry || "Enterprise"} • {tenant.erp_system || "ERP"}
          </div>
          <h1 className="corp-title">Procurement Risk &amp; Exposure Ledger</h1>
        </div>
        <button type="button" className="btn-secondary" onClick={onRefresh} disabled={loading}>
          {loading ? "Refreshing..." : "Refresh Data"}
        </button>
      </header>

      {/* Computed Quantitative Signal Strip (compact, single hairline bar — not card slop) */}
      <section className="signal-bar" aria-label="Quantitative procurement signals">
        <div className="signal-cell">
          <span className="signal-k">Total Spend</span>
          <strong className="signal-v">{fmtUsd(kpis.total_spend_usd)}</strong>
          <span className="signal-sub">{kpis.active_pos || 0} POs / {kpis.total_vendors || 0} vendors</span>
        </div>
        <div className="signal-cell">
          <span className="signal-k">Spend at High/Critical Risk</span>
          <strong className="signal-v" style={{ color: "var(--danger)" }}>{fmtUsd(kpis.spend_at_risk_usd)}</strong>
          <span className="signal-sub">{kpis.spend_at_risk_pct || 0}% of total spend</span>
        </div>
        <div className="signal-cell">
          <span className="signal-k">Concentration (HHI)</span>
          <strong className="signal-v">{sig.hhi_index ?? 0}</strong>
          <span className="signal-sub">{sig.hhi_label || "—"} supplier mix</span>
        </div>
        <div className="signal-cell">
          <span className="signal-k">Spend-Weighted Lead Time</span>
          <strong className="signal-v">{sig.spend_weighted_lead_days ?? 0}d</strong>
          <span className="signal-sub">
            Bottleneck: {sig.bottleneck_vendor?.ticker || "—"} ({sig.bottleneck_vendor?.lead_time_days || 0}d)
          </span>
        </div>
        <div className="signal-cell">
          <span className="signal-k">Top Geo Exposure</span>
          <strong className="signal-v">{sig.top_geo_exposure?.geography || "—"}</strong>
          <span className="signal-sub">
            {sig.top_geo_exposure ? `${fmtShortUsd(sig.top_geo_exposure.spend_usd)} (${sig.top_geo_exposure.vendor_count} vendors)` : "No geo data"}
          </span>
        </div>
      </section>

      {/* Real Analytical Charts: Spend vs Risk Scatter + Category Risk Breakdown */}
      <div className="two-col">
        <section className="panel">
          <div className="panel-head" style={{ marginBottom: 8 }}>
            <div>
              <h2 className="panel-title">Spend vs. Risk Matrix</h2>
              <p className="muted small">Top-right quadrant = high dollar spend + high 10-K/supply risk. Click any bubble.</p>
            </div>
          </div>
          <svg viewBox="0 0 460 250" className="chart-svg" role="img" aria-label="Spend vs Risk scatter plot">
            {/* Quadrant shading */}
            <rect x="245" y="16" width="195" height="98" fill="#fef2f2" opacity="0.65" />
            <line x1="50" y1="212" x2="440" y2="212" stroke="#cbd5e1" />
            <line x1="50" y1="16" x2="50" y2="212" stroke="#cbd5e1" />
            <line x1="245" y1="16" x2="245" y2="212" stroke="#e2e8f0" strokeDasharray="3 3" />
            <line x1="50" y1="114" x2="440" y2="114" stroke="#e2e8f0" strokeDasharray="3 3" />
            <text x="436" y="28" textAnchor="end" fontSize="9.5" fill="#b91c1c" fontWeight="600">HIGH RISK / HIGH SPEND</text>
            <text x="245" y="236" textAnchor="middle" fontSize="10" fill="#64748b">Risk Score (0 → 100)</text>
            <text x="14" y="114" textAnchor="middle" fontSize="10" fill="#64748b" transform="rotate(-90 14 114)">Spend ($)</text>
            {[0, 25, 50, 75, 100].map((tick) => (
              <text key={tick} x={50 + (tick / 100) * 390} y={225} textAnchor="middle" fontSize="9" fill="#94a3b8">
                {tick}
              </text>
            ))}
            <text x="45" y="22" textAnchor="end" fontSize="9" fill="#94a3b8">{fmtShortUsd(maxSpend)}</text>
            <text x="45" y="212" textAnchor="end" fontSize="9" fill="#94a3b8">$0</text>

            {vendors.map((v) => {
              const cx = 50 + ((v.risk_score || 0) / 100) * 380;
              const cy = 204 - ((v.total_spend_usd || 0) / maxSpend) * 180;
              const r = Math.max(6, Math.min(16, 5 + (v.po_count || 1) * 1.5));
              const isHover = hoveredTicker === v.ticker;
              return (
                <g
                  key={v.vendor_id}
                  style={{ cursor: "pointer" }}
                  onMouseEnter={() => setHoveredTicker(v.ticker)}
                  onMouseLeave={() => setHoveredTicker(null)}
                  onClick={() => onSelectVendor(v.ticker)}
                >
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isHover ? r + 2 : r}
                    fill={tierColor(v.risk_tier)}
                    fillOpacity={0.78}
                    stroke={isHover ? "#0f172a" : "#ffffff"}
                    strokeWidth={1.5}
                  />
                  <text x={cx} y={cy - r - 3} textAnchor="middle" fontSize="9.5" fontWeight="600" fill="#0f172a">
                    {v.ticker}
                  </text>
                </g>
              );
            })}
          </svg>
        </section>

        <section className="panel">
          <h2 className="panel-title">Category Spend vs. Risk-Weighted Exposure</h2>
          <p className="muted small">Dark bar = total spend; red overlay = risk-weighted exposure.</p>
          <div className="bar-list">
            {cats.map((c) => {
              const wTotal = Math.max(2, (c.spend_usd / maxCatSpend) * 100);
              const wRisk = Math.max(1, (c.risk_weighted_spend / maxCatSpend) * 100);
              return (
                <div key={c.category} className="bar-row">
                  <div className="bar-meta">
                    <span><strong>{c.category}</strong> ({c.vendor_count})</span>
                    <span className="mono-num">{fmtShortUsd(c.spend_usd)}</span>
                  </div>
                  <div className="bar-track">
                    <div className="bar-fill-total" style={{ width: `${wTotal}%` }} />
                    <div className="bar-fill-risk" style={{ width: `${wRisk}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      </div>

      {/* Multi-Hop Neo4j Supply Chain & Geo Dependency Graph */}
      <section className="panel">
        <div className="panel-head" style={{ marginBottom: 6 }}>
          <div>
            <h2 className="panel-title">Multi-Hop Supply Chain &amp; Geography Graph</h2>
            <p className="muted small">
              Live Neo4j graph linking your ERP vendors → shared critical inputs → geographic chokepoints.
            </p>
          </div>
        </div>
        <SupplyChainGraph graph={data?.supply_graph} onSelectVendor={onSelectVendor} />
      </section>

      {/* Vendor Matrix Table */}
      <section className="panel">
        <div className="panel-head">
          <div>
            <h2 className="panel-title">Vendor Risk &amp; Spend Ledger</h2>
            <p className="muted small">Click any row to inspect 10-K risks, supply hops, POs, and alternates.</p>
          </div>
          <div className="toolbar">
            <input
              type="search"
              className="input-sm"
              placeholder="Filter vendor or ticker..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <select className="select-sm" value={tierFilter} onChange={(e) => setTierFilter(e.target.value)}>
              <option value="ALL">All Tiers</option>
              <option value="Critical">Critical</option>
              <option value="High">High</option>
              <option value="Medium">Medium</option>
              <option value="Low">Low</option>
            </select>
            <select className="select-sm" value={sortBy} onChange={(e) => setSortBy(e.target.value)}>
              <option value="risk_score">Sort: Risk Score</option>
              <option value="spend">Sort: Spend ($)</option>
              <option value="lead">Sort: Lead Time</option>
            </select>
          </div>
        </div>

        <div className="table-wrap">
          <table className="corp-table">
            <thead>
              <tr>
                <th>Vendor</th>
                <th>Category</th>
                <th className="num">Spend ($)</th>
                <th className="num">Lead</th>
                <th className="num">10-K Risks</th>
                <th className="num">Inputs</th>
                <th className="num">Signals</th>
                <th>Risk Score</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((v) => (
                <tr key={v.vendor_id} className="row-click" onClick={() => onSelectVendor(v.ticker)}>
                  <td>
                    <div className="vendor-cell">
                      <span className="ticker-pill">{v.ticker || "—"}</span>
                      <div>
                        <div className="vendor-name">{v.vendor_name}</div>
                        <div className="muted tiny">{v.payment_terms} • {v.po_count} POs</div>
                      </div>
                    </div>
                  </td>
                  <td>{v.category}</td>
                  <td className="num mono-num">{fmtUsd(v.total_spend_usd)}</td>
                  <td className="num mono-num">{v.lead_time_days}d</td>
                  <td className="num mono-num">{v.risk_count} ({v.high_risk_count} high)</td>
                  <td className="num mono-num">{v.input_count}</td>
                  <td className="num mono-num">{v.market_signal_count} mkt / {v.insider_count} ins</td>
                  <td>
                    <div className="risk-cell">
                      <span className={tierClass(v.risk_tier)}>{v.risk_tier}</span>
                      <span className="mono-num small">{v.risk_score}</span>
                    </div>
                  </td>
                  <td onClick={(e) => e.stopPropagation()}>
                    <div className="action-row">
                      <button type="button" className="btn-xs" onClick={() => onSelectVendor(v.ticker)}>Inspect</button>
                      <button
                        type="button"
                        className="btn-xs btn-xs-ghost"
                        onClick={() =>
                          onDeepAsk(
                            `What are the key supply chain, geographic, and regulatory risks for ${v.vendor_name} (${v.ticker}) and how should procurement mitigate exposure?`
                          )
                        }
                      >
                        AI Ask
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Macro & Market Signals */}
      <div className="two-col">
        <section className="panel">
          <h2 className="panel-title">Macro Signals Affecting Active Vendors</h2>
          <div className="list-stack">
            {macros.slice(0, 6).map((m, i) => (
              <div key={i} className="geo-row">
                <div>
                  <strong>{m.indicator}</strong>
                  <div className="muted tiny">
                    Direction: {m.direction || "—"} • Exposed: {(m.affected_tickers || []).join(", ") || "—"}
                  </div>
                </div>
                <span className={tierClass(m.magnitude)}>{m.magnitude || "medium"}</span>
              </div>
            ))}
            {macros.length === 0 && <p className="muted small">No macro signals linked to current vendors.</p>}
          </div>
        </section>

        <section className="panel">
          <h2 className="panel-title">Market &amp; Volatility Signals</h2>
          <div className="list-stack">
            {marketSignals.slice(0, 6).map((ms, i) => (
              <div key={i} className="geo-row">
                <div>
                  <span className="ticker-pill">{ms.ticker}</span>{" "}
                  <strong>{ms.signal_type || "Signal"}</strong>
                  <div className="muted tiny">Direction: {ms.direction || "—"} • {ms.date || ""}</div>
                </div>
                <span className={tierClass(ms.magnitude)}>{ms.magnitude || "medium"}</span>
              </div>
            ))}
            {marketSignals.length === 0 && <p className="muted small">No market signals for current vendors.</p>}
          </div>
        </section>
      </div>
    </div>
  );
}
