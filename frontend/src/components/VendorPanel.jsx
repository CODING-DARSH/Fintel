import { useEffect, useState } from "react";
import { getVendorDetail } from "../api";

const fmtUsd = (n) =>
  new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(Number(n || 0));

export function VendorPanel({ ticker, onClose, onSelectVendor, onDeepAsk }) {
  const [detail, setDetail] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [tab, setTab] = useState("risks");

  useEffect(() => {
    if (!ticker) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    getVendorDetail(ticker)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch((err) => {
        if (!cancelled) setError(err?.message || "Failed to load vendor intelligence.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [ticker]);

  if (!ticker) return null;

  const vendor = detail?.vendor;
  const risks = detail?.risks || [];
  const supply = detail?.supply_chain || [];
  const pos = detail?.purchase_orders || [];
  const comps = detail?.competitors || [];
  const news = detail?.news || [];
  const insiders = detail?.insider_trades || [];
  const geos = detail?.geographies || [];

  return (
    <div className="drawer-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label={`${ticker} details`}>
      <div className="drawer" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-head">
          <div>
            <div className="pill-row">
              <span className="ticker-pill">{ticker}</span>
              {vendor && <span className="geo-pill">{vendor.category}</span>}
              {vendor && <span className="geo-pill">{vendor.payment_terms}</span>}
            </div>
            <h2 className="drawer-title">{vendor?.vendor_name || ticker}</h2>
            {vendor && (
              <p className="muted small">
                Total Spend: <strong>{fmtUsd(vendor.total_spend_usd)}</strong> • {vendor.po_count} POs • Lead Time:{" "}
                {vendor.lead_time_days}d
              </p>
            )}
          </div>
          <div className="action-row">
            <button
              type="button"
              className="btn-primary-sm"
              onClick={() =>
                onDeepAsk(
                  `Analyze ${vendor?.vendor_name || ticker} (${ticker}) supply chain dependencies, geographic concentration, and risk mitigation options.`
                )
              }
            >
              AI Deep Investigate
            </button>
            <button type="button" className="btn-secondary" onClick={onClose}>
              Close
            </button>
          </div>
        </div>

        {loading && <div className="corp-empty">Loading vendor intelligence...</div>}
        {error && <div className="error-box">{error}</div>}

        {!loading && !error && detail && (
          <>
            <div className="subtabs" role="tablist">
              {[
                ["risks", `10-K Risks (${risks.length})`],
                ["supply", `Supply & Geo (${supply.length + geos.length})`],
                ["pos", `POs (${pos.length})`],
                ["alternates", `Alternates (${comps.length})`],
                ["signals", `News & Insiders (${news.length + insiders.length})`],
              ].map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  role="tab"
                  aria-selected={tab === key}
                  className={tab === key ? "subtab is-active" : "subtab"}
                  onClick={() => setTab(key)}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="drawer-body">
              {tab === "risks" && (
                <div className="list-stack">
                  {risks.map((r, i) => (
                    <div key={i} className="detail-card">
                      <div className="detail-meta">
                        <span className="geo-pill">{r.category || "Risk"}</span>
                        {r.severity && <span className="badge badge-high">{r.severity}</span>}
                        {r.filing_date && <span className="muted tiny">Filing: {r.filing_date}</span>}
                      </div>
                      <p className="detail-text">{r.description}</p>
                    </div>
                  ))}
                  {risks.length === 0 && <p className="muted">No extracted 10-K risks for {ticker}.</p>}
                </div>
              )}

              {tab === "supply" && (
                <div className="list-stack">
                  {geos.length > 0 && (
                    <div className="detail-card">
                      <strong>Geographic Footprint</strong>
                      <div className="pill-row" style={{ marginTop: 8 }}>
                        {geos.map((g, i) => (
                          <span key={i} className="geo-pill">
                            {g.geography} {g.concentration_type ? `(${g.concentration_type})` : ""}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                  {supply.map((s, i) => (
                    <div key={i} className="detail-card">
                      <div className="detail-meta">
                        <span className="geo-pill">Hop {s.hop_distance || 1}</span>
                        <span className="muted tiny">{s.relationship_chain?.join(" → ") || "DEPENDS_ON"}</span>
                      </div>
                      <p className="detail-text">
                        <strong>{s.entity_name || s.input_name || s.target}</strong>{" "}
                        {s.geography ? `• Sourced from ${s.geography}` : ""}
                      </p>
                    </div>
                  ))}
                  {supply.length === 0 && geos.length === 0 && (
                    <p className="muted">No supply-chain edges extracted for {ticker}.</p>
                  )}
                </div>
              )}

              {tab === "pos" && (
                <div className="table-wrap">
                  <table className="corp-table">
                    <thead>
                      <tr>
                        <th>PO Number</th>
                        <th>Description</th>
                        <th>Order Date</th>
                        <th className="num">Amount ($)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {pos.map((p) => (
                        <tr key={p.po_number}>
                          <td className="mono-num">{p.po_number}</td>
                          <td>{p.item_description}</td>
                          <td className="mono-num">{p.order_date || "—"}</td>
                          <td className="num mono-num">{fmtUsd(p.spend_usd)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {pos.length === 0 && <p className="muted">No purchase orders linked to {ticker}.</p>}
                </div>
              )}

              {tab === "alternates" && (
                <div className="list-stack">
                  {comps.map((c, i) => (
                    <div key={i} className="geo-row">
                      <div>
                        <span className="ticker-pill">{c.ticker}</span>{" "}
                        <strong>{c.name || c.ticker}</strong>
                        <div className="muted tiny">{c.segment || "Competitor in 10-K filings"}</div>
                      </div>
                      {/^[A-Z]{1,5}$/.test(c.ticker || "") && (
                        <button type="button" className="btn-xs" onClick={() => onSelectVendor(c.ticker)}>
                          Inspect {c.ticker}
                        </button>
                      )}
                    </div>
                  ))}
                  {comps.length === 0 && <p className="muted">No competitor alternatives found in graph.</p>}
                </div>
              )}

              {tab === "signals" && (
                <div className="list-stack">
                  {news.map((n, i) => (
                    <div key={`n-${i}`} className="detail-card">
                      <div className="detail-meta">
                        <span className="geo-pill">{n.urgency || "news"}</span>
                        {n.sentiment && <span className="muted tiny">Sentiment: {n.sentiment}</span>}
                        {n.published_date && <span className="muted tiny">{n.published_date}</span>}
                      </div>
                      <p className="detail-text">
                        <strong>{n.title}</strong>
                      </p>
                      {n.summary && <p className="muted small">{n.summary}</p>}
                      {n.url && (
                        <a href={n.url} target="_blank" rel="noreferrer" className="small">
                          Read source →
                        </a>
                      )}
                    </div>
                  ))}
                  {insiders.map((it, i) => (
                    <div key={`it-${i}`} className="detail-card">
                      <div className="detail-meta">
                        <span className="badge badge-medium">{it.tx_type || "Insider"}</span>
                        <span className="muted tiny">{it.trade_date}</span>
                      </div>
                      <p className="detail-text">
                        {it.insider} ({it.title || "Executive"}) — {it.value_usd ? fmtUsd(it.value_usd) : "Undisclosed"}
                      </p>
                    </div>
                  ))}
                  {news.length === 0 && insiders.length === 0 && (
                    <p className="muted">No recent news or insider trades for {ticker}.</p>
                  )}
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
