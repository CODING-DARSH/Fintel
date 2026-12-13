import { useEffect, useState } from "react";
import { getDashboardAlerts } from "../api";

const fmtUsd = (n) =>
  new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(Number(n || 0));

export function AlertsFeed({ onSelectVendor }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [tickerFilter, setTickerFilter] = useState("ALL");

  const load = () => {
    setLoading(true);
    setError(null);
    getDashboardAlerts(40)
      .then(setData)
      .catch((e) => setError(e?.message || "Failed to load alerts."))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load();
  }, []);

  const tickers = data?.tickers_monitored || [];
  const news = (data?.news_alerts || []).filter((n) => tickerFilter === "ALL" || n.ticker === tickerFilter);
  const insiders = (data?.insider_alerts || []).filter((i) => tickerFilter === "ALL" || i.ticker === tickerFilter);

  return (
    <div className="corp-stack">
      <header className="corp-header">
        <div>
          <div className="corp-eyebrow">
            {data?.tenant?.company_name || "Workspace"} • Scoped to Active Vendors
          </div>
          <h1 className="corp-title">Vendor Alerts &amp; Insider Activity</h1>
        </div>
        <div className="toolbar">
          <select
            className="select-sm"
            value={tickerFilter}
            onChange={(e) => setTickerFilter(e.target.value)}
            aria-label="Filter alerts by vendor ticker"
          >
            <option value="ALL">All Monitored Vendors ({tickers.length})</option>
            {tickers.map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
          <button type="button" className="btn-secondary" onClick={load} disabled={loading}>
            Refresh
          </button>
        </div>
      </header>

      {error && <div className="error-box">{error}</div>}
      {loading && !data && <div className="corp-empty">Loading alerts...</div>}

      {data && (
        <div className="two-col">
          <section className="panel">
            <h2 className="panel-title">Supplier News ({news.length})</h2>
            <div className="list-stack">
              {news.map((n, i) => (
                <div key={i} className="detail-card">
                  <div className="detail-meta">
                    <button type="button" className="ticker-pill btn-link" onClick={() => onSelectVendor(n.ticker)}>
                      {n.ticker}
                    </button>
                    <span className="geo-pill">{n.urgency || "update"}</span>
                    <span className="muted tiny">{n.published_date}</span>
                  </div>
                  <p className="detail-text">
                    <strong>{n.title}</strong>
                  </p>
                  {n.summary && <p className="muted small">{n.summary}</p>}
                  {n.url && (
                    <a href={n.url} target="_blank" rel="noreferrer" className="small">
                      Source →
                    </a>
                  )}
                </div>
              ))}
              {news.length === 0 && <p className="muted small">No news alerts for selected filter.</p>}
            </div>
          </section>

          <section className="panel">
            <h2 className="panel-title">Executive Insider Trades ({insiders.length})</h2>
            <div className="list-stack">
              {insiders.map((it, i) => (
                <div key={i} className="detail-card">
                  <div className="detail-meta">
                    <button type="button" className="ticker-pill btn-link" onClick={() => onSelectVendor(it.ticker)}>
                      {it.ticker}
                    </button>
                    <span className="badge badge-medium">{it.tx_type || "Filing"}</span>
                    <span className="muted tiny">{it.trade_date}</span>
                  </div>
                  <p className="detail-text">
                    <strong>{it.insider}</strong> ({it.title || "Executive"})
                  </p>
                  <p className="muted small">Value: {it.value_usd ? fmtUsd(it.value_usd) : "Undisclosed"}</p>
                </div>
              ))}
              {insiders.length === 0 && <p className="muted small">No insider trades recorded.</p>}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
