import { useCallback, useEffect, useState } from "react";
import { getDashboardOverview, getStoredTenant, setStoredTenant, submitQuery } from "./api";
import { useElapsed, useHistory, useQueryResult, useRouteId } from "./hooks";
import { AnswerView } from "./components/AnswerView";
import { History } from "./components/History";
import { RiskDashboard } from "./components/RiskDashboard";
import { VendorPanel } from "./components/VendorPanel";
import { AlertsFeed } from "./components/AlertsFeed";
import { PurchaseOrdersView } from "./components/PurchaseOrdersView";
import { WorkspaceLoginModal } from "./components/WorkspaceLoginModal";

const NAV_TABS = [
  ["radar", "Risk Radar"],
  ["alerts", "Early Warnings"],
  ["erp", "ERP & PO Sync"],
  ["research", "AI Deep Research"],
];

const EXAMPLES = [
  "How exposed is Amazon to rising fuel and logistics costs, and has it disclosed any mitigation strategy?",
  "Which companies disclose significant supply-chain exposure to China?",
  "How would a lithium supply disruption cascade through battery suppliers to automakers?",
];

export default function App() {
  const [id, go] = useRouteId();
  const [activeTab, setActiveTab] = useState(() => (id ? "research" : "radar"));
  const [selectedTicker, setSelectedTicker] = useState(null);
  const [authOpen, setAuthOpen] = useState(false);
  const [tenant, setTenant] = useState(() => getStoredTenant());

  const [overview, setOverview] = useState(null);
  const [ovLoading, setOvLoading] = useState(true);
  const [ovError, setOvError] = useState(null);

  const history = useHistory();
  const state = useQueryResult(id, history.refresh);
  const [text, setText] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [formError, setFormError] = useState(null);

  // Enforce clean white corporate theme
  useEffect(() => {
    document.documentElement.dataset.theme = "mono";
  }, []);

  const loadOverview = useCallback(() => {
    setOvLoading(true);
    setOvError(null);
    getDashboardOverview()
      .then((res) => {
        setOverview(res);
        if (res?.tenant) {
          setTenant(res.tenant);
        }
      })
      .catch((err) => setOvError(err?.message || "Could not load corporate dashboard."))
      .finally(() => setOvLoading(false));
  }, []);

  useEffect(() => {
    loadOverview();
  }, [loadOverview]);

  useEffect(() => {
    if (id) setActiveTab("research");
  }, [id]);

  const working = state.result?.status === "pending" || state.result?.status === "running";
  const elapsed = useElapsed(!!working);
  const tooShort = text.trim().length < 5;

  async function send() {
    if (tooShort || submitting) return;
    setSubmitting(true);
    setFormError(null);
    try {
      const { query_id } = await submitQuery(text.trim());
      go(query_id);
      setText("");
      history.refresh();
    } catch (err) {
      setFormError(err instanceof Error ? err.message : "Couldn't send the question.");
    } finally {
      setSubmitting(false);
    }
  }

  function onSubmit(e) {
    e.preventDefault();
    send();
  }

  function handleDeepAsk(promptText) {
    setSelectedTicker(null);
    setText(promptText);
    go(null);
    setActiveTab("research");
  }

  function handleCompanyLoggedIn(newTenant) {
    setStoredTenant(newTenant);
    setTenant(newTenant);
    setSelectedTicker(null);
    loadOverview();
  }

  function handleCompanyLogout() {
    setStoredTenant(null);
    setTenant(null);
    setSelectedTicker(null);
    loadOverview();
  }

  const activeCompanyName = overview?.tenant?.company_name || tenant?.company_name || "Meridian Global Enterprise";
  const activeErp = overview?.tenant?.erp_system || tenant?.erp_system || "ERP";

  return (
    <div className="corp-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="topbar-left">
            <a
              className="brand-mark"
              href="#/"
              onClick={(e) => {
                e.preventDefault();
                go(null);
                setActiveTab("radar");
              }}
            >
              Fintel
            </a>
            <span className="company-pill" title="Active Company Workspace">
              <span className="company-dot" />
              <strong>{activeCompanyName}</strong>
              <span className="company-erp">{activeErp}</span>
            </span>
          </div>

          <nav className="topnav" aria-label="Workspace views">
            {NAV_TABS.map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={activeTab === key ? "topnav-btn is-on" : "topnav-btn"}
                onClick={() => {
                  setActiveTab(key);
                  if (key !== "research") go(null);
                }}
              >
                {label}
              </button>
            ))}
          </nav>

          <div className="topbar-right">
            <button type="button" className="btn-login" onClick={() => setAuthOpen(true)}>
              {tenant && !tenant.is_default ? "Switch Company" : "Company Login"}
            </button>
          </div>
        </div>
      </header>

      <main className="centered-main">
        {activeTab === "radar" && (
          <RiskDashboard
            data={overview}
            loading={ovLoading}
            error={ovError}
            onRefresh={loadOverview}
            onSelectVendor={setSelectedTicker}
            onDeepAsk={handleDeepAsk}
          />
        )}

        {activeTab === "alerts" && (
          <AlertsFeed
            key={tenant?.tenant_id || "default"}
            onSelectVendor={setSelectedTicker}
          />
        )}

        {activeTab === "erp" && (
          <PurchaseOrdersView
            key={tenant?.tenant_id || "default"}
            onUploaded={loadOverview}
            onSelectVendor={setSelectedTicker}
          />
        )}

        {activeTab === "research" && (
          <div className="research-grid">
            <div className="research-main">
              <form className="ask panel" onSubmit={onSubmit}>
                <label htmlFor="q" className="ask-label">
                  AI Deep Research (runs multi-agent synthesis on demand)
                </label>
                <textarea
                  id="q"
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                      e.preventDefault();
                      send();
                    }
                  }}
                  rows={3}
                  maxLength={1000}
                  placeholder="e.g. How exposed is Nvidia to Taiwan manufacturing risk?"
                />
                <div className="ask-row">
                  <span className="hint">Ctrl + Enter to send</span>
                  <button type="submit" className="btn-primary-sm" disabled={tooShort || submitting}>
                    {submitting ? "Sending…" : "Ask"}
                  </button>
                </div>
                {formError && (
                  <p className="notice notice-error" role="alert">
                    {formError}
                  </p>
                )}
              </form>

              {!id && (
                <section className="hero panel">
                  <h2>Ask a question. See the passage that backs the answer.</h2>
                  <p className="muted">
                    Fintel searches SEC filings and a graph of how companies, risks and suppliers connect, then shows the
                    exact text behind every claim.
                  </p>
                  <ul className="starters">
                    {EXAMPLES.map((ex) => (
                      <li key={ex}>
                        <button type="button" className="starter" onClick={() => setText(ex)}>
                          <span>{ex}</span>
                          <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">
                            <path d="M3 8h9M8.5 4l4 4-4 4" fill="none" stroke="currentColor" strokeWidth="1.5" />
                          </svg>
                        </button>
                      </li>
                    ))}
                  </ul>
                </section>
              )}

              {id && state.notFound && (
                <p className="notice notice-error">That question doesn't exist. It may have been removed.</p>
              )}
              {id && state.loading && !state.result && <p className="muted">Loading…</p>}
              {id && state.error && (
                <p className="notice notice-error" role="alert">
                  {state.error}
                </p>
              )}
              {state.result && <AnswerView result={state.result} elapsed={elapsed} onFollowUp={(q) => setText(q)} />}
            </div>

            <aside className="panel research-history" aria-label="Past questions">
              <div className="rail-label" style={{ margin: "0 0 10px" }}>Past Investigations</div>
              <History items={history.items} error={history.error} activeId={id} onPick={go} />
            </aside>
          </div>
        )}
      </main>

      <VendorPanel
        ticker={selectedTicker}
        onClose={() => setSelectedTicker(null)}
        onSelectVendor={setSelectedTicker}
        onDeepAsk={handleDeepAsk}
      />

      <WorkspaceLoginModal
        open={authOpen}
        activeTenant={tenant}
        onClose={() => setAuthOpen(false)}
        onLoggedIn={handleCompanyLoggedIn}
        onLogout={handleCompanyLogout}
      />
    </div>
  );
}
