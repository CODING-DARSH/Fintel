import { useState } from "react";
import { loginCompany } from "../api";

const DEMO_ACCOUNTS = [
  {
    name: "Meridian Global Enterprise",
    erp: "SAP S/4HANA",
    email: "demo@meridian.corp",
    pass: "meridian2026",
  },
  {
    name: "Nexus AI & Cloud Corp",
    erp: "SAP S/4HANA",
    email: "ops@nexusai.io",
    pass: "nexus2026",
  },
  {
    name: "Vanguard Retail & Mobility",
    erp: "Odoo 17",
    email: "procurement@vanguardmfg.com",
    pass: "vanguard2026",
  },
];

export function WorkspaceLoginModal({ open, activeTenant, onClose, onLoggedIn, onLogout }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  if (!open) return null;

  async function doLogin(e) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await loginCompany(email, password);
      onLoggedIn(res.tenant);
      onClose();
    } catch (err) {
      setError(err?.message || "Invalid credentials.");
    } finally {
      setLoading(false);
    }
  }

  async function quickLogin(acc) {
    setEmail(acc.email);
    setPassword(acc.pass);
    setLoading(true);
    setError(null);
    try {
      const res = await loginCompany(acc.email, acc.pass);
      onLoggedIn(res.tenant);
      onClose();
    } catch (err) {
      setError(err?.message || "Login failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label="Workspace Sign In">
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div>
            <div className="corp-eyebrow">Isolated Company Workspace</div>
            <h2 className="modal-title">Organization Sign In</h2>
            <p className="muted small">
              Authenticate to load your organization&apos;s ERP purchase orders, vendors, and risk alerts.
            </p>
          </div>
          <button type="button" className="btn-secondary" onClick={onClose}>
            Close
          </button>
        </div>

        <form onSubmit={doLogin} className="corp-form">
          <label className="field-label">
            <span>Work Email</span>
            <input
              type="email"
              required
              className="input-md"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="procurement@company.com"
            />
          </label>
          <label className="field-label">
            <span>Password</span>
            <input
              type="password"
              required
              className="input-md"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
            />
          </label>
          {error && <p className="notice notice-error">{error}</p>}
          <div className="action-row" style={{ justifyContent: "space-between", marginTop: 4 }}>
            <button type="submit" className="btn-primary-sm" disabled={loading}>
              {loading ? "Signing in..." : "Sign In"}
            </button>
            {activeTenant && !activeTenant.is_default && (
              <button
                type="button"
                className="btn-secondary"
                onClick={() => {
                  onLogout();
                  onClose();
                }}
              >
                Reset to Default Company
              </button>
            )}
          </div>
        </form>

        <div className="demo-box">
          <div className="demo-title">Configured Workspaces (Quick Switch)</div>
          <div className="demo-list">
            {DEMO_ACCOUNTS.map((acc) => (
              <button
                key={acc.email}
                type="button"
                className="demo-item"
                onClick={() => quickLogin(acc)}
                disabled={loading}
              >
                <div>
                  <strong>{acc.name}</strong>
                  <div className="muted tiny">
                    {acc.email} • {acc.erp}
                  </div>
                </div>
                <span className="btn-xs">Switch →</span>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
