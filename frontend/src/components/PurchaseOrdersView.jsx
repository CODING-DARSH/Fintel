import { useEffect, useState } from "react";
import { getPurchaseOrders, uploadErpCsv } from "../api";

const SAMPLE_CSV = `po_number,vendor_name,ticker,order_date,item_description,spend_usd,payment_terms,lead_time_days,category
PO-2026-1041,Amazon Web Services Inc.,AMZN,2026-11-15,Cloud Compute & Storage Cluster,485000,Net 30,3,Cloud & Logistics
PO-2026-1042,NVIDIA Corporation,NVDA,2026-11-20,H100 Inference Nodes,920000,Net 30,60,AI Compute & GPUs
PO-2026-1043,Intel Corporation,INTC,2026-12-01,Xeon Server Processors,310000,Net 60,45,Semiconductors`;

const fmtUsd = (n) =>
  new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(Number(n || 0));

export function PurchaseOrdersView({ onUploaded, onSelectVendor }) {
  const [csvText, setCsvText] = useState("");
  const [pos, setPos] = useState([]);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [statusMsg, setStatusMsg] = useState(null);
  const [error, setError] = useState(null);

  const loadPos = () => {
    setLoading(true);
    getPurchaseOrders("", 100)
      .then((res) => setPos(res.purchase_orders || []))
      .catch((e) => setError(e?.message || "Could not load purchase orders."))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadPos();
  }, []);

  async function handleUpload(e) {
    e.preventDefault();
    if (!csvText.trim()) return;
    setSubmitting(true);
    setError(null);
    setStatusMsg(null);
    try {
      const res = await uploadErpCsv(csvText);
      setStatusMsg(
        `Synced ${res.vendors_upserted} vendor(s) and ${res.pos_upserted} purchase order(s).`
      );
      setCsvText("");
      loadPos();
      onUploaded?.();
    } catch (err) {
      setError(err?.message || "CSV upload failed.");
    } finally {
      setSubmitting(false);
    }
  }

  function onFilePick(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => setCsvText(String(reader.result || ""));
    reader.readAsText(file);
  }

  return (
    <div className="corp-stack">
      <header className="corp-header">
        <div>
          <div className="corp-eyebrow">Postgres Ledger × Neo4j Graph</div>
          <h1 className="corp-title">Purchase Orders &amp; ERP Import</h1>
        </div>
      </header>

      <section className="panel">
        <div className="panel-head">
          <div>
            <h2 className="panel-title">Import Purchase Orders CSV</h2>
            <p className="muted small">
              Upload or paste SAP/Odoo/CSV purchase orders for the active workspace.
            </p>
          </div>
          <button type="button" className="btn-secondary" onClick={() => setCsvText(SAMPLE_CSV)}>
            Load Sample CSV
          </button>
        </div>

        <form onSubmit={handleUpload} className="corp-form">
          <input type="file" accept=".csv,text/csv" onChange={onFilePick} className="file-input" />
          <textarea
            className="csv-box"
            rows={5}
            placeholder="po_number,vendor_name,ticker,order_date,item_description,spend_usd,payment_terms,lead_time_days,category"
            value={csvText}
            onChange={(e) => setCsvText(e.target.value)}
          />
          <div className="action-row">
            <button type="submit" className="btn-primary-sm" disabled={submitting || !csvText.trim()}>
              {submitting ? "Importing..." : "Import Purchase Orders"}
            </button>
            {statusMsg && <span className="small" style={{ color: "var(--graph)" }}>{statusMsg}</span>}
            {error && <span className="small" style={{ color: "var(--danger)" }}>{error}</span>}
          </div>
        </form>
      </section>

      <section className="panel">
        <h2 className="panel-title">Active Purchase Orders ({pos.length})</h2>
        {loading ? (
          <p className="muted small">Loading purchase orders...</p>
        ) : (
          <div className="table-wrap">
            <table className="corp-table">
              <thead>
                <tr>
                  <th>PO Number</th>
                  <th>Vendor</th>
                  <th>Description</th>
                  <th>Order Date</th>
                  <th>Source</th>
                  <th className="num">Spend ($)</th>
                </tr>
              </thead>
              <tbody>
                {pos.map((p) => (
                  <tr key={p.po_number}>
                    <td className="mono-num">{p.po_number}</td>
                    <td>
                      <button
                        type="button"
                        className="ticker-pill btn-link"
                        onClick={() => p.ticker && onSelectVendor(p.ticker)}
                      >
                        {p.ticker || "—"}
                      </button>{" "}
                      <span>{p.vendor_name}</span>
                    </td>
                    <td>{p.item_description}</td>
                    <td className="mono-num">{p.order_date || "—"}</td>
                    <td>
                      <span className="geo-pill">{p.source_system}</span>
                    </td>
                    <td className="num mono-num">{fmtUsd(p.spend_usd)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
