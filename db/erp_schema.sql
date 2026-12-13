-- =============================================================================
-- Multi-Tenant ERP Procurement Schema (Tenants + Vendors + Purchase Orders)
-- =============================================================================

CREATE TABLE IF NOT EXISTS erp_tenants (
    tenant_id      TEXT PRIMARY KEY,
    company_name   TEXT NOT NULL,
    industry       TEXT DEFAULT 'Enterprise',
    erp_system     TEXT DEFAULT 'SAP S/4HANA',
    login_email    TEXT UNIQUE NOT NULL,
    password_hash  TEXT NOT NULL,
    is_default     BOOLEAN NOT NULL DEFAULT FALSE,
    created_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS erp_vendors (
    vendor_id       TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL DEFAULT 'meridian-enterprise',
    vendor_name     TEXT NOT NULL,
    ticker          TEXT,
    category        TEXT DEFAULT 'General',
    payment_terms   TEXT DEFAULT 'Net 30',
    lead_time_days  INTEGER DEFAULT 14,
    country         TEXT DEFAULT 'US',
    source_system   TEXT DEFAULT 'usaspending',
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_erp_vendors_tenant_ticker
    ON erp_vendors (tenant_id, ticker);

CREATE TABLE IF NOT EXISTS erp_purchase_orders (
    po_number        TEXT PRIMARY KEY,
    tenant_id        TEXT NOT NULL DEFAULT 'meridian-enterprise',
    vendor_id        TEXT NOT NULL REFERENCES erp_vendors(vendor_id) ON DELETE CASCADE,
    ticker           TEXT,
    order_date       DATE,
    delivery_date    DATE,
    item_description TEXT NOT NULL,
    spend_usd        NUMERIC(16, 2) NOT NULL DEFAULT 0,
    status           TEXT NOT NULL DEFAULT 'Active',
    source_system    TEXT DEFAULT 'usaspending',
    created_at       TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_erp_po_tenant_vendor
    ON erp_purchase_orders (tenant_id, vendor_id);

CREATE INDEX IF NOT EXISTS idx_erp_po_tenant_ticker
    ON erp_purchase_orders (tenant_id, ticker);

CREATE INDEX IF NOT EXISTS idx_erp_po_date
    ON erp_purchase_orders (order_date DESC);
