"""Postgres store for multi-tenant ERP vendors, purchase orders, and company credentials."""

import csv
import hashlib
import hmac
import io
import logging
from pathlib import Path
from typing import Optional

from sqlalchemy import text

from src.db.database import get_engine, db_available

log = logging.getLogger(__name__)
SCHEMA_PATH = Path(__file__).resolve().parent / "erp_schema.sql"
DEFAULT_TENANT_ID = "meridian-enterprise"


def hash_password(password: str) -> str:
    return hashlib.sha256(f"fintel-salt::{password}".encode("utf-8")).hexdigest()


def ensure_erp_schema() -> bool:
    """Create and migrate multi-tenant ERP tables idempotently."""
    if not db_available():
        return False
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with get_engine().begin() as conn:
        # Ensure base tables exist, and upgrade pre-tenant tables if already present
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS erp_tenants (
                tenant_id      TEXT PRIMARY KEY,
                company_name   TEXT NOT NULL,
                industry       TEXT DEFAULT 'Enterprise',
                erp_system     TEXT DEFAULT 'SAP S/4HANA',
                login_email    TEXT UNIQUE NOT NULL,
                password_hash  TEXT NOT NULL,
                is_default     BOOLEAN NOT NULL DEFAULT FALSE,
                created_at     TIMESTAMPTZ DEFAULT NOW()
            )
        """))
        for tbl in ("erp_vendors", "erp_purchase_orders"):
            exists = conn.execute(
                text("SELECT to_regclass(:t) IS NOT NULL"), {"t": f"public.{tbl}"}
            ).scalar()
            if exists:
                conn.execute(
                    text(f"ALTER TABLE {tbl} ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT :tid"),
                    {"tid": DEFAULT_TENANT_ID},
                )
        for stmt in [s.strip() for s in sql.split(";") if s.strip()]:
            conn.execute(text(stmt))
    return True


def upsert_tenant(
    tenant_id: str,
    company_name: str,
    industry: str,
    erp_system: str,
    login_email: str,
    password: str,
    is_default: bool = False,
) -> None:
    ensure_erp_schema()
    with get_engine().begin() as conn:
        conn.execute(
            text("""
                INSERT INTO erp_tenants
                    (tenant_id, company_name, industry, erp_system, login_email, password_hash, is_default)
                VALUES
                    (:tenant_id, :company_name, :industry, :erp_system, :login_email, :password_hash, :is_default)
                ON CONFLICT (tenant_id) DO UPDATE SET
                    company_name  = EXCLUDED.company_name,
                    industry      = EXCLUDED.industry,
                    erp_system    = EXCLUDED.erp_system,
                    login_email   = EXCLUDED.login_email,
                    password_hash = EXCLUDED.password_hash,
                    is_default    = EXCLUDED.is_default
            """),
            {
                "tenant_id": tenant_id,
                "company_name": company_name,
                "industry": industry,
                "erp_system": erp_system,
                "login_email": login_email.lower().strip(),
                "password_hash": hash_password(password),
                "is_default": is_default,
            },
        )


def verify_tenant_login(login_email: str, password: str) -> Optional[dict]:
    if not db_available():
        return None
    ensure_erp_schema()
    with get_engine().connect() as conn:
        row = conn.execute(
            text("""
                SELECT tenant_id, company_name, industry, erp_system, login_email, password_hash, is_default
                FROM erp_tenants
                WHERE LOWER(login_email) = LOWER(:email)
            """),
            {"email": login_email.strip()},
        ).mappings().first()
    if not row:
        return None
    if not hmac.compare_digest(row["password_hash"], hash_password(password)):
        return None
    return {
        "tenant_id": row["tenant_id"],
        "company_name": row["company_name"],
        "industry": row["industry"],
        "erp_system": row["erp_system"],
        "login_email": row["login_email"],
        "is_default": bool(row["is_default"]),
    }


def get_tenant(tenant_id: Optional[str] = None) -> dict:
    """Return requested tenant or the single default company."""
    fallback = {
        "tenant_id": DEFAULT_TENANT_ID,
        "company_name": "Meridian Global Enterprise",
        "industry": "Diversified Enterprise",
        "erp_system": "USASpending Benchmark",
        "login_email": "demo@meridian.corp",
        "is_default": True,
    }
    if not db_available():
        return fallback
    ensure_erp_schema()
    with get_engine().connect() as conn:
        if tenant_id:
            row = conn.execute(
                text("""
                    SELECT tenant_id, company_name, industry, erp_system, login_email, is_default
                    FROM erp_tenants WHERE tenant_id = :tid
                """),
                {"tid": tenant_id},
            ).mappings().first()
            if row:
                return dict(row)
        row = conn.execute(
            text("""
                SELECT tenant_id, company_name, industry, erp_system, login_email, is_default
                FROM erp_tenants
                ORDER BY is_default DESC, created_at ASC
                LIMIT 1
            """)
        ).mappings().first()
        return dict(row) if row else fallback


def list_tenants_public() -> list[dict]:
    if not db_available():
        return []
    ensure_erp_schema()
    with get_engine().connect() as conn:
        rows = conn.execute(
            text("""
                SELECT tenant_id, company_name, industry, erp_system, login_email, is_default
                FROM erp_tenants
                ORDER BY is_default DESC, company_name ASC
            """)
        ).mappings().all()
        return [dict(r) for r in rows]


def upsert_vendors_and_pos(
    vendors: list[dict],
    pos: list[dict],
    tenant_id: str = DEFAULT_TENANT_ID,
) -> dict:
    """Upsert vendor and purchase order rows scoped to tenant_id."""
    ensure_erp_schema()
    v_rows = [{**v, "tenant_id": v.get("tenant_id") or tenant_id} for v in vendors]
    p_rows = [{**p, "tenant_id": p.get("tenant_id") or tenant_id} for p in pos]

    v_sql = text("""
        INSERT INTO erp_vendors
            (vendor_id, tenant_id, vendor_name, ticker, category, payment_terms, lead_time_days, country, source_system, updated_at)
        VALUES
            (:vendor_id, :tenant_id, :vendor_name, :ticker, :category, :payment_terms, :lead_time_days, :country, :source_system, NOW())
        ON CONFLICT (vendor_id) DO UPDATE SET
            tenant_id      = EXCLUDED.tenant_id,
            vendor_name    = EXCLUDED.vendor_name,
            ticker         = COALESCE(EXCLUDED.ticker, erp_vendors.ticker),
            category       = EXCLUDED.category,
            payment_terms  = EXCLUDED.payment_terms,
            lead_time_days = EXCLUDED.lead_time_days,
            country        = EXCLUDED.country,
            source_system  = EXCLUDED.source_system,
            updated_at     = NOW()
    """)
    po_sql = text("""
        INSERT INTO erp_purchase_orders
            (po_number, tenant_id, vendor_id, ticker, order_date, delivery_date, item_description, spend_usd, status, source_system)
        VALUES
            (:po_number, :tenant_id, :vendor_id, :ticker, :order_date, :delivery_date, :item_description, :spend_usd, :status, :source_system)
        ON CONFLICT (po_number) DO UPDATE SET
            tenant_id        = EXCLUDED.tenant_id,
            vendor_id        = EXCLUDED.vendor_id,
            ticker           = COALESCE(EXCLUDED.ticker, erp_purchase_orders.ticker),
            order_date       = EXCLUDED.order_date,
            delivery_date    = EXCLUDED.delivery_date,
            item_description = EXCLUDED.item_description,
            spend_usd        = EXCLUDED.spend_usd,
            status           = EXCLUDED.status,
            source_system    = EXCLUDED.source_system
    """)
    with get_engine().begin() as conn:
        if v_rows:
            conn.execute(v_sql, v_rows)
        if p_rows:
            conn.execute(po_sql, p_rows)
    return {"tenant_id": tenant_id, "vendors_upserted": len(v_rows), "pos_upserted": len(p_rows)}


def list_vendor_spend(tenant_id: str = DEFAULT_TENANT_ID) -> list[dict]:
    """Aggregate spend, PO count, and latest order per vendor for one company."""
    if not db_available():
        return []
    ensure_erp_schema()
    sql = text("""
        SELECT v.vendor_id,
               v.tenant_id,
               v.vendor_name,
               v.ticker,
               v.category,
               v.payment_terms,
               v.lead_time_days,
               v.country,
               v.source_system,
               COUNT(p.po_number)::int               AS po_count,
               COALESCE(SUM(p.spend_usd), 0)::float  AS total_spend_usd,
               MAX(p.order_date)::text               AS latest_order_date
        FROM erp_vendors v
        LEFT JOIN erp_purchase_orders p
               ON p.vendor_id = v.vendor_id AND p.tenant_id = v.tenant_id
        WHERE v.tenant_id = :tenant_id
        GROUP BY v.vendor_id
        ORDER BY total_spend_usd DESC, v.vendor_name ASC
    """)
    with get_engine().connect() as conn:
        rows = conn.execute(sql, {"tenant_id": tenant_id}).mappings().all()
        return [dict(r) for r in rows]


def list_purchase_orders(
    ticker: Optional[str] = None,
    limit: int = 100,
    tenant_id: str = DEFAULT_TENANT_ID,
) -> list[dict]:
    """Return recent purchase orders for one company, optionally filtered by ticker."""
    if not db_available():
        return []
    ensure_erp_schema()
    ticker_filter = "AND UPPER(p.ticker) = UPPER(:ticker)" if ticker else ""
    sql = text(f"""
        SELECT p.po_number,
               p.tenant_id,
               p.vendor_id,
               v.vendor_name,
               p.ticker,
               p.order_date::text    AS order_date,
               p.delivery_date::text AS delivery_date,
               p.item_description,
               p.spend_usd::float    AS spend_usd,
               p.status,
               p.source_system
        FROM erp_purchase_orders p
        JOIN erp_vendors v ON v.vendor_id = p.vendor_id
        WHERE p.tenant_id = :tenant_id {ticker_filter}
        ORDER BY p.order_date DESC NULLS LAST, p.spend_usd DESC
        LIMIT :limit
    """)
    params = {"tenant_id": tenant_id, "limit": limit}
    if ticker:
        params["ticker"] = ticker
    with get_engine().connect() as conn:
        rows = conn.execute(sql, params).mappings().all()
        return [dict(r) for r in rows]


def ingest_erp_csv(
    pos_csv_text: str,
    vendors_csv_text: Optional[str] = None,
    source_system: str = "csv_upload",
    tenant_id: str = DEFAULT_TENANT_ID,
) -> dict:
    """Parse uploaded ERP CSV(s) into erp_vendors and erp_purchase_orders for tenant_id."""
    vendors_map: dict[str, dict] = {}
    prefix = f"{tenant_id}::"

    if vendors_csv_text and vendors_csv_text.strip():
        reader = csv.DictReader(io.StringIO(vendors_csv_text.strip()))
        for row in reader:
            raw_vid = (row.get("vendor_id") or row.get("company_name") or row.get("vendor_name") or "").strip()
            if not raw_vid:
                continue
            vid = raw_vid if raw_vid.startswith(prefix) else f"{prefix}{raw_vid}"
            vendors_map[vid] = {
                "vendor_id": vid,
                "tenant_id": tenant_id,
                "vendor_name": (row.get("vendor_name") or row.get("company_name") or raw_vid).strip(),
                "ticker": (row.get("ticker") or "").strip().upper() or None,
                "category": (row.get("category") or "Uploaded").strip(),
                "payment_terms": (row.get("payment_terms") or "Net 30").strip(),
                "lead_time_days": int(float(row.get("lead_time_days") or 14)),
                "country": (row.get("country") or "US").strip(),
                "source_system": source_system,
            }

    pos: list[dict] = []
    if pos_csv_text and pos_csv_text.strip():
        reader = csv.DictReader(io.StringIO(pos_csv_text.strip()))
        for idx, row in enumerate(reader, 1):
            raw_po = (row.get("po_number") or row.get("award_id") or f"PO-CSV-{idx}").strip()
            po_num = raw_po if raw_po.startswith(prefix) else f"{prefix}{raw_po}"
            vname = (row.get("vendor_name") or row.get("company_name") or row.get("vendor_id") or "Unknown Vendor").strip()
            raw_vid = (row.get("vendor_id") or vname.upper().replace(" ", "_")[:32]).strip()
            vid = raw_vid if raw_vid.startswith(prefix) else f"{prefix}{raw_vid}"
            ticker = (row.get("ticker") or "").strip().upper() or None
            if vid not in vendors_map:
                vendors_map[vid] = {
                    "vendor_id": vid,
                    "tenant_id": tenant_id,
                    "vendor_name": vname,
                    "ticker": ticker,
                    "category": (row.get("category") or "Uploaded").strip(),
                    "payment_terms": (row.get("payment_terms") or "Net 30").strip(),
                    "lead_time_days": int(float(row.get("lead_time_days") or 14)),
                    "country": (row.get("country") or "US").strip(),
                    "source_system": source_system,
                }
            raw_amt = row.get("spend_usd") or row.get("amount") or row.get("total_amount") or "0"
            spend = float(str(raw_amt).replace("$", "").replace(",", "").strip() or 0)
            pos.append({
                "po_number": po_num,
                "tenant_id": tenant_id,
                "vendor_id": vid,
                "ticker": ticker or vendors_map[vid]["ticker"],
                "order_date": (row.get("order_date") or None) or None,
                "delivery_date": (row.get("delivery_date") or None) or None,
                "item_description": (row.get("item_description") or row.get("description") or "Procurement Order").strip(),
                "spend_usd": spend,
                "status": (row.get("status") or "Active").strip(),
                "source_system": source_system,
            })

    return upsert_vendors_and_pos(list(vendors_map.values()), pos, tenant_id=tenant_id)
