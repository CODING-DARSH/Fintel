"""Seed 3 isolated companies in Postgres; default company uses the 10 richest Neo4j tickers."""

import sys
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from src.db.database import get_engine  # noqa: E402
from db.erp_store import (  # noqa: E402
    DEFAULT_TENANT_ID,
    ensure_erp_schema,
    upsert_tenant,
    upsert_vendors_and_pos,
)


def main():
    ensure_erp_schema()

    # 1. Default Company (shown without login) — mapped to the 10 richest tickers in Neo4j:
    # TSLA (336), MSFT (333), ADBE (315), NVDA (314), CSCO (284), AMZN (268), HD (210), AAPL (194), IBM (116), INTC (46)
    upsert_tenant(
        tenant_id=DEFAULT_TENANT_ID,
        company_name="Meridian Global Enterprise",
        industry="Technology & Industrial Operations",
        erp_system="SAP S/4HANA",
        login_email="demo@meridian.corp",
        password="meridian2026",
        is_default=True,
    )

    # Clear old sparse rows from default tenant so only the richest-graph vendors appear
    with get_engine().begin() as conn:
        conn.execute(text("DELETE FROM erp_purchase_orders WHERE tenant_id = :tid"), {"tid": DEFAULT_TENANT_ID})
        conn.execute(text("DELETE FROM erp_vendors WHERE tenant_id = :tid"), {"tid": DEFAULT_TENANT_ID})

    meridian_vendors = [
        {"vendor_id": f"{DEFAULT_TENANT_ID}::V-NVDA", "vendor_name": "NVIDIA Corporation", "ticker": "NVDA", "category": "AI Compute & GPUs", "payment_terms": "Net 30", "lead_time_days": 58, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{DEFAULT_TENANT_ID}::V-MSFT", "vendor_name": "Microsoft Corporation", "ticker": "MSFT", "category": "Cloud & Enterprise SaaS", "payment_terms": "Net 30", "lead_time_days": 5, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{DEFAULT_TENANT_ID}::V-AMZN", "vendor_name": "Amazon Web Services, Inc.", "ticker": "AMZN", "category": "Cloud & Logistics", "payment_terms": "Net 30", "lead_time_days": 3, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{DEFAULT_TENANT_ID}::V-TSLA", "vendor_name": "Tesla, Inc.", "ticker": "TSLA", "category": "Energy Storage & Fleet", "payment_terms": "Net 30", "lead_time_days": 45, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{DEFAULT_TENANT_ID}::V-CSCO", "vendor_name": "Cisco Systems, Inc.", "ticker": "CSCO", "category": "Networking Hardware", "payment_terms": "Net 45", "lead_time_days": 28, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{DEFAULT_TENANT_ID}::V-ADBE", "vendor_name": "Adobe Inc.", "ticker": "ADBE", "category": "Cloud & Enterprise SaaS", "payment_terms": "Net 30", "lead_time_days": 2, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{DEFAULT_TENANT_ID}::V-AAPL", "vendor_name": "Apple Inc.", "ticker": "AAPL", "category": "Corporate Hardware", "payment_terms": "Net 30", "lead_time_days": 14, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{DEFAULT_TENANT_ID}::V-IBM", "vendor_name": "International Business Machines", "ticker": "IBM", "category": "IT Infrastructure", "payment_terms": "Net 45", "lead_time_days": 18, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{DEFAULT_TENANT_ID}::V-INTC", "vendor_name": "Intel Corporation", "ticker": "INTC", "category": "Semiconductors", "payment_terms": "Net 60", "lead_time_days": 42, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{DEFAULT_TENANT_ID}::V-HD", "vendor_name": "The Home Depot, Inc.", "ticker": "HD", "category": "Facility & MRO", "payment_terms": "Net 30", "lead_time_days": 4, "country": "US", "source_system": "sap_s4hana"},
    ]
    meridian_pos = [
        {"po_number": f"{DEFAULT_TENANT_ID}::PO-26-901", "vendor_id": f"{DEFAULT_TENANT_ID}::V-NVDA", "ticker": "NVDA", "order_date": "2026-10-12", "delivery_date": "2026-12-09", "item_description": "DGX B200 AI Training Cluster & InfiniBand Fabric", "spend_usd": 4250000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{DEFAULT_TENANT_ID}::PO-26-902", "vendor_id": f"{DEFAULT_TENANT_ID}::V-NVDA", "ticker": "NVDA", "order_date": "2026-11-04", "delivery_date": "2027-01-03", "item_description": "H200 Tensor Core Inference Nodes (x16)", "spend_usd": 1980000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{DEFAULT_TENANT_ID}::PO-26-903", "vendor_id": f"{DEFAULT_TENANT_ID}::V-AMZN", "ticker": "AMZN", "order_date": "2026-09-01", "delivery_date": "2027-08-31", "item_description": "AWS Enterprise Cloud Commitment & S3 Glacier", "spend_usd": 3120000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{DEFAULT_TENANT_ID}::PO-26-904", "vendor_id": f"{DEFAULT_TENANT_ID}::V-MSFT", "ticker": "MSFT", "order_date": "2026-08-15", "delivery_date": "2027-08-14", "item_description": "Azure Reserved Compute & Microsoft 365 E5", "spend_usd": 2840000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{DEFAULT_TENANT_ID}::PO-26-905", "vendor_id": f"{DEFAULT_TENANT_ID}::V-TSLA", "ticker": "TSLA", "order_date": "2026-10-03", "delivery_date": "2026-11-17", "item_description": "Megapack 2XL Campus Microgrid Storage", "spend_usd": 2350000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{DEFAULT_TENANT_ID}::PO-26-906", "vendor_id": f"{DEFAULT_TENANT_ID}::V-CSCO", "ticker": "CSCO", "order_date": "2026-09-20", "delivery_date": "2026-10-18", "item_description": "Catalyst 9500 Core Switching & Meraki SD-WAN", "spend_usd": 1140000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{DEFAULT_TENANT_ID}::PO-26-907", "vendor_id": f"{DEFAULT_TENANT_ID}::V-AAPL", "ticker": "AAPL", "order_date": "2026-10-28", "delivery_date": "2026-11-11", "item_description": "MacBook Pro M4 Max Engineering Fleet (x420)", "spend_usd": 1470000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{DEFAULT_TENANT_ID}::PO-26-908", "vendor_id": f"{DEFAULT_TENANT_ID}::V-ADBE", "ticker": "ADBE", "order_date": "2026-07-01", "delivery_date": "2027-06-30", "item_description": "Adobe Experience Cloud & Creative Enterprise", "spend_usd": 780000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{DEFAULT_TENANT_ID}::PO-26-909", "vendor_id": f"{DEFAULT_TENANT_ID}::V-IBM", "ticker": "IBM", "order_date": "2026-08-19", "delivery_date": "2027-08-18", "item_description": "IBM Red Hat OpenShift & Security QRadar", "spend_usd": 910000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{DEFAULT_TENANT_ID}::PO-26-910", "vendor_id": f"{DEFAULT_TENANT_ID}::V-INTC", "ticker": "INTC", "order_date": "2026-10-05", "delivery_date": "2026-11-16", "item_description": "Xeon 6 Data Center Server Blades", "spend_usd": 840000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{DEFAULT_TENANT_ID}::PO-26-911", "vendor_id": f"{DEFAULT_TENANT_ID}::V-HD", "ticker": "HD", "order_date": "2026-11-10", "delivery_date": "2026-11-14", "item_description": "Facility Maintenance, HVAC & Rack Tooling", "spend_usd": 360000.00, "status": "Active", "source_system": "sap_s4hana"},
    ]
    print("Meridian (Default):", upsert_vendors_and_pos(meridian_vendors, meridian_pos, tenant_id=DEFAULT_TENANT_ID))

    # 2. Company B — Cloud & AI Systems
    t_nexus = "nexus-ai-systems"
    upsert_tenant(
        tenant_id=t_nexus,
        company_name="Nexus AI & Cloud Corp",
        industry="Enterprise Software & AI",
        erp_system="SAP S/4HANA",
        login_email="ops@nexusai.io",
        password="nexus2026",
        is_default=False,
    )
    nexus_vendors = [
        {"vendor_id": f"{t_nexus}::V-NVDA", "vendor_name": "NVIDIA Corporation", "ticker": "NVDA", "category": "AI Compute & GPUs", "payment_terms": "Net 30", "lead_time_days": 54, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{t_nexus}::V-AMZN", "vendor_name": "Amazon Web Services, Inc.", "ticker": "AMZN", "category": "Cloud Infrastructure", "payment_terms": "Net 30", "lead_time_days": 2, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{t_nexus}::V-MSFT", "vendor_name": "Microsoft Corporation", "ticker": "MSFT", "category": "Enterprise Licensing", "payment_terms": "Net 30", "lead_time_days": 5, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{t_nexus}::V-INTC", "vendor_name": "Intel Corporation", "ticker": "INTC", "category": "Server CPUs", "payment_terms": "Net 60", "lead_time_days": 42, "country": "US", "source_system": "sap_s4hana"},
        {"vendor_id": f"{t_nexus}::V-CSCO", "vendor_name": "Cisco Systems, Inc.", "ticker": "CSCO", "category": "Data Center Switching", "payment_terms": "Net 45", "lead_time_days": 28, "country": "US", "source_system": "sap_s4hana"},
    ]
    nexus_pos = [
        {"po_number": f"{t_nexus}::SAP-4500019201", "vendor_id": f"{t_nexus}::V-NVDA", "ticker": "NVDA", "order_date": "2026-10-14", "delivery_date": "2026-12-08", "item_description": "HGX H200 8-GPU Inference Cluster Nodes (x12)", "spend_usd": 1840000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{t_nexus}::SAP-4500019208", "vendor_id": f"{t_nexus}::V-AMZN", "ticker": "AMZN", "order_date": "2026-11-01", "delivery_date": "2027-10-31", "item_description": "AWS Enterprise Savings Plan & S3 Data Lake", "spend_usd": 965000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{t_nexus}::SAP-4500019215", "vendor_id": f"{t_nexus}::V-MSFT", "ticker": "MSFT", "order_date": "2026-09-18", "delivery_date": "2027-09-17", "item_description": "Microsoft 365 E5 & Azure Entra Identity Suite", "spend_usd": 520000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{t_nexus}::SAP-4500019222", "vendor_id": f"{t_nexus}::V-INTC", "ticker": "INTC", "order_date": "2026-10-25", "delivery_date": "2026-12-06", "item_description": "Xeon Scalable 6th Gen Rack Blades", "spend_usd": 410000.00, "status": "Active", "source_system": "sap_s4hana"},
        {"po_number": f"{t_nexus}::SAP-4500019230", "vendor_id": f"{t_nexus}::V-CSCO", "ticker": "CSCO", "order_date": "2026-11-12", "delivery_date": "2026-12-10", "item_description": "Nexus 9000 Spine-Leaf 400G Switches", "spend_usd": 315000.00, "status": "Active", "source_system": "sap_s4hana"},
    ]
    print("Nexus:", upsert_vendors_and_pos(nexus_vendors, nexus_pos, tenant_id=t_nexus))

    # 3. Company C — Retail & Mobility Operations
    t_van = "vanguard-energy-mfg"
    upsert_tenant(
        tenant_id=t_van,
        company_name="Vanguard Retail & Mobility",
        industry="Consumer & Fleet Operations",
        erp_system="Odoo 17",
        login_email="procurement@vanguardmfg.com",
        password="vanguard2026",
        is_default=False,
    )
    van_vendors = [
        {"vendor_id": f"{t_van}::V-TSLA", "vendor_name": "Tesla, Inc.", "ticker": "TSLA", "category": "Megapack & Fleet EVs", "payment_terms": "Net 30", "lead_time_days": 45, "country": "US", "source_system": "odoo_17"},
        {"vendor_id": f"{t_van}::V-NKE", "vendor_name": "NIKE, Inc.", "ticker": "NKE", "category": "Branded Apparel & Gear", "payment_terms": "Net 45", "lead_time_days": 32, "country": "US", "source_system": "odoo_17"},
        {"vendor_id": f"{t_van}::V-HD", "vendor_name": "The Home Depot, Inc.", "ticker": "HD", "category": "MRO & Facility Supplies", "payment_terms": "Net 30", "lead_time_days": 4, "country": "US", "source_system": "odoo_17"},
        {"vendor_id": f"{t_van}::V-IBM", "vendor_name": "International Business Machines", "ticker": "IBM", "category": "Plant SCADA & Maximo", "payment_terms": "Net 45", "lead_time_days": 18, "country": "US", "source_system": "odoo_17"},
        {"vendor_id": f"{t_van}::V-AAPL", "vendor_name": "Apple Inc.", "ticker": "AAPL", "category": "Retail POS & Tablets", "payment_terms": "Net 30", "lead_time_days": 12, "country": "US", "source_system": "odoo_17"},
    ]
    van_pos = [
        {"po_number": f"{t_van}::ODOO-P00825", "vendor_id": f"{t_van}::V-TSLA", "ticker": "TSLA", "order_date": "2026-10-02", "delivery_date": "2026-12-15", "item_description": "Plant Microgrid Megapack Storage Units (x2)", "spend_usd": 1950000.00, "status": "Active", "source_system": "odoo_17"},
        {"po_number": f"{t_van}::ODOO-P00828", "vendor_id": f"{t_van}::V-NKE", "ticker": "NKE", "order_date": "2026-10-18", "delivery_date": "2026-11-19", "item_description": "Q4 Corporate & Retail Co-Branded Footwear Batch", "spend_usd": 1120000.00, "status": "Active", "source_system": "odoo_17"},
        {"po_number": f"{t_van}::ODOO-P00831", "vendor_id": f"{t_van}::V-IBM", "ticker": "IBM", "order_date": "2026-09-20", "delivery_date": "2027-09-19", "item_description": "IBM Maximo Asset Management Annual Renewal", "spend_usd": 480000.00, "status": "Active", "source_system": "odoo_17"},
        {"po_number": f"{t_van}::ODOO-P00835", "vendor_id": f"{t_van}::V-AAPL", "ticker": "AAPL", "order_date": "2026-11-01", "delivery_date": "2026-11-13", "item_description": "iPad Pro Store POS Terminals (x500)", "spend_usd": 640000.00, "status": "Active", "source_system": "odoo_17"},
        {"po_number": f"{t_van}::ODOO-P00840", "vendor_id": f"{t_van}::V-HD", "ticker": "HD", "order_date": "2026-11-22", "delivery_date": "2026-11-26", "item_description": "Warehouse Safety & Maintenance Tooling Batch", "spend_usd": 215000.00, "status": "Active", "source_system": "odoo_17"},
    ]
    print("Vanguard:", upsert_vendors_and_pos(van_vendors, van_pos, tenant_id=t_van))


if __name__ == "__main__":
    main()
