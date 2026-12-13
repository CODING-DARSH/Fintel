"""
Load real public procurement contracts from USASpending.gov (no API key required)
into Postgres erp_vendors + erp_purchase_orders, mapped to Fintel's public tickers.
"""

import json
import sys
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from db.erp_store import upsert_vendors_and_pos  # noqa: E402

USASPENDING_URL = "https://api.usaspending.gov/api/v2/search/spending_by_award/"

SUPPLIER_TARGETS = [
    {"ticker": "AMZN", "vendor_id": "V-AMZN", "name": "Amazon Web Services, Inc.", "search": "Amazon Web Services", "category": "Cloud & Logistics", "terms": "Net 30", "lead_days": 3},
    {"ticker": "MSFT", "vendor_id": "V-MSFT", "name": "Microsoft Corporation", "search": "Microsoft Corporation", "category": "Enterprise Software & Cloud", "terms": "Net 30", "lead_days": 5},
    {"ticker": "IBM", "vendor_id": "V-IBM", "name": "International Business Machines", "search": "International Business Machines", "category": "IT Infrastructure & Services", "terms": "Net 45", "lead_days": 14},
    {"ticker": "ACN", "vendor_id": "V-ACN", "name": "Accenture Federal Services", "search": "Accenture", "category": "Consulting & Systems", "terms": "Net 45", "lead_days": 21},
    {"ticker": "BAH", "vendor_id": "V-BAH", "name": "Booz Allen Hamilton Inc.", "search": "Booz Allen Hamilton", "category": "Advisory & Cyber", "terms": "Net 30", "lead_days": 14},
    {"ticker": "CSCO", "vendor_id": "V-CSCO", "name": "Cisco Systems, Inc.", "search": "Cisco Systems", "category": "Networking Hardware", "terms": "Net 30", "lead_days": 28},
    {"ticker": "INTC", "vendor_id": "V-INTC", "name": "Intel Corporation", "search": "Intel Corporation", "category": "Semiconductors", "terms": "Net 60", "lead_days": 45},
    {"ticker": "NVDA", "vendor_id": "V-NVDA", "name": "NVIDIA Corporation", "search": "Nvidia", "category": "AI Compute & GPUs", "terms": "Net 30", "lead_days": 60},
    {"ticker": "XOM", "vendor_id": "V-XOM", "name": "ExxonMobil Corporation", "search": "Exxon", "category": "Energy & Fuel", "terms": "Net 15", "lead_days": 7},
    {"ticker": "CVX", "vendor_id": "V-CVX", "name": "Chevron Corporation", "search": "Chevron", "category": "Energy & Fuel", "terms": "Net 15", "lead_days": 7},
    {"ticker": "PFE", "vendor_id": "V-PFE", "name": "Pfizer Inc.", "search": "Pfizer", "category": "Pharmaceuticals", "terms": "Net 30", "lead_days": 21},
]


def fetch_awards(search_text: str, limit: int = 5) -> list[dict]:
    payload = {
        "fields": ["Award ID", "Recipient Name", "Award Amount", "Start Date", "End Date", "Description"],
        "filters": {
            "award_type_codes": ["A", "B", "C", "D"],
            "recipient_search_text": [search_text],
            "time_period": [{"start_date": "2022-01-01", "end_date": "2026-12-31"}],
        },
        "limit": limit,
        "page": 1,
        "sort": "Award Amount",
        "order": "desc",
    }
    req = urllib.request.Request(
        USASPENDING_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "FintelResearch/1.0"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8")).get("results", [])


def main():
    vendors = []
    pos = []
    seen_po = set()

    for target in SUPPLIER_TARGETS:
        vendors.append({
            "vendor_id": target["vendor_id"],
            "vendor_name": target["name"],
            "ticker": target["ticker"],
            "category": target["category"],
            "payment_terms": target["terms"],
            "lead_time_days": target["lead_days"],
            "country": "US",
            "source_system": "usaspending",
        })
        try:
            awards = fetch_awards(target["search"], limit=5)
        except Exception as e:
            print(f"[WARN] {target['ticker']} fetch failed: {e}")
            continue

        print(f"[OK] {target['ticker']} ({target['search']}): {len(awards)} awards")
        for idx, a in enumerate(awards, 1):
            po_num = (a.get("Award ID") or f"{target['ticker']}-{idx}").strip()
            if po_num in seen_po:
                po_num = f"{po_num}-{target['ticker']}-{idx}"
            seen_po.add(po_num)

            amt = float(a.get("Award Amount") or 0)
            if amt <= 0:
                continue
            desc = (a.get("Description") or f"{target['category']} Contract").strip()
            pos.append({
                "po_number": po_num[:64],
                "vendor_id": target["vendor_id"],
                "ticker": target["ticker"],
                "order_date": a.get("Start Date") or None,
                "delivery_date": a.get("End Date") or None,
                "item_description": desc[:400],
                "spend_usd": round(amt, 2),
                "status": "Active",
                "source_system": "usaspending",
            })

    summary = upsert_vendors_and_pos(vendors, pos)
    print(f"Loaded into Postgres: {summary}")


if __name__ == "__main__":
    main()
