"""
Zero-compute procurement intelligence & quantitative signal engine.
Joins Postgres ERP procurement tables with Neo4j knowledge graph signals (0 LLM calls).
"""

import logging
import math
from typing import Optional

from db.erp_store import DEFAULT_TENANT_ID, get_tenant, list_vendor_spend, list_purchase_orders
from src.retrieval.graph_retriever import GraphRetriever

log = logging.getLogger(__name__)
_graph: Optional[GraphRetriever] = None


def _get_graph() -> GraphRetriever:
    global _graph
    if _graph is None:
        _graph = GraphRetriever()
    return _graph


def _sanitize_json(obj):
    """Replace NaN/Inf floats with None so JSON serialization never fails."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _neo4j_vendor_metrics(tickers: list[str]) -> dict[str, dict]:
    """Batch-fetch risk, geo, supply, news, insider, and market signal metrics from Neo4j."""
    if not tickers:
        return {}
    g = _get_graph()
    query = """
        UNWIND $tickers AS t
        OPTIONAL MATCH (c:Company {ticker: t})
        CALL {
            WITH c
            OPTIONAL MATCH (c)-[er:EXPOSED_TO]->(r:Risk)
            RETURN count(DISTINCT r) AS risk_count,
                   count(DISTINCT CASE WHEN toLower(coalesce(er.severity, r.severity, '')) IN ['high', 'critical'] THEN r END) AS high_risk_count,
                   collect(DISTINCT r.category)[0..4] AS risk_categories
        }
        CALL {
            WITH c
            OPTIONAL MATCH (c)-[:CONCENTRATED_IN|OPERATES_IN]->(geo:Geography)
            RETURN collect(DISTINCT geo.name)[0..5] AS geographies
        }
        CALL {
            WITH c
            OPTIONAL MATCH (c)-[:DEPENDS_ON]->(inp:Input)
            RETURN count(DISTINCT inp) AS input_count
        }
        CALL {
            WITH c
            OPTIONAL MATCH (n:NewsArticle)-[:MENTIONS]->(c)
            RETURN count(DISTINCT n) AS news_count
        }
        CALL {
            WITH c
            OPTIONAL MATCH (c)-[:HAD_INSIDER_TRADE]->(it:InsiderTrade)
            RETURN count(DISTINCT it) AS insider_count,
                   coalesce(sum(DISTINCT CASE WHEN it.value IS NOT NULL AND NOT isNaN(it.value) THEN it.value ELSE 0 END), 0) AS insider_value_usd
        }
        CALL {
            WITH c
            OPTIONAL MATCH (c)-[:HAS_MARKET_SIGNAL]->(ms:MarketSignal)
            RETURN count(DISTINCT ms) AS market_signal_count
        }
        RETURN t AS ticker,
               c IS NOT NULL AS in_graph,
               risk_count,
               high_risk_count,
               risk_categories,
               geographies,
               input_count,
               news_count,
               insider_count,
               insider_value_usd,
               market_signal_count
    """
    rows = g._run(query, {"tickers": tickers})
    out: dict[str, dict] = {}
    for r in rows:
        t = r.get("ticker")
        if not t:
            continue
        high = int(r.get("high_risk_count") or 0)
        total_r = int(r.get("risk_count") or 0)
        geos = [x for x in (r.get("geographies") or []) if x]
        inputs = int(r.get("input_count") or 0)
        insiders = int(r.get("insider_count") or 0)
        signals = int(r.get("market_signal_count") or 0)

        # Normalized 0-100 risk score weighted by high-severity disclosures, geo, inputs, and signals
        raw = high * 2.2 + total_r * 0.25 + len(geos) * 3.0 + inputs * 0.4 + insiders * 0.8 + signals * 1.5
        score = min(100, round(raw))
        tier = "Critical" if score >= 75 else "High" if score >= 50 else "Medium" if score >= 25 else "Low"
        out[t] = {
            "in_graph": bool(r.get("in_graph")),
            "risk_count": total_r,
            "high_risk_count": high,
            "risk_categories": [x for x in (r.get("risk_categories") or []) if x],
            "geographies": geos,
            "input_count": inputs,
            "news_count": int(r.get("news_count") or 0),
            "insider_count": insiders,
            "insider_value_usd": float(r.get("insider_value_usd") or 0),
            "market_signal_count": signals,
            "risk_score": score,
            "risk_tier": tier,
        }
    return out


def _build_supply_graph(tickers: list[str], vendor_lookup: dict[str, dict]) -> dict:
    """Build a multi-hop Company -> Input/Geo network from Neo4j for SVG graph rendering."""
    if not tickers:
        return {"nodes": [], "edges": []}
    g = _get_graph()
    rows = g._run("""
        MATCH (c:Company)-[:DEPENDS_ON]->(inp:Input)
        WHERE c.ticker IN $tickers
        OPTIONAL MATCH (inp)-[:SOURCED_FROM]->(geo:Geography)
        RETURN c.ticker AS ticker, inp.name AS input_name, geo.name AS geo_name
        LIMIT 60
    """, {"tickers": tickers})

    geo_rows = g._run("""
        MATCH (c:Company)-[:CONCENTRATED_IN]->(geo:Geography)
        WHERE c.ticker IN $tickers
        RETURN c.ticker AS ticker, geo.name AS geo_name
        LIMIT 40
    """, {"tickers": tickers})

    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    seen_edges: set[tuple[str, str, str]] = set()

    for t in tickers:
        v = vendor_lookup.get(t, {})
        nodes[f"C:{t}"] = {
            "id": f"C:{t}",
            "label": t,
            "sublabel": v.get("vendor_name", t),
            "kind": "company",
            "spend_usd": v.get("total_spend_usd", 0),
            "risk_tier": v.get("risk_tier", "Low"),
        }

    # Keep top shared inputs/geos so the SVG stays readable
    input_counts: dict[str, int] = {}
    for r in rows:
        inp = r.get("input_name")
        if inp:
            input_counts[inp] = input_counts.get(inp, 0) + 1
    top_inputs = {k for k, _ in sorted(input_counts.items(), key=lambda x: x[1], reverse=True)[:10]}

    for r in rows:
        t = r.get("ticker")
        inp = r.get("input_name")
        geo = r.get("geo_name")
        if not t or not inp or inp not in top_inputs:
            continue
        inp_id = f"I:{inp}"
        if inp_id not in nodes:
            nodes[inp_id] = {"id": inp_id, "label": inp, "kind": "input"}
        e1 = (f"C:{t}", inp_id, "DEPENDS_ON")
        if e1 not in seen_edges:
            seen_edges.add(e1)
            edges.append({"source": e1[0], "target": e1[1], "rel": e1[2]})
        if geo:
            geo_id = f"G:{geo}"
            if geo_id not in nodes:
                nodes[geo_id] = {"id": geo_id, "label": geo, "kind": "geography"}
            e2 = (inp_id, geo_id, "SOURCED_FROM")
            if e2 not in seen_edges:
                seen_edges.add(e2)
                edges.append({"source": e2[0], "target": e2[1], "rel": e2[2]})

    for r in geo_rows:
        t = r.get("ticker")
        geo = r.get("geo_name")
        if not t or not geo:
            continue
        geo_id = f"G:{geo}"
        if geo_id not in nodes:
            nodes[geo_id] = {"id": geo_id, "label": geo, "kind": "geography"}
        e = (f"C:{t}", geo_id, "CONCENTRATED_IN")
        if e not in seen_edges:
            seen_edges.add(e)
            edges.append({"source": e[0], "target": e[1], "rel": e[2]})

    return {"nodes": list(nodes.values()), "edges": edges}


def get_procurement_overview(tenant_id: str = DEFAULT_TENANT_ID) -> dict:
    """Return zero-compute procurement overview, quantitative signals, and graph data."""
    tenant = get_tenant(tenant_id)
    tid = tenant["tenant_id"]
    vendors = list_vendor_spend(tenant_id=tid)
    tickers = sorted({v["ticker"] for v in vendors if v.get("ticker")})
    metrics = _neo4j_vendor_metrics(tickers)

    enriched = []
    vendor_lookup = {}
    total_spend = 0.0
    spend_at_risk = 0.0
    high_risk_vendors = 0
    total_pos = 0
    geo_rollup: dict[str, dict] = {}
    cat_rollup: dict[str, dict] = {}

    for v in vendors:
        spend = float(v.get("total_spend_usd") or 0)
        total_spend += spend
        total_pos += int(v.get("po_count") or 0)

        t = v.get("ticker")
        m = metrics.get(t, {
            "in_graph": False,
            "risk_count": 0,
            "high_risk_count": 0,
            "risk_categories": [],
            "geographies": [],
            "input_count": 0,
            "news_count": 0,
            "insider_count": 0,
            "insider_value_usd": 0.0,
            "market_signal_count": 0,
            "risk_score": 0,
            "risk_tier": "Low",
        })
        if m["risk_tier"] in ("Critical", "High"):
            spend_at_risk += spend
            high_risk_vendors += 1

        for gname in m["geographies"]:
            if gname not in geo_rollup:
                geo_rollup[gname] = {"geography": gname, "vendor_count": 0, "spend_usd": 0.0, "tickers": []}
            geo_rollup[gname]["vendor_count"] += 1
            geo_rollup[gname]["spend_usd"] += spend
            if t and t not in geo_rollup[gname]["tickers"]:
                geo_rollup[gname]["tickers"].append(t)

        cat = v.get("category") or "General"
        if cat not in cat_rollup:
            cat_rollup[cat] = {"category": cat, "spend_usd": 0.0, "risk_weighted_spend": 0.0, "vendor_count": 0}
        cat_rollup[cat]["spend_usd"] += spend
        cat_rollup[cat]["risk_weighted_spend"] += spend * (m["risk_score"] / 100.0)
        cat_rollup[cat]["vendor_count"] += 1

        row = {**v, **m}
        enriched.append(row)
        if t:
            vendor_lookup[t] = row

    enriched.sort(key=lambda x: (x["risk_score"], x["total_spend_usd"]), reverse=True)

    # Quantitative Procurement Signals
    hhi = 0.0
    weighted_lead = 0.0
    bottleneck = None
    max_bottleneck_score = -1.0
    for r in enriched:
        share = (r["total_spend_usd"] / total_spend) if total_spend > 0 else 0.0
        hhi += (share * 100.0) ** 2
        lead = float(r.get("lead_time_days") or 0)
        weighted_lead += share * lead
        b_score = r["total_spend_usd"] * lead
        if b_score > max_bottleneck_score:
            max_bottleneck_score = b_score
            bottleneck = {"ticker": r.get("ticker"), "vendor_name": r.get("vendor_name"), "lead_time_days": lead, "spend_usd": r["total_spend_usd"]}

    hhi_rounded = round(hhi)
    hhi_label = "Concentrated" if hhi_rounded >= 2500 else "Moderate" if hhi_rounded >= 1500 else "Diversified"

    g = _get_graph()
    macro_rows = g._run("""
        MATCH (m:MacroSignal)-[rel:AFFECTS]->(c:Company)
        WHERE c.ticker IN $tickers
        RETURN m.indicator AS indicator, m.direction AS direction, m.magnitude AS magnitude,
               m.value AS value, m.fetch_date AS fetch_date,
               collect(DISTINCT c.ticker)[0..8] AS affected_tickers
        ORDER BY m.fetch_date DESC
        LIMIT 10
    """, {"tickers": tickers})

    market_rows = g._run("""
        MATCH (c:Company)-[:HAS_MARKET_SIGNAL]->(ms:MarketSignal)
        WHERE c.ticker IN $tickers
        RETURN c.ticker AS ticker, ms.signal_type AS signal_type, ms.direction AS direction,
               ms.magnitude AS magnitude, ms.date AS date
        ORDER BY ms.date DESC
        LIMIT 15
    """, {"tickers": tickers})

    geo_list = sorted(geo_rollup.values(), key=lambda x: x["spend_usd"], reverse=True)[:10]
    cat_list = sorted(cat_rollup.values(), key=lambda x: x["spend_usd"], reverse=True)
    supply_graph = _build_supply_graph(tickers, vendor_lookup)

    return _sanitize_json({
        "tenant": tenant,
        "kpis": {
            "total_vendors": len(enriched),
            "active_pos": total_pos,
            "total_spend_usd": round(total_spend, 2),
            "spend_at_risk_usd": round(spend_at_risk, 2),
            "spend_at_risk_pct": round((spend_at_risk / total_spend * 100) if total_spend else 0, 1),
            "high_risk_vendors": high_risk_vendors,
            "neo4j_connected": bool(metrics),
        },
        "signals": {
            "hhi_index": hhi_rounded,
            "hhi_label": hhi_label,
            "spend_weighted_lead_days": round(weighted_lead, 1),
            "bottleneck_vendor": bottleneck,
            "top_geo_exposure": geo_list[0] if geo_list else None,
        },
        "vendors": enriched,
        "category_breakdown": cat_list,
        "geo_concentration": geo_list,
        "macro_signals": macro_rows,
        "market_signals": market_rows,
        "supply_graph": supply_graph,
    })


def get_vendor_detail(ticker: str, tenant_id: str = DEFAULT_TENANT_ID) -> dict:
    """Zero-compute drill-down for a single vendor ticker scoped to tenant_id."""
    tenant = get_tenant(tenant_id)
    tid = tenant["tenant_id"]
    t = ticker.upper().strip()
    vendors = [v for v in list_vendor_spend(tenant_id=tid) if (v.get("ticker") or "").upper() == t]
    pos = list_purchase_orders(ticker=t, limit=50, tenant_id=tid)

    g = _get_graph()
    risks = [r.data | {"score": r.score} for r in g.get_company_risks(t, limit=20)]
    supply_chain = [r.data | {"score": r.score, "hop_distance": r.hop_distance} for r in g.get_supply_chain(t, limit=25)]
    competitors = [r.data | {"score": r.score} for r in g.get_competitors(t, limit=12)]
    news = [r.data | {"score": r.score} for r in g.get_news_impact(t, limit=10)]

    geos = g._run("""
        MATCH (c:Company {ticker: $t})-[rel:CONCENTRATED_IN|OPERATES_IN]->(geo:Geography)
        RETURN geo.name AS geography, type(rel) AS rel_type,
               rel.concentration_type AS concentration_type, rel.confidence AS confidence
        LIMIT 15
    """, {"t": t})

    insiders = g._run("""
        MATCH (c:Company {ticker: $t})-[:HAD_INSIDER_TRADE]->(it:InsiderTrade)
        RETURN it.insider AS insider, it.relation AS title,
               it.transaction AS tx_type, it.shares AS shares,
               it.value AS value_usd, it.trade_date AS trade_date
        ORDER BY it.trade_date DESC
        LIMIT 10
    """, {"t": t})

    return _sanitize_json({
        "ticker": t,
        "vendor": vendors[0] if vendors else None,
        "purchase_orders": pos,
        "risks": risks,
        "supply_chain": supply_chain,
        "geographies": geos,
        "competitors": competitors,
        "news": news,
        "insider_trades": insiders,
    })


def get_early_warning_alerts(limit: int = 30, tenant_id: str = DEFAULT_TENANT_ID) -> dict:
    """Early-warning feed scoped to one company's active ERP vendor tickers."""
    tenant = get_tenant(tenant_id)
    tid = tenant["tenant_id"]
    vendors = list_vendor_spend(tenant_id=tid)
    tickers = sorted({v["ticker"] for v in vendors if v.get("ticker")})
    if not tickers:
        return {"tenant": tenant, "tickers_monitored": [], "news_alerts": [], "insider_alerts": []}

    g = _get_graph()
    news_rows = g._run("""
        MATCH (n:NewsArticle)-[rel:MENTIONS]->(c:Company)
        WHERE c.ticker IN $tickers
        RETURN c.ticker AS ticker, c.name AS company_name,
               n.title AS title, n.summary AS summary, n.urgency AS urgency,
               n.event_type AS event_type, n.published_date AS published_date,
               n.url AS url, rel.sentiment AS sentiment
        ORDER BY n.published_date DESC
        LIMIT $limit
    """, {"tickers": tickers, "limit": limit})

    insider_rows = g._run("""
        MATCH (c:Company)-[:HAD_INSIDER_TRADE]->(it:InsiderTrade)
        WHERE c.ticker IN $tickers
        RETURN c.ticker AS ticker, c.name AS company_name,
               it.insider AS insider, it.relation AS title,
               it.transaction AS tx_type, it.value AS value_usd,
               it.trade_date AS trade_date
        ORDER BY it.trade_date DESC
        LIMIT $limit
    """, {"tickers": tickers, "limit": limit})

    return _sanitize_json({
        "tenant": tenant,
        "tickers_monitored": tickers,
        "news_alerts": news_rows,
        "insider_alerts": insider_rows,
    })
