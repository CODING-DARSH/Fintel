"""
Zero-compute procurement intelligence & quantitative signal engine.
Reads from live Neo4j when reachable and falls back seamlessly to the mirrored
Neon Postgres graph_* snapshot tables so deployed environments stay 100% live
even without Neo4j AuraDB.
"""

import logging
import math
from typing import Optional

from sqlalchemy import text

from db.erp_store import DEFAULT_TENANT_ID, get_tenant, list_vendor_spend, list_purchase_orders
from src.db.database import db_available, get_engine
from src.retrieval.graph_retriever import GraphRetriever

log = logging.getLogger(__name__)
_graph: Optional[GraphRetriever] = None


def _get_graph() -> GraphRetriever:
    global _graph
    if _graph is None:
        _graph = GraphRetriever()
    return _graph


def _sanitize_json(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj


def _compute_score(high, total_r, geos_len, inputs, insiders, signals) -> tuple[int, str]:
    raw = (
        math.log1p(high) * 16.0
        + math.log1p(total_r) * 7.5
        + math.log1p(geos_len) * 8.0
        + math.log1p(inputs) * 5.0
        + math.log1p(insiders) * 2.5
        + math.log1p(signals) * 3.0
    )
    score = max(0, min(98, round(raw * 0.62)))
    tier = "Critical" if score >= 78 else "High" if score >= 58 else "Medium" if score >= 35 else "Low"
    return score, tier


def _empty_metric() -> dict:
    return {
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
    }


def _neo4j_vendor_metrics(tickers: list[str]) -> dict[str, dict]:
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
        RETURN t AS ticker, c IS NOT NULL AS in_graph,
               risk_count, high_risk_count, risk_categories, geographies,
               input_count, news_count, insider_count, insider_value_usd, market_signal_count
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
        score, tier = _compute_score(high, total_r, len(geos), inputs, insiders, signals)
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


def _pg_vendor_metrics(tickers: list[str]) -> dict[str, dict]:
    if not tickers or not db_available():
        return {}
    try:
        with get_engine().connect() as conn:
            rows = conn.execute(
                text("""
                    SELECT ticker, in_graph, risk_count, high_risk_count,
                           risk_categories_json, geographies_json, input_count,
                           news_count, insider_count, insider_value_usd,
                           market_signal_count, risk_score, risk_tier
                    FROM graph_vendor_metrics
                    WHERE ticker = ANY(:tickers)
                """),
                {"tickers": tickers},
            ).mappings().all()
        out = {}
        for r in rows:
            out[r["ticker"]] = {
                "in_graph": bool(r["in_graph"]),
                "risk_count": int(r["risk_count"] or 0),
                "high_risk_count": int(r["high_risk_count"] or 0),
                "risk_categories": list(r["risk_categories_json"] or []),
                "geographies": list(r["geographies_json"] or []),
                "input_count": int(r["input_count"] or 0),
                "news_count": int(r["news_count"] or 0),
                "insider_count": int(r["insider_count"] or 0),
                "insider_value_usd": float(r["insider_value_usd"] or 0),
                "market_signal_count": int(r["market_signal_count"] or 0),
                "risk_score": int(r["risk_score"] or 0),
                "risk_tier": r["risk_tier"] or "Low",
            }
        return out
    except Exception as e:
        log.warning(f"Postgres graph snapshot unavailable: {e}")
        return {}


def _format_supply_graph(tickers: list[str], vendor_lookup: dict[str, dict], dep_rows: list, conc_rows: list) -> dict:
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

    input_counts: dict[str, int] = {}
    for r in dep_rows:
        inp = r.get("input_name")
        if inp:
            input_counts[inp] = input_counts.get(inp, 0) + 1
    top_inputs = {k for k, _ in sorted(input_counts.items(), key=lambda x: x[1], reverse=True)[:10]}

    for r in dep_rows:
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

    for r in conc_rows:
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


def _build_supply_graph(tickers: list[str], vendor_lookup: dict[str, dict], use_pg: bool) -> dict:
    if not tickers:
        return {"nodes": [], "edges": []}
    if use_pg:
        try:
            with get_engine().connect() as conn:
                dep_rows = [
                    dict(r) for r in conn.execute(
                        text("""
                            SELECT ticker, input_name, geo_name
                            FROM graph_supply_edges
                            WHERE edge_type = 'DEPENDS_ON' AND ticker = ANY(:tickers)
                            LIMIT 120
                        """),
                        {"tickers": tickers},
                    ).mappings().all()
                ]
                conc_rows = [
                    dict(r) for r in conn.execute(
                        text("""
                            SELECT ticker, geo_name
                            FROM graph_supply_edges
                            WHERE edge_type = 'CONCENTRATED_IN' AND ticker = ANY(:tickers)
                            LIMIT 80
                        """),
                        {"tickers": tickers},
                    ).mappings().all()
                ]
            return _format_supply_graph(tickers, vendor_lookup, dep_rows, conc_rows)
        except Exception as e:
            log.warning(f"PG supply graph fallback failed: {e}")
            return _format_supply_graph(tickers, vendor_lookup, [], [])

    g = _get_graph()
    dep_rows = g._run("""
        MATCH (c:Company)-[:DEPENDS_ON]->(inp:Input)
        WHERE c.ticker IN $tickers
        OPTIONAL MATCH (inp)-[:SOURCED_FROM]->(geo:Geography)
        RETURN c.ticker AS ticker, inp.name AS input_name, geo.name AS geo_name
        LIMIT 60
    """, {"tickers": tickers})
    conc_rows = g._run("""
        MATCH (c:Company)-[:CONCENTRATED_IN]->(geo:Geography)
        WHERE c.ticker IN $tickers
        RETURN c.ticker AS ticker, geo.name AS geo_name
        LIMIT 40
    """, {"tickers": tickers})
    return _format_supply_graph(tickers, vendor_lookup, dep_rows, conc_rows)


def get_procurement_overview(tenant_id: str = DEFAULT_TENANT_ID) -> dict:
    tenant = get_tenant(tenant_id)
    tid = tenant["tenant_id"]
    vendors = list_vendor_spend(tenant_id=tid)
    tickers = sorted({v["ticker"] for v in vendors if v.get("ticker")})

    metrics = _neo4j_vendor_metrics(tickers)
    use_pg = False
    if not metrics:
        metrics = _pg_vendor_metrics(tickers)
        use_pg = bool(metrics)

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
        m = metrics.get(t, _empty_metric())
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
            bottleneck = {
                "ticker": r.get("ticker"),
                "vendor_name": r.get("vendor_name"),
                "lead_time_days": lead,
                "spend_usd": r["total_spend_usd"],
            }

    hhi_rounded = round(hhi)
    hhi_label = "Concentrated" if hhi_rounded >= 2500 else "Moderate" if hhi_rounded >= 1500 else "Diversified"

    if use_pg:
        macro_rows = []
        market_rows = []
        try:
            with get_engine().connect() as conn:
                macro_rows = [
                    dict(r) for r in conn.execute(
                        text("""
                            SELECT indicator, direction, magnitude, value, fetch_date,
                                   ARRAY_AGG(DISTINCT ticker) AS affected_tickers
                            FROM graph_macro_signals
                            WHERE ticker = ANY(:tickers)
                            GROUP BY indicator, direction, magnitude, value, fetch_date
                            ORDER BY fetch_date DESC NULLS LAST
                            LIMIT 10
                        """),
                        {"tickers": tickers},
                    ).mappings().all()
                ]
                market_rows = [
                    dict(r) for r in conn.execute(
                        text("""
                            SELECT ticker, signal_type, direction, magnitude, date
                            FROM graph_market_signals
                            WHERE ticker = ANY(:tickers)
                            ORDER BY date DESC NULLS LAST
                            LIMIT 15
                        """),
                        {"tickers": tickers},
                    ).mappings().all()
                ]
        except Exception as e:
            log.warning(f"PG signals fallback failed: {e}")
    else:
        g = _get_graph()
        macro_rows = g._run("""
            MATCH (m:MacroSignal)-[:AFFECTS]->(c:Company)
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
            RETURN c.ticker AS ticker,
                   coalesce(ms.type, ms.signal, 'Market Signal') AS signal_type,
                   ms.direction AS direction, ms.magnitude AS magnitude,
                   toString(coalesce(ms.fetch_date, ms.updated_at, '')) AS date
            LIMIT 15
        """, {"tickers": tickers})

    geo_list = sorted(geo_rollup.values(), key=lambda x: x["spend_usd"], reverse=True)[:10]
    cat_list = sorted(cat_rollup.values(), key=lambda x: x["spend_usd"], reverse=True)
    supply_graph = _build_supply_graph(tickers, vendor_lookup, use_pg=use_pg)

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
            "graph_source": "postgres_snapshot" if use_pg else ("neo4j" if metrics else "offline"),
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
    tenant = get_tenant(tenant_id)
    tid = tenant["tenant_id"]
    t = ticker.upper().strip()
    vendors = [v for v in list_vendor_spend(tenant_id=tid) if (v.get("ticker") or "").upper() == t]
    pos = list_purchase_orders(ticker=t, limit=50, tenant_id=tid)

    g = _get_graph()
    risks = [r.data | {"score": r.score} for r in g.get_company_risks(t, limit=20)]
    if risks:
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
    else:
        supply_chain, competitors, news, geos, insiders = [], [], [], [], []
        if db_available():
            try:
                with get_engine().connect() as conn:
                    risks = [
                        dict(r) for r in conn.execute(
                            text("""
                                SELECT category, subcategory, description, severity,
                                       confidence AS score, filing_date, source_chunk
                                FROM graph_risks WHERE ticker = :t
                                ORDER BY confidence DESC LIMIT 20
                            """),
                            {"t": t},
                        ).mappings().all()
                    ]
                    geos = [
                        dict(r) for r in conn.execute(
                            text("""
                                SELECT geography, rel_type, concentration_type, confidence
                                FROM graph_geographies WHERE ticker = :t LIMIT 15
                            """),
                            {"t": t},
                        ).mappings().all()
                    ]
                    supply_chain = [
                        {"entity_name": r["input_name"], "geography": r["geo_name"], "hop_distance": 1, "relationship_chain": [r["edge_type"]]}
                        for r in conn.execute(
                            text("""
                                SELECT input_name, geo_name, edge_type
                                FROM graph_supply_edges
                                WHERE ticker = :t AND input_name IS NOT NULL
                                LIMIT 25
                            """),
                            {"t": t},
                        ).mappings().all()
                    ]
                    competitors = [
                        dict(r) for r in conn.execute(
                            text("""
                                SELECT comp_ticker AS ticker, comp_name AS name, segment, confidence AS score
                                FROM graph_competitors WHERE ticker = :t
                                ORDER BY confidence DESC LIMIT 12
                            """),
                            {"t": t},
                        ).mappings().all()
                    ]
                    news = [
                        dict(r) for r in conn.execute(
                            text("""
                                SELECT title, summary, urgency, event_type, published_date, url, sentiment
                                FROM graph_news WHERE ticker = :t
                                ORDER BY published_date DESC LIMIT 10
                            """),
                            {"t": t},
                        ).mappings().all()
                    ]
                    insiders = [
                        dict(r) for r in conn.execute(
                            text("""
                                SELECT insider, title, tx_type, shares, value_usd, trade_date
                                FROM graph_insiders WHERE ticker = :t
                                ORDER BY trade_date DESC LIMIT 10
                            """),
                            {"t": t},
                        ).mappings().all()
                    ]
            except Exception as e:
                log.warning(f"PG vendor detail fallback failed for {t}: {e}")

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

    if not news_rows and not insider_rows and db_available():
        try:
            with get_engine().connect() as conn:
                news_rows = [
                    dict(r) for r in conn.execute(
                        text("""
                            SELECT ticker, company_name, title, summary, urgency,
                                   event_type, published_date, url, sentiment
                            FROM graph_news WHERE ticker = ANY(:tickers)
                            ORDER BY published_date DESC NULLS LAST LIMIT :limit
                        """),
                        {"tickers": tickers, "limit": limit},
                    ).mappings().all()
                ]
                insider_rows = [
                    dict(r) for r in conn.execute(
                        text("""
                            SELECT ticker, company_name, insider, title, tx_type, value_usd, trade_date
                            FROM graph_insiders WHERE ticker = ANY(:tickers)
                            ORDER BY trade_date DESC NULLS LAST LIMIT :limit
                        """),
                        {"tickers": tickers, "limit": limit},
                    ).mappings().all()
                ]
        except Exception as e:
            log.warning(f"PG alerts fallback failed: {e}")

    return _sanitize_json({
        "tenant": tenant,
        "tickers_monitored": tickers,
        "news_alerts": news_rows,
        "insider_alerts": insider_rows,
    })
