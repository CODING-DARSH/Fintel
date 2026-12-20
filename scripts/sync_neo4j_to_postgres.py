"""
Sync pre-extracted knowledge graph data from local Docker Neo4j into Neon Postgres
so the deployed API (Render) and frontend (Vercel) serve every chart, supply graph,
risk disclosure, alert, and insider trade with zero dependency on AuraDB.
"""

import json
import math
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
from sqlalchemy import text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from src.db.database import get_engine  # noqa: E402


def _get_local_neo4j_password() -> str:
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("# NEO4J_PASSWORD="):
                return line.split("=", 1)[1].strip()
    return os.getenv("NEO4J_PASSWORD", "")


def _clean_float(val, default=0.0):
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def _ensure_tables(conn):
    stmts = [
        """CREATE TABLE IF NOT EXISTS graph_vendor_metrics (
            ticker TEXT PRIMARY KEY,
            company_name TEXT,
            in_graph BOOLEAN NOT NULL DEFAULT TRUE,
            risk_count INT NOT NULL DEFAULT 0,
            high_risk_count INT NOT NULL DEFAULT 0,
            risk_categories_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            geographies_json JSONB NOT NULL DEFAULT '[]'::jsonb,
            input_count INT NOT NULL DEFAULT 0,
            news_count INT NOT NULL DEFAULT 0,
            insider_count INT NOT NULL DEFAULT 0,
            insider_value_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
            market_signal_count INT NOT NULL DEFAULT 0,
            risk_score INT NOT NULL DEFAULT 0,
            risk_tier TEXT NOT NULL DEFAULT 'Low',
            synced_at TIMESTAMPTZ DEFAULT NOW()
        )""",
        """CREATE TABLE IF NOT EXISTS graph_supply_edges (
            id BIGSERIAL PRIMARY KEY,
            ticker TEXT NOT NULL,
            input_name TEXT,
            geo_name TEXT,
            edge_type TEXT NOT NULL
        )""",
        """CREATE TABLE IF NOT EXISTS graph_risks (
            id BIGSERIAL PRIMARY KEY,
            ticker TEXT NOT NULL,
            category TEXT,
            subcategory TEXT,
            description TEXT,
            severity TEXT,
            confidence DOUBLE PRECISION,
            filing_date TEXT,
            source_chunk TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS graph_geographies (
            id BIGSERIAL PRIMARY KEY,
            ticker TEXT NOT NULL,
            geography TEXT,
            rel_type TEXT,
            concentration_type TEXT,
            confidence DOUBLE PRECISION
        )""",
        """CREATE TABLE IF NOT EXISTS graph_competitors (
            id BIGSERIAL PRIMARY KEY,
            ticker TEXT NOT NULL,
            comp_ticker TEXT,
            comp_name TEXT,
            segment TEXT,
            confidence DOUBLE PRECISION
        )""",
        """CREATE TABLE IF NOT EXISTS graph_news (
            id BIGSERIAL PRIMARY KEY,
            ticker TEXT NOT NULL,
            company_name TEXT,
            title TEXT,
            summary TEXT,
            urgency TEXT,
            event_type TEXT,
            published_date TEXT,
            url TEXT,
            sentiment TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS graph_insiders (
            id BIGSERIAL PRIMARY KEY,
            ticker TEXT NOT NULL,
            company_name TEXT,
            insider TEXT,
            title TEXT,
            tx_type TEXT,
            shares DOUBLE PRECISION,
            value_usd DOUBLE PRECISION,
            trade_date TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS graph_macro_signals (
            id BIGSERIAL PRIMARY KEY,
            ticker TEXT NOT NULL,
            indicator TEXT,
            direction TEXT,
            magnitude TEXT,
            value TEXT,
            fetch_date TEXT
        )""",
        """CREATE TABLE IF NOT EXISTS graph_market_signals (
            id BIGSERIAL PRIMARY KEY,
            ticker TEXT NOT NULL,
            signal_type TEXT,
            direction TEXT,
            magnitude TEXT,
            date TEXT
        )""",
    ]
    for s in stmts:
        conn.execute(text(s))
    for tbl in (
        "graph_vendor_metrics",
        "graph_supply_edges",
        "graph_risks",
        "graph_geographies",
        "graph_competitors",
        "graph_news",
        "graph_insiders",
        "graph_macro_signals",
        "graph_market_signals",
    ):
        conn.execute(text(f"TRUNCATE TABLE {tbl}"))


def _compute_score(high, total_r, geos_len, inputs, insiders, signals) -> tuple[int, str]:
    # Log-dampened formula so rich companies spread cleanly across ~25..95 instead of clamping at 100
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


def main():
    pwd = _get_local_neo4j_password()
    driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", pwd))
    engine = get_engine()

    with engine.connect() as conn:
        erp_tickers = conn.execute(
            text("SELECT DISTINCT UPPER(ticker) FROM erp_vendors WHERE ticker IS NOT NULL")
        ).scalars().all()

    extra_tickers = ["TSLA", "MSFT", "ADBE", "NVDA", "CSCO", "AMZN", "NKE", "HD", "AAPL", "IBM", "INTC", "GOOGL", "META", "MCD", "PFE", "XOM", "CVX"]
    tickers = sorted(set(erp_tickers) | set(extra_tickers))
    print(f"Syncing {len(tickers)} tickers from local Neo4j -> Neon Postgres: {tickers}")

    with driver.session() as s:
        metrics_rows = s.run("""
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
                RETURN collect(DISTINCT geo.name)[0..6] AS geographies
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
            RETURN t AS ticker, c.name AS company_name, c IS NOT NULL AS in_graph,
                   risk_count, high_risk_count, risk_categories, geographies,
                   input_count, news_count, insider_count, insider_value_usd, market_signal_count
        """, {"tickers": tickers}).data()

        dep_edges = s.run("""
            MATCH (c:Company)-[:DEPENDS_ON]->(inp:Input)
            WHERE c.ticker IN $tickers
            OPTIONAL MATCH (inp)-[:SOURCED_FROM]->(geo:Geography)
            RETURN c.ticker AS ticker, inp.name AS input_name, geo.name AS geo_name, 'DEPENDS_ON' AS edge_type
            LIMIT 250
        """, {"tickers": tickers}).data()

        conc_edges = s.run("""
            MATCH (c:Company)-[:CONCENTRATED_IN]->(geo:Geography)
            WHERE c.ticker IN $tickers
            RETURN c.ticker AS ticker, NULL AS input_name, geo.name AS geo_name, 'CONCENTRATED_IN' AS edge_type
            LIMIT 150
        """, {"tickers": tickers}).data()

        risk_rows = []
        comp_rows = []
        geo_rows = []
        news_rows = []
        insider_rows = []
        for t in tickers:
            risk_rows.extend(s.run("""
                MATCH (c:Company {ticker: $t})-[er:EXPOSED_TO]->(r:Risk)
                RETURN $t AS ticker, r.category AS category, r.subcategory AS subcategory,
                       r.description AS description, coalesce(er.severity, r.severity) AS severity,
                       er.confidence AS confidence, er.filing_date AS filing_date,
                       er.source_chunk AS source_chunk
                ORDER BY er.confidence DESC
                LIMIT 20
            """, {"t": t}).data())

            comp_rows.extend(s.run("""
                MATCH (c:Company {ticker: $t})-[rel:COMPETES_WITH]-(comp:Company)
                WHERE comp.ticker <> c.ticker AND NOT comp.ticker CONTAINS ','
                WITH comp, rel, CASE WHEN comp.ticker =~ '^[A-Z]{1,6}$' THEN 0 ELSE 1 END AS rank
                RETURN $t AS ticker, comp.ticker AS comp_ticker, comp.name AS comp_name,
                       rel.segment AS segment, rel.confidence AS confidence
                ORDER BY rank ASC, rel.confidence DESC
                LIMIT 12
            """, {"t": t}).data())

            geo_rows.extend(s.run("""
                MATCH (c:Company {ticker: $t})-[rel:CONCENTRATED_IN|OPERATES_IN]->(geo:Geography)
                RETURN $t AS ticker, geo.name AS geography, type(rel) AS rel_type,
                       rel.concentration_type AS concentration_type, rel.confidence AS confidence
                LIMIT 15
            """, {"t": t}).data())

            news_rows.extend(s.run("""
                MATCH (n:NewsArticle)-[rel:MENTIONS]->(c:Company {ticker: $t})
                RETURN $t AS ticker, c.name AS company_name, n.title AS title,
                       n.summary AS summary, n.urgency AS urgency, n.event_type AS event_type,
                       toString(n.published_date) AS published_date, n.url AS url, rel.sentiment AS sentiment
                ORDER BY n.published_date DESC
                LIMIT 10
            """, {"t": t}).data())

            insider_rows.extend(s.run("""
                MATCH (c:Company {ticker: $t})-[:HAD_INSIDER_TRADE]->(it:InsiderTrade)
                RETURN $t AS ticker, c.name AS company_name, it.insider AS insider,
                       it.relation AS title, it.transaction AS tx_type,
                       it.shares AS shares, it.value AS value_usd, toString(it.trade_date) AS trade_date
                ORDER BY it.trade_date DESC
                LIMIT 10
            """, {"t": t}).data())

        macro_rows = s.run("""
            MATCH (m:MacroSignal)-[:AFFECTS]->(c:Company)
            WHERE c.ticker IN $tickers
            RETURN c.ticker AS ticker, m.indicator AS indicator, m.direction AS direction,
                   m.magnitude AS magnitude, toString(m.value) AS value, toString(m.fetch_date) AS fetch_date
            LIMIT 120
        """, {"tickers": tickers}).data()

        market_rows = s.run("""
            MATCH (c:Company)-[:HAS_MARKET_SIGNAL]->(ms:MarketSignal)
            WHERE c.ticker IN $tickers
            RETURN c.ticker AS ticker,
                   coalesce(ms.type, ms.signal, keys(ms)[0], 'Market Signal') AS signal_type,
                   ms.direction AS direction,
                   toString(ms.magnitude) AS magnitude,
                   toString(coalesce(ms.fetch_date, ms.updated_at, '')) AS date
            LIMIT 120
        """, {"tickers": tickers}).data()

    driver.close()

    with engine.begin() as conn:
        _ensure_tables(conn)

        for r in metrics_rows:
            geos = [x for x in (r.get("geographies") or []) if x]
            cats = [x for x in (r.get("risk_categories") or []) if x]
            score, tier = _compute_score(
                int(r.get("high_risk_count") or 0),
                int(r.get("risk_count") or 0),
                len(geos),
                int(r.get("input_count") or 0),
                int(r.get("insider_count") or 0),
                int(r.get("market_signal_count") or 0),
            )
            conn.execute(text("""
                INSERT INTO graph_vendor_metrics
                    (ticker, company_name, in_graph, risk_count, high_risk_count,
                     risk_categories_json, geographies_json, input_count, news_count,
                     insider_count, insider_value_usd, market_signal_count, risk_score, risk_tier)
                VALUES
                    (:ticker, :company_name, :in_graph, :risk_count, :high_risk_count,
                     CAST(:risk_categories_json AS jsonb), CAST(:geographies_json AS jsonb),
                     :input_count, :news_count, :insider_count, :insider_value_usd,
                     :market_signal_count, :risk_score, :risk_tier)
            """), {
                "ticker": r["ticker"],
                "company_name": r.get("company_name"),
                "in_graph": bool(r.get("in_graph")),
                "risk_count": int(r.get("risk_count") or 0),
                "high_risk_count": int(r.get("high_risk_count") or 0),
                "risk_categories_json": json.dumps(cats),
                "geographies_json": json.dumps(geos),
                "input_count": int(r.get("input_count") or 0),
                "news_count": int(r.get("news_count") or 0),
                "insider_count": int(r.get("insider_count") or 0),
                "insider_value_usd": _clean_float(r.get("insider_value_usd")),
                "market_signal_count": int(r.get("market_signal_count") or 0),
                "risk_score": score,
                "risk_tier": tier,
            })

        all_edges = dep_edges + conc_edges
        if all_edges:
            conn.execute(text("""
                INSERT INTO graph_supply_edges (ticker, input_name, geo_name, edge_type)
                VALUES (:ticker, :input_name, :geo_name, :edge_type)
            """), all_edges)

        if risk_rows:
            conn.execute(text("""
                INSERT INTO graph_risks (ticker, category, subcategory, description, severity, confidence, filing_date, source_chunk)
                VALUES (:ticker, :category, :subcategory, :description, :severity, :confidence, :filing_date, :source_chunk)
            """), [{**r, "confidence": _clean_float(r.get("confidence"), 0.7)} for r in risk_rows])

        if geo_rows:
            conn.execute(text("""
                INSERT INTO graph_geographies (ticker, geography, rel_type, concentration_type, confidence)
                VALUES (:ticker, :geography, :rel_type, :concentration_type, :confidence)
            """), [{**r, "confidence": _clean_float(r.get("confidence"), 0.7)} for r in geo_rows])

        if comp_rows:
            conn.execute(text("""
                INSERT INTO graph_competitors (ticker, comp_ticker, comp_name, segment, confidence)
                VALUES (:ticker, :comp_ticker, :comp_name, :segment, :confidence)
            """), [{**r, "confidence": _clean_float(r.get("confidence"), 0.7)} for r in comp_rows])

        if news_rows:
            conn.execute(text("""
                INSERT INTO graph_news (ticker, company_name, title, summary, urgency, event_type, published_date, url, sentiment)
                VALUES (:ticker, :company_name, :title, :summary, :urgency, :event_type, :published_date, :url, :sentiment)
            """), news_rows)

        if insider_rows:
            conn.execute(text("""
                INSERT INTO graph_insiders (ticker, company_name, insider, title, tx_type, shares, value_usd, trade_date)
                VALUES (:ticker, :company_name, :insider, :title, :tx_type, :shares, :value_usd, :trade_date)
            """), [{**r, "shares": _clean_float(r.get("shares"), None), "value_usd": _clean_float(r.get("value_usd"), None)} for r in insider_rows])

        if macro_rows:
            conn.execute(text("""
                INSERT INTO graph_macro_signals (ticker, indicator, direction, magnitude, value, fetch_date)
                VALUES (:ticker, :indicator, :direction, :magnitude, :value, :fetch_date)
            """), macro_rows)

        if market_rows:
            conn.execute(text("""
                INSERT INTO graph_market_signals (ticker, signal_type, direction, magnitude, date)
                VALUES (:ticker, :signal_type, :direction, :magnitude, :date)
            """), market_rows)

    print("Sync complete:")
    print(f"  metrics={len(metrics_rows)}, edges={len(all_edges)}, risks={len(risk_rows)}, geos={len(geo_rows)}")
    print(f"  competitors={len(comp_rows)}, news={len(news_rows)}, insiders={len(insider_rows)}, macro={len(macro_rows)}, market={len(market_rows)}")


if __name__ == "__main__":
    main()
