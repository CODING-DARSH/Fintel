# FIntel — Institutional Financial Intelligence & Multi-Agent Risk Reasoning Platform

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688.svg)](https://fastapi.tiangolo.com/)
[![React 18](https://img.shields.io/badge/React-18.3-61DAFB.svg)](https://react.dev/)
[![Neo4j 5](https://img.shields.io/badge/Neo4j-5.18+-008CC1.svg)](https://neo4j.com/)
[![Qdrant / ChromaDB](https://img.shields.io/badge/Vector_DB-Qdrant_%7C_Chroma-red.svg)](https://qdrant.tech/)
[![Docker](https://img.shields.io/badge/Docker-Compose_Ready-2496ED.svg)](https://www.docker.com/)

An institutional-grade financial intelligence platform designed for banking, asset management, and equity research environments. 

Unlike naive RAG systems that merely perform keyword or similarity lookups over raw text, **FIntel** builds an end-to-end intelligence pipeline: parsing complex SEC filings (10-K, 8-K), extracting ontological supply-chain and dependency relationships into a **Neo4j Knowledge Graph**, indexing semantic representations in a **Hybrid Vector Store (Dense + BM25 Sparse RRF)**, streaming live macroeconomic and market signals, and driving an **autonomous multi-hop reflective agent loop** with contradiction detection, gap discovery, and empirical risk propagation backtesting.

---

## Table of Contents

- [Platform Architecture](#platform-architecture)
- [Core Features & Innovations](#core-features--innovations)
  - [1. Section-Aware SEC Filing Ingestion](#1-section-aware-sec-filing-ingestion)
  - [2. Semantic Chunking & HDBSCAN Clustering](#2-semantic-chunking--hdbscan-clustering)
  - [3. High-Throughput Multi-Key LLM Extraction](#3-high-throughput-multi-key-llm-extraction)
  - [4. Neo4j Knowledge Graph & Entity Ontology](#4-neo4j-knowledge-graph--entity-ontology)
  - [5. Hybrid Retrieval Engine (RRF Fusion)](#5-hybrid-retrieval-engine-rrf-fusion)
  - [6. Multi-Hop Risk Propagation & Historical Backtesting](#6-multi-hop-risk-propagation--historical-backtesting)
  - [7. Autonomous Multi-Agent Reasoning Stack](#7-autonomous-multi-agent-reasoning-stack)
  - [8. Production FastAPI Backend & PostgreSQL Store](#8-production-fastapi-backend--postgresql-store)
  - [9. Institutional React Frontend](#9-institutional-react-frontend)
- [Repository Structure](#repository-structure)
- [Quick Start Guide](#quick-start-guide)
  - [Prerequisites](#prerequisites)
  - [Environment Configuration](#environment-configuration)
  - [Option A: Full Stack with Docker Compose](#option-a-full-stack-with-docker-compose)
  - [Option B: Local Development Setup](#option-b-local-development-setup)
- [Data Pipeline Execution Guide](#data-pipeline-execution-guide)
- [Live Connectors (Macro, Market & News)](#live-connectors-macro-market--news)
- [Querying the Agent](#querying-the-agent)
  - [Interactive Web UI](#interactive-web-ui)
  - [Command-Line Query Runner](#command-line-query-runner)
  - [REST API Endpoints](#rest-api-endpoints)
- [Evaluation & Benchmarking](#evaluation--benchmarking)
  - [Retrieval Benchmark (Recall@K, MRR, NDCG)](#retrieval-benchmark-recallk-mrr-ndcg)
  - [Empirical Propagation Backtesting](#empirical-propagation-backtesting)
  - [Database Persistence Integration Tests](#database-persistence-integration-tests)
- [Data Contracts & Database Schemas](#data-contracts--database-schemas)
- [Design Philosophy & Rigor](#design-philosophy--rigor)

---

## Platform Architecture

```
                                      ┌─────────────────────────────────────────────────────────┐
                                      │                   DATA SOURCES                          │
                                      │  SEC EDGAR (10-K, 8-K)  •  FRED Macro  •  yfinance Market  │
                                      │              NewsAPI & Financial RSS Feeds              │
                                      └────────────────────────────┬────────────────────────────┘
                                                                   │
                                                                   ▼
┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                                 INGESTION & EXTRACTION PIPELINE                                        │
│                                                                                                                        │
│  [Section Splitter] ─────────► [Semantic Chunker] ────────► [Topic Clusterer] ────────► [Resilient LLM Extractor]      │
│  Item 1, 1A, 7, 7A             Sentence boundary +          UMAP (50D) + HDBSCAN         Round-robin Gemini + Groq     │
│  8-K items (2.02, 5.02...)     Cosine topic shift           Centroid Cluster Heads       Entities, Risks, Supply Chain │
└─────────────┬──────────────────────────────┬──────────────────────────────────────────────────────────┬────────────────┘
              │                              │                                                          │
              ▼                              ▼                                                          ▼
┌──────────────────────────┐   ┌──────────────────────────┐                               ┌──────────────────────────────┐
│       POSTGRESQL         │   │   VECTOR STORE (HYBRID)  │                               │        KNOWLEDGE GRAPH       │
│  • raw_filings           │   │  Qdrant / ChromaDB       │                               │  Neo4j (Local / AuraDB)      │
│  • cleaned sentences     │   │  • Dense (bge-base/Mini) │                               │  • Company, Input, Risk      │
│  • auto_labels (FinBERT) │   │  • BM25 Sparse Lexical   │                               │  • Geography, Event, Product │
│  • forward_returns (5-day│   │  • Two-level Search      │                               │  • Macro & Market Signals    │
│  • agent_queries (6 tbls)│   │  • Reciprocal Rank (RRF) │                               │  • Multi-hop cascades        │
└─────────────┬────────────┘   └─────────────┬────────────┘                               └──────────────┬───────────────┘
              │                              │                                                           │
              └──────────────────────────────┼───────────────────────────────────────────────────────────┘
                                             ▼
┌────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                            MULTI-AGENT REASONING STACK                                                 │
│                                                                                                                        │
│       User Query ──────► [Decompose] ──► Sub-Questions (focus: macro, filing, news, market)                            │
│                                │                                                                                       │
│                                ▼                                                                                       │
│       ┌─────────────────► [Gather Evidence] (Graph traversal + Hybrid Vector + Connectors)                             │
│       │                        │                                                                                       │
│       │                        ▼                                                                                       │
│       │                   [Detect Gaps] ──► Uncovered sub-questions                                                    │
│       │                        │                                                                                       │
│  Reflect & Loop                ▼                                                                                       │
│  (Max N hops)       [Detect Contradictions] ──► LLM cross-source dispute reconciliation                                │
│       │                        │                                                                                       │
│       │                        ▼                                                                                       │
│       │                 [Form Hypothesis] ──► Synthesized thesis + Confidence + Limits                                 │
│       │                        │                                                                                       │
│       └────────────────── [Reflect] ──► Sufficient? ──► YES                                                            │
│                                                           │                                                            │
│                                                           ▼                                                            │
│                                                    [Synthesize]                                                        │
│                                            Verbatim citations, reasoning                                               │
│                                            chain, answer & follow-up questions                                         │
└───────────────────────────────────────────────────────────┬────────────────────────────────────────────────────────────┘
                                                            │
                                                            ▼
                                   ┌─────────────────────────────────────────────────┐
                                   │                 INTERFACE LAYER                 │
                                   │  • FastAPI REST API (:8080 / :8090)             │
                                   │    Background job workers, rate limit, auth     │
                                   │  • Interactive React Frontend (:5173)           │
                                   │    Risk propagation flows, evidence cards,      │
                                   │    confidence rings, contradiction inspector    │
                                   └─────────────────────────────────────────────────┘
```

---

## Core Features & Innovations

### 1. Section-Aware SEC Filing Ingestion
- **Parses 10-K & 8-K inline XBRL HTML** without losing structure or crashing on non-standard formatting.
- **TOC-Suspicion & Hyperlink Filtering**: Avoids table-of-contents false positives by analyzing nested text nodes (`NavigableStrings`), table containment, trailing numeric digits, and DOM positioning.
- **Section Extraction Coverage**:
  - **10-K**: Item 1 (Business), Item 1A (Risk Factors), Item 1B (Unresolved Comments), Item 2 (Properties), Item 3 (Legal), Item 5 (Market), Item 7 (MD&A), Item 7A (Quantitative Disclosures), Item 8 (Financial Statements), Item 9A (Controls).
  - **8-K**: 20 distinct item disclosures including Item 1.01 (Material Agreements), Item 2.02 (Earnings & Operations), Item 5.02 (Executive Departures/Appointments), and Item 8.01 (Other Events).
- **Incorporated-by-Reference (IbR) Detection**: Explicitly identifies when management discussions point to separate annual report exhibits rather than filing inline text.

### 2. Semantic Chunking & HDBSCAN Clustering
- **Topic-Shift Boundary Splitting**: Replaces naive fixed-size cuts (which split causal explanations across chunks) with embedding-based semantic boundary detection. Consecutive pseudo-paragraphs are embedded (`all-MiniLM-L6-v2`), and topic shifts are detected when cosine similarity drops below 0.5.
- **Deterministic Chunk IDs**: Unique metadata signatures formatted as `{TICKER}_{FORM}_{DATE}_{SECTION}_{INDEX}` (e.g., `AAPL_10K_2022-10-28_1A_003`) provide permanent citations traceable to raw SEC filings.
- **UMAP + HDBSCAN Topic Clustering**: Compresses 384-dimensional embeddings into 50 dimensions preserving local manifold structure, followed by HDBSCAN density clustering. Automatically discovers natural thematic clusters across 15,000+ chunks without guessing *k*.
- **Hierarchical Two-Level Retrieval**: Identifies the mathematical centroid chunk ("Cluster Head") per theme. Queries match cluster heads first, then drill into constituent member chunks—reducing search latency by orders of magnitude while boosting topical precision.

### 3. High-Throughput Multi-Key LLM Extraction
- **Dual-Provider Key Rotation**: Integrated `google-genai` (Gemini 3.6 Flash) and Groq (`openai/gpt-oss-120b` / Llama 3.1 70B) across up to 6 keys interleaved in an atomic thread-safe round-robin cycle.
- **Structured Knowledge Output**: Zero-shot prompt templates enforcing strict JSON output for:
  - Entities: Companies, key executives, product lines, geographic facilities, commodity inputs.
  - Relationships: `SUPPLIES_TO`, `DEPENDS_ON`, `EXPOSED_TO`, `CAUSED`, `COMPETES_WITH`, `SOURCED_FROM`.
  - Financial Signals: Cost inflation, supply chain bottlenecks, margin compression, executive turnover.
- **Crash-Safe Chunk Checkpointing**: Chunk-level resume logic (`--resume`) ensures long-running extractions over 50 tickers never lose progress on rate limits or network hiccups.

### 4. Neo4j Knowledge Graph & Entity Ontology
- **Strict Ontological Graph Schema**:
  - **Node Labels**: `Company`, `Person`, `Risk`, `Input`, `Geography`, `Market`, `Product`, `FilingChunk`, `Event`, `NewsArticle`, `MacroSignal`, `MarketSignal`, `InsiderTrade`.
  - **Relational Constraints**: Enforced uniqueness constraints across tickers, person IDs, risk IDs, and chunk IDs with dedicated indexing for real-time traversal.
- **AuraDB & Self-Hosted Support**: Seamless compatibility with Neo4j Aura (`neo4j+s://`) and local Docker (`bolt://`).
- **13 Domain Cypher Queries**: Pre-compiled graph query methods for company risks, shared competitor exposures, supply chain trees, geographic concentration, causal chains, and executive changes.

### 5. Hybrid Retrieval Engine (RRF Fusion)
- **Dense + Sparse Hybrid Search**: Combines semantic dense retrieval (via Qdrant Cloud or local ChromaDB) with tokenized BM25 sparse scoring to capture both conceptual similarity and exact ticker/numeric terms.
- **Reciprocal Rank Fusion (RRF)**: Merges dense and sparse ranks with constant $k = 60$:
  $$RRF\_Score(d) = \sum_{m \in M} \frac{1}{k + rank_m(d)}$$
- **Cross-Source Graph & Vector Fusion**: Fuses graph traversal paths and filing chunks with configurable weights (`graph_weight=0.4`, `vector_weight=0.6`), enforcing entity diversity so top results are not monopolized by a single filing.

### 6. Multi-Hop Risk Propagation & Historical Backtesting
- **Quantitative Cascade Traversal**: Answers multi-order risk questions (e.g., *"How does a disruption in Chinese graphite or lithium affect EV automakers?"*) by traversing paths from `Input` or `Geography` through tier-1/tier-2 suppliers to dependent companies.
- **Deterministic Edge Scoring**: Evaluates path attenuation through explicit numeric shares (e.g., percentage cost share), categorical criticality mappings (`high: 0.85`, `medium: 0.5`, `low: 0.2`), or relation-type fallbacks.
- **Empirical Disruption Backtesting**: Validates graph risk propagation against real-world shocks (2021 Suez Canal blockage, 2022 Shanghai COVID lockdown, 2018 Section 232 Steel tariffs, 2021 global semiconductor shortage, 2022 McDonald's Russia exit). Measures the Spearman rank correlation between model propagation confidence and post-event abnormal market returns (excess returns over SPY).

### 7. Autonomous Multi-Agent Reasoning Stack
Built on typed Pydantic contracts without opaque framework wrappers:
1. **Query Decomposition (`decompose.py`)**: Deconstructs high-level queries into targeted sub-questions tagged with retrieval biases (`macro`, `filing`, `news`, `market`).
2. **Parallel Evidence Gathering (`gather_evidence.py`)**: Dispatches sub-queries across Neo4j graph methods and hybrid vector search; annotates each piece of evidence with source trust weights (`config.SOURCE_TRUST`), recency, and relevance.
3. **Contradiction Detection (`detect_contradictions.py`)**: Uses an LLM to cross-examine evidence pairs across sources (e.g., SEC 10-K disclosures stating high sole-source reliance vs. recent press releases announcing supplier diversification). Formulates explicit reconciliation statements.
4. **Gap Analysis (`gather_all_evidence.py`)**: Detects sub-questions where evidence was insufficient or missing, flagging them clearly rather than hallucinating answers.
5. **Hypothesis Formation (`form_hypothesis.py`)**: Generates an evidence-backed hypothesis with a numerical confidence score and explicit **limiting factors** (e.g., disclosures are dated, lack of spot commodity figures).
6. **Reflective Loop (`reflect.py`)**: Evaluates whether the hypothesis adequately resolves the query. If significant gaps or contradictions remain, it spawns a newly focused sub-question and executes an additional reasoning hop (up to `max_reflection_loops`).
7. **Synthesis (`synthesize.py`)**: Produces the final institutional response, an arrow-delimited reasoning chain (`Event -> Propagation -> Financial Impact`), exact source citations, and prospective follow-up questions.

### 8. Production FastAPI Backend & PostgreSQL Store
- **Asynchronous Background Worker**: Queries execute in managed FastAPI background tasks, preventing long-running LLM and graph reasoning loops from blocking HTTP threads.
- **Transactional Persistence (`agent_store.py`)**: Orchestrator results write atomically across 6 normalized PostgreSQL tables (`agent_queries`, `agent_sub_questions`, `agent_evidence`, `agent_contradictions`, `agent_gaps`, `agent_hypotheses`).
- **Resilience**: Startup hooks detect and transition any stale/interrupted queries (`fail_stale_queries`) to error states rather than leaving them hung indefinitely.
- **Enterprise Controls**: Sliding-window IP rate limiting (`RATE_LIMIT_PER_HOUR`), concurrency throttle (`MAX_CONCURRENT_JOBS`), constant-time API key verification (`X-API-Key`), and strict CORS headers.

### 9. Institutional React Frontend
- **Built with Vite + React 18**: Fast, modern SPA interface tailored for financial analysts.
- **Visual Risk Propagation Flow**: Dynamic step visualization displaying how risk travels from macro shocks to corporate margins (`Flow.jsx`).
- **Calibrated Confidence Ring**: Visual radial gauge indicating aggregate hypothesis certainty (`ConfidenceRing.jsx`).
- **Verbatim Evidence Drilldown**: Full text chunks, filing accession dates, source tags, reliability ratings, and supporting indicators (`EvidenceCard.jsx`).
- **Contradiction & Gap Inspector**: Dedicated sections displaying conflicting sources and what the available data couldn't answer.
- **Theme Support**: Three custom themes designed for prolonged analyst usage: Mono, Dark, and Sage.

---

## Repository Structure

```
FIntel/
├── config.py                     # Central configuration & source trust hierarchy
├── docker-compose.yml            # Multi-service container orchestration
├── Dockerfile                    # Multi-stage Python runtime for pipeline & workers
├── Dockerfile.api                # Lean container runtime for FastAPI service
├── requirements.txt              # Pipeline, ML & graph dependencies
├── requirements-api.txt          # API server dependencies
├── requirements-base.txt         # Core base dependencies
├── run_agent_query.py            # CLI entry point for full agent reasoning
├── neo4j.dump                    # Database snapshot with pre-loaded graph
│
├── src/
│   ├── api/                      # FastAPI Backend
│   │   └── main.py               # REST API, rate limiter, background workers
│   │
│   ├── agents/                   # Multi-Agent Reasoning Stack
│   │   ├── orchestrator.py       # Master entry point (run)
│   │   ├── decompose.py          # Query decomposition into sub-questions
│   │   ├── gather_evidence.py    # Sub-question evidence gathering & scoring
│   │   ├── gather_all_evidence.py# Multi-evidence gathering & gap detection
│   │   ├── detect_contradictions.py # Cross-source contradiction analysis
│   │   ├── form_hypothesis.py    # Hypothesis generation with honest bounds
│   │   ├── reflect.py            # Multi-hop reflective evaluation loop
│   │   ├── run_reasoning_loop.py # Multi-hop execution loop with caching
│   │   ├── synthesize.py         # Final prose, reasoning chain & citations
│   │   ├── analytics/            # Quantitative Graph Analytics
│   │   │   ├── graph_propagation.py    # Risk traversal & path scoring
│   │   │   ├── backtest_propagation.py # Backtesting against historical shocks
│   │   │   └── discover_connections.py # Graph connection discovery
│   │   └── models/
│   │       └── contract.py       # Pydantic data contracts for agent stack
│   │
│   ├── retrieval/                # Hybrid Retrieval Layer
│   │   ├── query_parser.py       # Intent extraction & ticker aliasing
│   │   ├── vector_retriever.py   # Qdrant/Chroma hybrid dense + BM25 search
│   │   ├── graph_retriever.py    # 13 typed Cypher graph query methods
│   │   ├── retrieval_merger.py   # Cross-source RRF fusion & deduplication
│   │   └── test_retrieval.py     # Retrieval benchmark suite (Recall, NDCG)
│   │
│   ├── pipeline/                 # Data Engineering & Knowledge Pipeline
│   │   ├── process_filings.py    # SEC HTML parsing orchestrator
│   │   ├── chunker.py            # Semantic paragraph chunking
│   │   ├── embedder.py           # Vector embedding generator
│   │   ├── clusterer.py          # UMAP + HDBSCAN clustering & cluster heads
│   │   ├── extractor.py          # Gemini + Groq multi-key entity extractor
│   │   ├── graph_loader.py       # Loads SEC entities & edges to Neo4j
│   │   └── connector_graph_loader.py # Loads live macro/market/news to Neo4j
│   │
│   ├── connectors/               # Real-Time Data Connectors
│   │   ├── macro_connector.py    # FRED economic series + commodity ETFs
│   │   ├── market_connector.py   # yfinance prices, volume & Form 4 trades
│   │   └── news_connector.py     # NewsAPI & RSS feeds with LLM extraction
│   │
│   ├── extraction/               # SEC HTML Splitters
│   │   ├── section_splitter.py   # 10-K section parser
│   │   └── section_splitter_8k.py# 8-K item parser
│   │
│   ├── ingestion/                # Raw SEC Ingestion
│   │   ├── edgar_ingestion.py    # SEC EDGAR API pull
│   │   └── market_ingestion.py   # Market & macro baseline pull
│   │
│   └── db/
│       └── database.py           # PostgreSQL engine & connection pool
│
├── db/
│   ├── agent_store.py            # Transactional persistence for agent queries
│   └── init/
│       ├── schema.sql            # Schema for filings, sentences, FinBERT labels
│       └── 02_agent_schema.sql   # Relational schema for agent query store
│
├── frontend/                     # Interactive React 18 Application
│   ├── index.html                # Entry HTML shell
│   ├── package.json              # Frontend dependencies
│   ├── vite.config.js            # Vite build configuration
│   └── src/
│       ├── App.jsx               # Application root & query manager
│       ├── api.js                # API client with error handling
│       ├── hooks.js              # Polling, route, elapsed time hooks
│       ├── parse.js              # Evidence & sub-question grouping utilities
│       ├── styles.css            # Custom CSS design system
│       └── components/           # UI Components
│           ├── AnswerView.jsx    # Complete response view
│           ├── ConfidenceRing.jsx# SVG radial confidence indicator
│           ├── EvidenceCard.jsx  # Source chunk card with provenance
│           ├── EvidenceOverview.jsx # Grouped evidence summary
│           ├── Flow.jsx          # Propagation reasoning chain flow
│           └── History.jsx       # Historical queries sidebar
│
├── scripts/
│   ├── create_qdrant_indexes.py  # Sets up payload indices on Qdrant
│   ├── migrate_chroma_to_qdrant.py # Chroma to Qdrant migration utility
│   ├── sample_response.json      # Gold reference response contract
│   └── test_agent_store.py       # Persistence integration tests
│
└── data/                         # Local data volume (gitignored)
    ├── raw/                      # Immutable raw SEC HTML & CSVs
    ├── processed/                # Parsed filing sections
    ├── chunks/                   # Semantic chunks per filing
    ├── clusters/                 # Topic clusters & cluster head index
    ├── extracted/                # Structured entities & relations (JSON)
    ├── macro/                    # Daily FRED macroeconomic snapshots
    ├── market/                   # Daily yfinance market metrics
    └── news/                     # Daily raw & enriched news articles
```

---

## Quick Start Guide

### Prerequisites
- **Python**: 3.11+
- **Node.js**: 18+ (for frontend)
- **Docker & Docker Compose**: (v2.20+)
- **API Keys**:
  - [Groq API Key](https://console.groq.com/) and/or [Google Gemini API Key](https://aistudio.google.com/)
  - [FRED API Key](https://fred.stlouisfed.org/docs/api/api_key.html) (free)
  - [NewsAPI Key](https://newsapi.org/) (optional for live news)

---

### Environment Configuration

Create a `.env` file in the project root:

```ini
# ── Database (PostgreSQL) ──────────────────────────────────────────────────────
POSTGRES_USER=fintel
POSTGRES_PASSWORD=fintel_dev_password
POSTGRES_DB=fintel
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_SSLMODE=prefer

# ── Neo4j Knowledge Graph ──────────────────────────────────────────────────────
# For local Docker:
NEO4J_HOST=localhost
NEO4J_PORT=7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=fintel_graph_password
# For Neo4j AuraDB (cloud), uncomment and provide URI:
# NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io

# ── Vector Database (Qdrant / ChromaDB) ────────────────────────────────────────
# For ChromaDB (local Docker):
CHROMA_HOST=localhost
CHROMA_PORT=8000
CHROMA_COLLECTION=fintel_filings
# For Qdrant Cloud (optional):
# QDRANT_URL=https://xxxxxxxx.europe-west3-0.gcp.cloud.qdrant.io:6333
# QDRANT_API_KEY=your_qdrant_api_key

# ── LLM Extraction & Reasoning Keys ───────────────────────────────────────────
# Multi-key rotation (supports up to 5 keys per provider for high throughput)
GEMINI_API_KEY_1=AIzaSy...
GROQ_API_KEY_1=gsk_...
GROQ_MODEL=openai/gpt-oss-120b

# ── Real-Time Connectors ──────────────────────────────────────────────────────
FRED_API_KEY=your_fred_api_key
NEWS_API_KEY=your_news_api_key
EDGAR_USER_AGENT=FintelResearch admin@fintel-research.com

# ── API Service Settings ──────────────────────────────────────────────────────
FINTEL_API_KEY=your_optional_api_secret_key
ALLOWED_ORIGINS=http://localhost:5173,http://localhost:3000
RATE_LIMIT_PER_HOUR=30
MAX_CONCURRENT_JOBS=2
```

---

### Option A: Full Stack with Docker Compose

Start the infrastructure and services:

```bash
# 1. Start database, knowledge graph, and vector store
docker compose up -d postgres neo4j chromadb

# 2. Start the FastAPI backend API
docker compose up -d api

# 3. View container health and logs
docker compose ps
docker compose logs -f api
```

Now launch the frontend:

```bash
cd frontend
npm install
npm run dev
```

Visit **http://localhost:5173** to access the web application. The backend API is accessible at **http://localhost:8090** (Swagger documentation at **http://localhost:8090/docs**).

---

### Option B: Local Development Setup

If you prefer to run services natively without Docker containers:

#### 1. Setup Python Environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-api.txt
```

#### 2. Start Supporting Databases
Ensure PostgreSQL (port 5432) and Neo4j (port 7687) are running. Initialize PostgreSQL schemas:
```bash
# Apply schemas
psql -U fintel -d fintel -f db/init/schema.sql
psql -U fintel -d fintel -f db/init/02_agent_schema.sql
```

#### 3. Run FastAPI Backend
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8080 --reload
```

#### 4. Run React Frontend
```bash
cd frontend
npm install
npm run dev
```

---

## Data Pipeline Execution Guide

To run the complete data engineering pipeline from raw SEC filings to a populated Knowledge Graph:

```bash
# ── STEP 0: Section Extraction ────────────────────────────────────────────────
# Reads raw HTML in data/raw/filings/ and outputs structured Item sections
python src/pipeline/process_filings.py

# ── STEP 1: Semantic Chunking ─────────────────────────────────────────────────
# Splits sections into topic-coherent chunks with 2-sentence overlap
python src/pipeline/chunker.py

# ── STEP 2: Vector Embedding ──────────────────────────────────────────────────
# Computes embeddings and indexes into ChromaDB / Qdrant
python src/pipeline/embedder.py

# ── STEP 3: Topic Clustering ──────────────────────────────────────────────────
# Runs UMAP dimensionality reduction + HDBSCAN clustering; extracts Cluster Heads
python src/pipeline/clusterer.py

# ── STEP 4: Entity & Relationship Extraction ──────────────────────────────────
# Sends high-value chunks to LLM rotation (Gemini + Groq) with checkpointing
python src/pipeline/extractor.py --resume

# ── STEP 5: Knowledge Graph Construction ──────────────────────────────────────
# Loads extracted entities, relationships, risks, and inputs into Neo4j
python src/pipeline/graph_loader.py

# ── STEP 6: Connector Signals Ingestion ────────────────────────────────────────
# Ingests live macro indicators, market price moves, and news into Neo4j
python src/connectors/macro_connector.py
python src/connectors/market_connector.py
python src/connectors/news_connector.py
python src/pipeline/connector_graph_loader.py
```

---

## Live Connectors (Macro, Market & News)

FIntel continuously connects real-world financial signals with fundamental filings:

| Connector | Source | Extracted Signals | Graph Node / Edges |
|-----------|--------|-------------------|-------------------|
| **Macro Connector** | FRED API & yfinance | Fed Funds, 10Y/2Y Yield Curves, CPI, PCE, PPI, GDP, WTI/Brent, Natural Gas, Industrial Metals | `(:MacroSignal)`, `(:Input)` |
| **Market Connector** | yfinance | 52-week High/Low context, Volume Surges, Sector-Relative Strength, Form 4 Insider Trades | `(:MarketSignal)`, `(:InsiderTrade)` |
| **News Connector** | NewsAPI & RSS | Entity-linked breaking articles, severity scoring, urgency flags | `(:NewsArticle)-[:MENTIONS]->(:Company)` |

Run connectors anytime to pull current data:
```bash
# Pull today's macro indicators
python src/connectors/macro_connector.py

# Pull daily market prices, volume metrics, and insider filings
python src/connectors/market_connector.py

# Pull and enrich financial news articles
python src/connectors/news_connector.py
```

---

## Querying the Agent

### Interactive Web UI
Open **http://localhost:5173** and enter any natural-language institutional research question. Example questions:
- *"How exposed is Amazon to rising fuel and logistics costs, and has it disclosed any mitigation strategy?"*
- *"Which companies disclose significant supply-chain exposure to China?"*
- *"How would a disruption in Chinese lithium supply chains cascade through battery suppliers to affect automakers?"*
- *"What caused margin compression at ExxonMobil, and how do current oil prices affect forward outlook?"*

Analysts can inspect the **Propagation Chain Flow**, review **Contradictions** between sources, examine **Evidence Provenance**, and explore **Follow-Up Questions**.

---

### Command-Line Query Runner

Execute queries directly from the terminal with full live logging:

```bash
python run_agent_query.py "How would a disruption in Chinese lithium supply chains cascade through battery suppliers to automakers?" 2 5
```
*Arguments: `query` (string), `max_reflection_loops` (default: 2), `k_per_hop` (default: 5).*

---

### REST API Endpoints

The FastAPI server provides asynchronous query execution:

#### 1. Submit Query
```http
POST /query
Content-Type: application/json
X-API-Key: your_optional_api_key

{
  "query": "How would a disruption in Chinese lithium supply chains cascade through battery suppliers to automakers?",
  "max_reflection_loops": 2,
  "k_per_hop": 5
}
```
**Response (200 OK):**
```json
{
  "query_id": "8488e146-5f36-4c4c-b5eb-59e557eeaa95",
  "status": "pending"
}
```

#### 2. Poll Query Status & Results
```http
GET /queries/8488e146-5f36-4c4c-b5eb-59e557eeaa95
X-API-Key: your_optional_api_key
```
**Response (when complete):**
```json
{
  "id": "8488e146-5f36-4c4c-b5eb-59e557eeaa95",
  "query": "How would a disruption in Chinese lithium supply chains cascade...",
  "status": "done",
  "confidence": 0.82,
  "stopped_reason": "synthesized",
  "reflection_count": 0,
  "answer": "A disruption in Chinese lithium supply chains would likely propagate through tier-1 battery cell manufacturers...",
  "reasoning_chain": "lithium supply disruption -> constrained critical material inputs -> inflated battery cell assembly costs -> vehicle production curtailments",
  "sub_questions": [...],
  "evidence": [...],
  "contradictions": [],
  "gaps": [],
  "limiting_factors": [
    "Evidence is derived from corporate SEC filings (10-Ks) rather than real-time spot commodity feeds.",
    "Filings do not provide quantitative transmission elasticities for exact disruption percentages."
  ],
  "citations": [
    { "type": "vector", "chunk_id": "GM_10K_2022-02-02_1A_004" },
    { "type": "graph", "result_type": "propagation" }
  ],
  "follow_up_questions": [
    "What are the quantitative transmission elasticities for lithium disruptions on battery margins?",
    "What domestic alternative sourcing options are automakers actively contracting?"
  ]
}
```

#### 3. List Past Queries
```http
GET /queries?limit=20&offset=0
```

#### 4. Health Check
```http
GET /health
```
**Response:** `{"postgres": true}`

---

## Evaluation & Benchmarking

### Retrieval Benchmark (Recall@K, MRR, NDCG)
Evaluate retrieval accuracy across 10 specialized financial query categories (company risk, supply chain, propagation, macro impact, competitor analysis, geographic exposure, etc.):

```bash
# Run full retrieval benchmark suite
python src/retrieval/test_retrieval.py

# Run quick 5-query validation
python src/retrieval/test_retrieval.py --quick

# Benchmark specific category
python src/retrieval/test_retrieval.py --category supply_chain
```
*Evaluates: Recall@5, Precision@5, Mean Reciprocal Rank (MRR), NDCG@5, and End-to-End Latency.*

---

### Empirical Propagation Backtesting
Test the graph risk propagation engine against documented historical disruptions:

```bash
# Run historical disruption backtest
python src/agents/analytics/backtest_propagation.py

# Dry-run validation (statistical and report logic only)
python src/agents/analytics/backtest_propagation.py --dry-run
```

**Backtested Events**:
1. **2021 Suez Canal Blockage** (`Geography: egypt`): Evaluates supply chain congestion and shipping delay impacts on retail and automotive manufacturers.
2. **2022 Shanghai COVID Lockdown** (`Geography: china`): Measures manufacturing and export halts across technology hardware and industrials.
3. **2018 Section 232 Steel & Aluminum Tariffs** (`Input: steel`): Tests input cost inflation propagation to automotive and equipment manufacturers.
4. **2021 Global Semiconductor Shortage Escalation** (`Input: semiconductors`): Evaluates production guidance cuts across automakers.
5. **2022 McDonald's Russia Market Exit** (`Geography: russia`): Verifies corporate geopolitical risk disclosures against market exit impacts.

---

### Database Persistence Integration Tests
Verify transactional persistence across the 6 normalized PostgreSQL agent tables:

```bash
python scripts/test_agent_store.py
```

---

## Data Contracts & Database Schemas

### Relational Schema (PostgreSQL)

```sql
-- Core query execution row
CREATE TABLE agent_queries (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query               TEXT NOT NULL,
    max_reflection_loops INTEGER,
    k_per_hop           INTEGER,
    answer              TEXT,
    reasoning_chain     TEXT,
    confidence          DOUBLE PRECISION,
    follow_up_questions JSONB NOT NULL DEFAULT '[]',
    citations           JSONB NOT NULL DEFAULT '[]',
    reflection_count    INTEGER NOT NULL DEFAULT 0,
    stopped_reason      VARCHAR(20) NOT NULL,
    status              VARCHAR(20) NOT NULL DEFAULT 'pending',
    error_message       TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Normalized child tables linked via foreign key ON DELETE CASCADE:
--   • agent_sub_questions  (query_id, sub_question_id, text, retrieval_focus)
--   • agent_evidence       (query_id, evidence_id, source jsonb, text, reliability, recency, relevance, confidence)
--   • agent_contradictions (query_id, evidence_ids, description, resolution)
--   • agent_gaps           (query_id, sub_question_id, description)
--   • agent_hypotheses     (query_id, statement, confidence, supporting_evidence_ids, limiting_factors)
```

---

### Knowledge Graph Schema (Neo4j)

```
Nodes:
  (:Company {ticker, name, sector})
  (:Person {person_id, name, role})
  (:Risk {risk_id, category, description})
  (:Input {input_id, name, type})
  (:Geography {geo_id, name})
  (:Event {event_id, description, date})
  (:FilingChunk {chunk_id, ticker, filing_date, section_id})
  (:NewsArticle {article_id, title, url, published_date, urgency})
  (:MacroSignal {signal_id, indicator, value, fetch_date})
  (:MarketSignal {signal_id, ticker, price, volume_ratio, fetch_date})
  (:InsiderTrade {trade_id, ticker, insider_name, shares, trade_type})

Relationships:
  (:Company)-[:SUPPLIES_TO {percentage, criticality}]->(:Company)
  (:Company)-[:DEPENDS_ON]->(:Input)
  (:Company)-[:EXPOSED_TO]->(:Geography)
  (:Company)-[:FACES_RISK]->(:Risk)
  (:Company)-[:COMPETES_WITH]->(:Company)
  (:Company)-[:SOURCED_FROM]->(:Geography)
  (:Event)-[:IMPACTED]->(:Company)
  (:NewsArticle)-[:MENTIONS]->(:Company)
  (:MacroSignal)-[:INFLUENCES]->(:Input)
```

---

## Design Philosophy & Rigor

1. **Explicit Source Trust Hierarchy**:
   Every piece of retrieved evidence is weighted by its provenance (`config.SOURCE_TRUST`):
   ```python
   SOURCE_TRUST = {
       "sec_filing"    : 1.00,  # Official regulatory disclosures
       "company_ir"    : 0.95,  # Investor relations releases
       "bloomberg"     : 0.90,  # Top-tier financial press
       "reuters"       : 0.90,
       "wsj"           : 0.85,
       "market_data"   : 0.85,  # Real-time exchange prices
       "macro_data"    : 0.75,  # Federal Reserve series
       "newsapi"       : 0.65,  # Aggregated news
       "reddit"        : 0.30,  # Unverified social sentiment
   }
   ```

2. **Look-Ahead Bias Elimination & Embargo Standards**:
   When training or evaluating quantitative models on financial data, random cross-validation leaks future information into the past. FIntel employs **strict chronological splits with 20-trading-day embargo windows** between train, validation, and test periods.

3. **Honest Boundary Identification**:
   In high-stakes institutional finance, knowing what the model *cannot* prove is as critical as knowing what it can. FIntel explicitly identifies:
   - **Gaps**: Sub-questions that the available corpus could not answer.
   - **Contradictions**: Direct disputes between regulatory filings and breaking news.
   - **Limiting Factors**: Real-world caveats (e.g. static supply chain snapshots, missing spot quotes).

---

## License

This repository is licensed under the Apache 2.0 License. See `LICENSE` for details.
