-- =============================================================================
-- db/init/02_agent_schema.sql — Agent query/response persistence
-- =============================================================================
-- Runs automatically on first `docker compose up` (alongside 01/schema.sql)
-- when the postgres volume is empty. Never runs again unless you
-- `docker compose down -v`.
--
-- WHY THIS FILE EXISTS
-- Every field here is a direct mirror of src/agents/models/contract.py's
-- OrchestratorResponse tree (SubQuestion, Evidence, SourceRef, Contradiction,
-- Gap, Hypothesis). Nothing is renamed or reshaped — if contract.py changes,
-- this schema should change with it, field for field, so the API layer
-- never needs to translate between "what the orchestrator returns" and
-- "what the DB stores."
--
-- WHY jsonb FOR SourceRef (evidence.source, citations column)
-- SourceRef is polymorphic: type="vector" populates chunk_id/filing_id and
-- leaves result_type/chunks empty; type="graph" does the reverse, and for
-- propagation results even chunk_id is null with multiple ids in `chunks`
-- instead. Modeling that as fixed columns means half of them are always
-- NULL. One jsonb column keeps every shape queryable (Postgres indexes
-- into jsonb fine) without the wasted nullable columns.
--
-- CRITICAL: chunk_id / filing_id PRESERVATION
-- These strings (e.g. "GM_10K_2022-02-02_1A_004") are the exact,
-- deterministic IDs the chunker/embedder use as the primary key inside
-- Chroma. The frontend uses them as a "show me this exact proof chunk"
-- lookup key. They must never be normalized, trimmed, cased, or otherwise
-- mutated on the way in — stored and returned byte-for-byte as the
-- orchestrator produced them. evidence.text is stored UNTRUNCATED (see
-- contract.py's own comment: "future UI will need to show it verbatim"),
-- so the frontend can render proof chunks straight from Postgres without
-- a live Chroma round-trip on every page load — chunk_id is there for
-- cross-referencing back to Chroma, not as the only copy of the text.

-- ── Queries (one row per orchestrator run) ──────────────────────────────────────
CREATE TABLE IF NOT EXISTS agent_queries (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query            TEXT        NOT NULL,
    max_reflection_loops INTEGER,
    k_per_hop        INTEGER,

    -- synthesis output
    answer           TEXT,
    reasoning_chain  TEXT,
    confidence       DOUBLE PRECISION,
    follow_up_questions JSONB   NOT NULL DEFAULT '[]',
    citations        JSONB      NOT NULL DEFAULT '[]',  -- list[SourceRef]

    reflection_count INTEGER    NOT NULL DEFAULT 0,
    stopped_reason   VARCHAR(20) NOT NULL DEFAULT 'not_run'
                     CHECK (stopped_reason IN
                        ('synthesized', 'max_reflections', 'no_new_evidence', 'not_run')),

    -- job lifecycle — orchestrator runs are slow (multi-hop + reflection
    -- loops + LLM calls), so the API layer runs this as a background job
    -- and polls status rather than blocking an HTTP request
    status           VARCHAR(20) NOT NULL DEFAULT 'pending'
                     CHECK (status IN ('pending', 'running', 'done', 'error')),
    error_message    TEXT,

    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at     TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_agent_queries_created_at ON agent_queries(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_agent_queries_status     ON agent_queries(status);
-- citations is queried by chunk_id when the frontend jumps straight to
-- "which past answers cited this chunk" — GIN makes that a real index hit
CREATE INDEX IF NOT EXISTS idx_agent_queries_citations_gin ON agent_queries USING GIN (citations);


-- ── Sub-questions (decomposition step) ──────────────────────────────────────────
CREATE TABLE IF NOT EXISTS agent_sub_questions (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_id         UUID        NOT NULL REFERENCES agent_queries(id) ON DELETE CASCADE,
    sub_question_id  VARCHAR(50) NOT NULL,   -- e.g. "sq1" — orchestrator's own id, kept as-is
    text             TEXT        NOT NULL,
    retrieval_focus  VARCHAR(50) NOT NULL,   -- "macro" | "filing" | "news" | "market" | ...
    CONSTRAINT uq_sub_question UNIQUE (query_id, sub_question_id)
);

CREATE INDEX IF NOT EXISTS idx_sub_questions_query_id ON agent_sub_questions(query_id);


-- ── Evidence (one row per Evidence object) ───────────────────────────────────────
CREATE TABLE IF NOT EXISTS agent_evidence (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_id         UUID        NOT NULL REFERENCES agent_queries(id) ON DELETE CASCADE,
    evidence_id      VARCHAR(50) NOT NULL,   -- e.g. "sq1_ev1" — orchestrator's own id
    sub_question_id  VARCHAR(50) NOT NULL,   -- e.g. "sq1" — matches agent_sub_questions.sub_question_id

    -- SourceRef, kept as one jsonb blob — see file header for why.
    -- Shape: {"type": "graph"|"vector", "chunk_id": str|null,
    --         "filing_id": str|null, "result_type": str|null, "chunks": [str,...]}
    source           JSONB       NOT NULL,

    text             TEXT        NOT NULL,   -- full chunk/summary text, UNTRUNCATED
    primary_entity   VARCHAR(50) NOT NULL,   -- ticker or entity name, e.g. "GM", "china"
    filing_dates     JSONB       NOT NULL DEFAULT '[]',

    reliability      DOUBLE PRECISION NOT NULL,
    recency          VARCHAR(20) NOT NULL,   -- a date string, or "current" for live signals
    relevance        DOUBLE PRECISION NOT NULL,
    confidence       DOUBLE PRECISION NOT NULL,

    CONSTRAINT uq_evidence UNIQUE (query_id, evidence_id)
);

CREATE INDEX IF NOT EXISTS idx_evidence_query_id       ON agent_evidence(query_id);
CREATE INDEX IF NOT EXISTS idx_evidence_sub_question    ON agent_evidence(query_id, sub_question_id);
CREATE INDEX IF NOT EXISTS idx_evidence_primary_entity  ON agent_evidence(primary_entity);
-- exact chunk_id lookup — this is the "show me this proof chunk" index.
-- Functional btree index on the jsonb field, not GIN, since lookups here
-- are always exact-match on one key, not containment queries.
CREATE INDEX IF NOT EXISTS idx_evidence_chunk_id
    ON agent_evidence ((source->>'chunk_id'));
CREATE INDEX IF NOT EXISTS idx_evidence_filing_id
    ON agent_evidence ((source->>'filing_id'));


-- ── Contradictions ────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS agent_contradictions (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_id         UUID        NOT NULL REFERENCES agent_queries(id) ON DELETE CASCADE,
    evidence_ids     JSONB       NOT NULL,   -- list[str] — evidence_id values, not FKs
                                              -- (evidence_id is only unique per-query,
                                              --  not globally, so this stays as data)
    description      TEXT        NOT NULL,
    resolution       TEXT
);

CREATE INDEX IF NOT EXISTS idx_contradictions_query_id ON agent_contradictions(query_id);


-- ── Gaps ──────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS agent_gaps (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    query_id         UUID        NOT NULL REFERENCES agent_queries(id) ON DELETE CASCADE,
    sub_question_id  VARCHAR(50) NOT NULL,
    description      TEXT        NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_gaps_query_id ON agent_gaps(query_id);


-- ── Hypothesis (1:1 with query — one hypothesis per run) ─────────────────────────
CREATE TABLE IF NOT EXISTS agent_hypotheses (
    query_id                 UUID PRIMARY KEY REFERENCES agent_queries(id) ON DELETE CASCADE,
    statement                TEXT NOT NULL,
    supporting_evidence_ids  JSONB NOT NULL DEFAULT '[]',  -- list[str] evidence_id values
    confidence               DOUBLE PRECISION NOT NULL,
    limiting_factors         JSONB NOT NULL DEFAULT '[]'   -- list[str]
);