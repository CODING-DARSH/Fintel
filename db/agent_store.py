# =============================================================================
# src/db/agent_store.py — persist/read OrchestratorResponse in Postgres
# =============================================================================
# Pairs with db/init/02_agent_schema.sql. One function writes a full
# OrchestratorResponse across all 6 agent_* tables in a SINGLE transaction —
# a run is never left half-saved (evidence with no hypothesis, etc).
#
# Uses the same engine as src/db/database.py (config.DB_URL) — no new
# connection setup, no new env vars beyond what's already there.
#
# NOTE on chunk_id/filing_id: these are written exactly as they arrive on
# the SourceRef object — no .strip()/.upper()/reformatting. They're the
# frontend's lookup key back to the original Chroma chunk, so any mutation
# here silently breaks "show me this proof chunk" for that row forever.

import json
import logging
from typing import Optional
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from src.db.database import get_engine, db_available

log = logging.getLogger(__name__)


def _source_to_json(source) -> str:
    """SourceRef (pydantic model or plain dict) -> jsonb-ready JSON string."""
    if hasattr(source, "model_dump"):
        return json.dumps(source.model_dump())
    return json.dumps(source)


def _insert_children(conn, query_id, response) -> None:
    """
    Insert sub_questions/evidence/contradictions/gaps/hypothesis rows for
    one query_id. Shared by save_response() (one-shot insert, used by the
    test script) and complete_query() (fills in a row created earlier by
    create_pending_query(), used by the API's background-job flow) — same
    child-row logic either way, just a different parent-row path.
    """
    for sq in response.sub_questions:
        conn.execute(
            text("""
                INSERT INTO agent_sub_questions
                    (query_id, sub_question_id, text, retrieval_focus)
                VALUES (:query_id, :sub_question_id, :text, :retrieval_focus)
            """),
            {
                "query_id": query_id,
                "sub_question_id": sq.id,
                "text": sq.text,
                "retrieval_focus": sq.retrieval_focus,
            },
        )

    for ev in response.evidence:
        conn.execute(
            text("""
                INSERT INTO agent_evidence
                    (query_id, evidence_id, sub_question_id, source, text,
                     primary_entity, filing_dates, reliability, recency,
                     relevance, confidence)
                VALUES
                    (:query_id, :evidence_id, :sub_question_id, :source, :text,
                     :primary_entity, :filing_dates, :reliability, :recency,
                     :relevance, :confidence)
            """),
            {
                "query_id": query_id,
                "evidence_id": ev.id,
                "sub_question_id": ev.sub_question_id,
                "source": _source_to_json(ev.source),
                "text": ev.text,
                "primary_entity": ev.primary_entity,
                "filing_dates": json.dumps(ev.filing_dates),
                "reliability": ev.reliability,
                "recency": ev.recency,
                "relevance": ev.relevance,
                "confidence": ev.confidence,
            },
        )

    for c in response.contradictions:
        conn.execute(
            text("""
                INSERT INTO agent_contradictions
                    (query_id, evidence_ids, description, resolution)
                VALUES (:query_id, :evidence_ids, :description, :resolution)
            """),
            {
                "query_id": query_id,
                "evidence_ids": json.dumps(c.evidence_ids),
                "description": c.description,
                "resolution": c.resolution,
            },
        )

    for g in response.gaps:
        conn.execute(
            text("""
                INSERT INTO agent_gaps (query_id, sub_question_id, description)
                VALUES (:query_id, :sub_question_id, :description)
            """),
            {
                "query_id": query_id,
                "sub_question_id": g.sub_question_id,
                "description": g.description,
            },
        )

    if response.hypothesis is not None:
        h = response.hypothesis
        conn.execute(
            text("""
                INSERT INTO agent_hypotheses
                    (query_id, statement, supporting_evidence_ids,
                     confidence, limiting_factors)
                VALUES
                    (:query_id, :statement, :supporting_evidence_ids,
                     :confidence, :limiting_factors)
            """),
            {
                "query_id": query_id,
                "statement": h.statement,
                "supporting_evidence_ids": json.dumps(h.supporting_evidence_ids),
                "confidence": h.confidence,
                "limiting_factors": json.dumps(h.limiting_factors),
            },
        )


def save_response(request, response) -> Optional[str]:
    """
    Persist one OrchestratorRequest + OrchestratorResponse pair in a
    single INSERT (used by the test script / any one-shot caller that
    already has a finished response — not the async API flow, which
    uses create_pending_query() + complete_query() instead so a query_id
    exists to return to the client before the orchestrator finishes).

    Returns:
        The new agent_queries.id (str, UUID) on success, or None if the DB
        isn't reachable. Caller decides what to do on None — the pipeline's
        existing convention (see database.py) is to degrade gracefully,
        not raise, since a slow/unreachable DB shouldn't kill a query the
        user is actively waiting on.
    """
    if not db_available():
        log.warning("save_response: Postgres not reachable, response not persisted")
        return None

    engine = get_engine()
    try:
        with engine.begin() as conn:  # single transaction — all or nothing
            query_id = conn.execute(
                text("""
                    INSERT INTO agent_queries
                        (query, max_reflection_loops, k_per_hop,
                         answer, reasoning_chain, confidence,
                         follow_up_questions, citations,
                         reflection_count, stopped_reason, status, completed_at)
                    VALUES
                        (:query, :max_reflection_loops, :k_per_hop,
                         :answer, :reasoning_chain, :confidence,
                         :follow_up_questions, :citations,
                         :reflection_count, :stopped_reason, 'done', NOW())
                    RETURNING id
                """),
                {
                    "query": request.query,
                    "max_reflection_loops": request.max_reflection_loops,
                    "k_per_hop": request.k_per_hop,
                    "answer": response.answer,
                    "reasoning_chain": response.reasoning_chain,
                    "confidence": response.confidence,
                    "follow_up_questions": json.dumps(response.follow_up_questions),
                    "citations": json.dumps([
                        c.model_dump() if hasattr(c, "model_dump") else c
                        for c in response.citations
                    ]),
                    "reflection_count": response.reflection_count,
                    "stopped_reason": response.stopped_reason,
                },
            ).scalar_one()

            _insert_children(conn, query_id, response)

        log.info(f"save_response: persisted query_id={query_id}")
        return str(query_id)

    except OperationalError as e:
        log.error(f"save_response: DB error, response not persisted: {e}")
        return None


def create_pending_query(query: str, max_reflection_loops: int, k_per_hop: int) -> Optional[str]:
    """
    Insert a placeholder row with status='pending' BEFORE the orchestrator
    runs, so the API can hand the caller a query_id immediately (orchestrator
    runs take real time — seen up to several minutes with LLM rate limits —
    so the HTTP response can't just block until it's done). complete_query()
    or mark_query_error() fills this row in once the background job finishes.
    """
    if not db_available():
        log.warning("create_pending_query: Postgres not reachable")
        return None

    engine = get_engine()
    try:
        with engine.begin() as conn:
            query_id = conn.execute(
                text("""
                    INSERT INTO agent_queries
                        (query, max_reflection_loops, k_per_hop, status)
                    VALUES (:query, :max_reflection_loops, :k_per_hop, 'pending')
                    RETURNING id
                """),
                {
                    "query": query,
                    "max_reflection_loops": max_reflection_loops,
                    "k_per_hop": k_per_hop,
                },
            ).scalar_one()
        log.info(f"create_pending_query: created query_id={query_id}")
        return str(query_id)
    except OperationalError as e:
        log.error(f"create_pending_query: DB error: {e}")
        return None


def mark_query_running(query_id: str) -> None:
    if not db_available():
        return
    engine = get_engine()
    try:
        with engine.begin() as conn:
            conn.execute(
                text("UPDATE agent_queries SET status = 'running' WHERE id = :id"),
                {"id": query_id},
            )
    except OperationalError as e:
        log.error(f"mark_query_running: DB error: {e}")


def complete_query(query_id: str, response) -> bool:
    """
    Fill in a row created earlier by create_pending_query() once the
    orchestrator finishes — UPDATEs the parent row (not a fresh INSERT,
    since the row and its id already exist) and inserts the child rows
    via the same _insert_children() helper save_response() uses.
    """
    if not db_available():
        log.warning(f"complete_query: Postgres not reachable, query_id={query_id} not persisted")
        return False

    engine = get_engine()
    try:
        with engine.begin() as conn:
            conn.execute(
                text("""
                    UPDATE agent_queries SET
                        answer = :answer,
                        reasoning_chain = :reasoning_chain,
                        confidence = :confidence,
                        follow_up_questions = :follow_up_questions,
                        citations = :citations,
                        reflection_count = :reflection_count,
                        stopped_reason = :stopped_reason,
                        status = 'done',
                        completed_at = NOW()
                    WHERE id = :id
                """),
                {
                    "id": query_id,
                    "answer": response.answer,
                    "reasoning_chain": response.reasoning_chain,
                    "confidence": response.confidence,
                    "follow_up_questions": json.dumps(response.follow_up_questions),
                    "citations": json.dumps([
                        c.model_dump() if hasattr(c, "model_dump") else c
                        for c in response.citations
                    ]),
                    "reflection_count": response.reflection_count,
                    "stopped_reason": response.stopped_reason,
                },
            )
            _insert_children(conn, query_id, response)
        log.info(f"complete_query: filled in query_id={query_id}")
        return True
    except OperationalError as e:
        log.error(f"complete_query: DB error, query_id={query_id}: {e}")
        return False


def mark_query_error(query_id: str, error_message: str) -> None:
    if not db_available():
        return
    engine = get_engine()
    try:
        with engine.begin() as conn:
            conn.execute(
                text("""
                    UPDATE agent_queries SET
                        status = 'error',
                        error_message = :error_message,
                        completed_at = NOW()
                    WHERE id = :id
                """),
                {"id": query_id, "error_message": error_message[:2000]},
            )
    except OperationalError as e:
        log.error(f"mark_query_error: DB error: {e}")


def get_response(query_id: str) -> Optional[dict]:
    """
    Read back one full response, reassembled into the same shape as
    OrchestratorResponse.model_dump() — so the API layer can return it
    straight from the DB without knowing about the table split.
    """
    if not db_available():
        return None

    engine = get_engine()
    try:
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT * FROM agent_queries WHERE id = :id"),
                {"id": query_id},
            ).mappings().first()
            if row is None:
                return None

            sub_questions = conn.execute(
                text("""SELECT sub_question_id AS id, text, retrieval_focus
                        FROM agent_sub_questions WHERE query_id = :id"""),
                {"id": query_id},
            ).mappings().all()

            evidence = conn.execute(
                text("""SELECT evidence_id AS id, sub_question_id, source, text,
                               primary_entity, filing_dates, reliability, recency,
                               relevance, confidence
                        FROM agent_evidence WHERE query_id = :id"""),
                {"id": query_id},
            ).mappings().all()

            contradictions = conn.execute(
                text("""SELECT evidence_ids, description, resolution
                        FROM agent_contradictions WHERE query_id = :id"""),
                {"id": query_id},
            ).mappings().all()

            gaps = conn.execute(
                text("""SELECT sub_question_id, description
                        FROM agent_gaps WHERE query_id = :id"""),
                {"id": query_id},
            ).mappings().all()

            hyp = conn.execute(
                text("""SELECT statement, supporting_evidence_ids, confidence,
                               limiting_factors
                        FROM agent_hypotheses WHERE query_id = :id"""),
                {"id": query_id},
            ).mappings().first()

        return {
            "query": row["query"],
            "sub_questions": [dict(sq) for sq in sub_questions],
            "evidence": [dict(e) for e in evidence],
            "contradictions": [dict(c) for c in contradictions],
            "gaps": [dict(g) for g in gaps],
            "hypothesis": dict(hyp) if hyp else None,
            "answer": row["answer"],
            "reasoning_chain": row["reasoning_chain"],
            "citations": row["citations"],
            "confidence": row["confidence"],
            "follow_up_questions": row["follow_up_questions"],
            "reflection_count": row["reflection_count"],
            "stopped_reason": row["stopped_reason"],
            "status": row["status"],
            "error_message": row["error_message"],
            "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        }
    except OperationalError as e:
        log.error(f"get_response: DB error: {e}")
        return None


def list_queries(limit: int = 50, offset: int = 0) -> list[dict]:
    """Lightweight list for a history/sidebar view — no evidence payload."""
    if not db_available():
        return []

    engine = get_engine()
    try:
        with engine.connect() as conn:
            rows = conn.execute(
                text("""
                    SELECT id, query, answer, confidence, stopped_reason,
                           status, created_at
                    FROM agent_queries
                    ORDER BY created_at DESC
                    LIMIT :limit OFFSET :offset
                """),
                {"limit": limit, "offset": offset},
            ).mappings().all()
        return [
            {**dict(r), "id": str(r["id"]),
             "created_at": r["created_at"].isoformat() if r["created_at"] else None}
            for r in rows
        ]
    except OperationalError as e:
        log.error(f"list_queries: DB error: {e}")
        return []


def fail_stale_queries() -> int:
    """
    Background jobs run in-process (FastAPI BackgroundTasks), so a restart
    or redeploy silently kills any query that was 'pending' or 'running'.
    Call once at startup: those rows can never finish, so mark them as
    errors instead of leaving the UI polling forever. Returns rows fixed.
    """
    if not db_available():
        return 0
    engine = get_engine()
    try:
        with engine.begin() as conn:
            res = conn.execute(text("""
                UPDATE agent_queries SET
                    status = 'error',
                    error_message = 'Interrupted by a server restart. Submit the question again.',
                    completed_at = NOW()
                WHERE status IN ('pending', 'running')
            """))
        return res.rowcount or 0
    except OperationalError as e:
        log.error(f"fail_stale_queries: DB error: {e}")
        return 0