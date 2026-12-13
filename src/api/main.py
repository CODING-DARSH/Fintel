import hmac
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("api")

# ── Deployment settings (all from environment, never hard-coded) ─────────────
# FINTEL_API_KEY       If set, every route except /health needs header X-API-Key.
#                      Note: a key baked into a browser app is visible to anyone
#                      who opens dev tools. It stops casual abuse, not a
#                      determined one — the rate limit below is the real guard.
# ALLOWED_ORIGINS      Comma-separated frontend origins allowed by CORS.
# RATE_LIMIT_PER_HOUR  Max POST /query per client IP per hour.
# MAX_CONCURRENT_JOBS  Max orchestrator runs at once (each loads models and
#                      burns LLM quota; this also protects server memory).
API_KEY = os.getenv("FINTEL_API_KEY", "")
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5173").split(",") if o.strip()]
RATE_LIMIT_PER_HOUR = int(os.getenv("RATE_LIMIT_PER_HOUR", "10"))
MAX_CONCURRENT_JOBS = int(os.getenv("MAX_CONCURRENT_JOBS", "2"))

_rate_lock = threading.Lock()
_hits: dict[str, deque] = defaultdict(deque)
_jobs_lock = threading.Lock()
_jobs_running = 0


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not API_KEY:
        log.warning("FINTEL_API_KEY is not set — the API is open to anyone who can reach it")
    if "*" in ALLOWED_ORIGINS:
        log.warning("ALLOWED_ORIGINS contains '*' — any website can call this API from a browser")
    try:
        from db.agent_store import fail_stale_queries

        fixed = fail_stale_queries()
        if fixed:
            log.info(f"Marked {fixed} interrupted quer{'y' if fixed == 1 else 'ies'} as error")
    except Exception:
        log.exception("Could not clean up interrupted queries at startup")
    yield


app = FastAPI(title="Fintel Agent API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


def require_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if not API_KEY:
        return
    if not hmac.compare_digest(x_api_key or "", API_KEY):
        raise HTTPException(status_code=401, detail="Missing or invalid API key")


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _check_rate_limit(ip: str) -> None:
    now = time.time()
    with _rate_lock:
        window = _hits[ip]
        while window and now - window[0] > 3600:
            window.popleft()
        if len(window) >= RATE_LIMIT_PER_HOUR:
            wait_min = max(1, int((3600 - (now - window[0])) // 60) + 1)
            raise HTTPException(
                status_code=429,
                detail=f"Limit of {RATE_LIMIT_PER_HOUR} questions per hour reached. Try again in about {wait_min} min.",
            )
        window.append(now)


class QueryRequest(BaseModel):
    query: str = Field(min_length=5, max_length=1000)
    max_reflection_loops: int = Field(default=2, ge=0, le=4)
    k_per_hop: int = Field(default=5, ge=1, le=10)


class QuerySubmitResponse(BaseModel):
    query_id: str
    status: str


def _run_query_job(query_id: str, query: str, max_reflection_loops: int, k_per_hop: int):
    """
    Runs in the background (FastAPI's BackgroundTasks — same process,
    after the HTTP response has already gone out). Not a real task
    queue: fine for single-instance/low-concurrency use. A query running
    when the process restarts is marked as an error at next startup
    (see fail_stale_queries) instead of hanging forever.
    """
    global _jobs_running
    from db.agent_store import mark_query_running, complete_query, mark_query_error

    try:
        mark_query_running(query_id)

        from src.pipeline.extractor import call_llm
        from src.agents.orchestrator import run
        from src.agents.models.contract import OrchestratorRequest

        request = OrchestratorRequest(
            query=query,
            max_reflection_loops=max_reflection_loops,
            k_per_hop=k_per_hop,
        )
        log.info(f"[{query_id}] Running orchestrator for: {query!r}")
        response = run(request, call_llm)

        ok = complete_query(query_id, response)
        if ok:
            log.info(f"[{query_id}] complete")
        else:
            log.error(f"[{query_id}] orchestrator finished but complete_query() failed to persist")
            mark_query_error(query_id, "The answer was produced but could not be saved. Try again.")

    except Exception as e:
        log.exception(f"[{query_id}] job failed")
        mark_query_error(query_id, str(e))
    finally:
        with _jobs_lock:
            _jobs_running = max(0, _jobs_running - 1)


@app.post("/query", response_model=QuerySubmitResponse, dependencies=[Depends(require_key)])
def submit_query(req: QueryRequest, request: Request, background_tasks: BackgroundTasks):
    global _jobs_running
    from db.agent_store import create_pending_query

    _check_rate_limit(_client_ip(request))

    with _jobs_lock:
        if _jobs_running >= MAX_CONCURRENT_JOBS:
            raise HTTPException(
                status_code=503,
                detail="The agent is busy with other questions. Try again in a minute.",
            )
        _jobs_running += 1

    query_id = create_pending_query(req.query, req.max_reflection_loops, req.k_per_hop)
    if query_id is None:
        with _jobs_lock:
            _jobs_running = max(0, _jobs_running - 1)
        raise HTTPException(status_code=503, detail="Database not reachable — could not create query")

    background_tasks.add_task(
        _run_query_job, query_id, req.query, req.max_reflection_loops, req.k_per_hop
    )
    return QuerySubmitResponse(query_id=query_id, status="pending")


@app.get("/queries/{query_id}", dependencies=[Depends(require_key)])
def get_query(query_id: str):
    from db.agent_store import get_response

    result = get_response(query_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Query not found")
    return result


@app.get("/queries", dependencies=[Depends(require_key)])
def list_queries_endpoint(limit: int = 50, offset: int = 0):
    from db.agent_store import list_queries

    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    return {"queries": list_queries(limit=limit, offset=offset)}


@app.get("/health")
def health():
    from src.db.database import db_available

    return {"postgres": db_available()}