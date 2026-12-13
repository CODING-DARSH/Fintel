# =============================================================================
# scripts/test_agent_store.py
# =============================================================================
# Smoke test for src/db/agent_store.py — no LLM call, no live orchestrator
# run. Loads scripts/sample_response.json (the real example response),
# validates it against the actual OrchestratorResponse/OrchestratorRequest
# pydantic models (this alone catches any schema drift), then round-trips
# it through save_response() -> get_response() -> list_queries() against
# whatever Postgres DB_URL currently resolves to.
#
# Run from the project root:
#   python scripts/test_agent_store.py
#
# Expected: prints a new query_id, then the read-back answer/hypothesis/
# evidence count, then confirms it shows up in list_queries(). Any
# mismatch or exception means something's wrong before we build the API
# layer on top of this.
# =============================================================================

import json
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("test_agent_store")

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents.models.contract import OrchestratorRequest, OrchestratorResponse
from db.agent_store import save_response, get_response, list_queries
from src.db.database import db_available


def main():
    fixture_path = Path(__file__).parent / "sample_response.json"
    with open(fixture_path) as f:
        raw = json.load(f)

    # Validates the fixture against the REAL contract — if this fails,
    # the fixture (or the contract) has drifted, and that's worth knowing
    # before touching the DB at all.
    response = OrchestratorResponse(**raw)
    log.info(f"Fixture validates as OrchestratorResponse OK: {len(response.evidence)} evidence, "
              f"{len(response.sub_questions)} sub-questions, hypothesis={'yes' if response.hypothesis else 'no'}")

    request = OrchestratorRequest(query=response.query, max_reflection_loops=2, k_per_hop=5)

    log.info("Checking DB connectivity...")
    if not db_available():
        log.error(
            "Postgres not reachable. Check that .env has POSTGRES_HOST pointing "
            "at your Neon host (not localhost) and that config.py picks it up — "
            "run: python -c \"from config import DB_URL; print(DB_URL)\" and "
            "confirm it shows your Neon hostname."
        )
        sys.exit(1)
    log.info("DB reachable.")

    log.info("Calling save_response()...")
    query_id = save_response(request, response)
    if query_id is None:
        log.error("save_response returned None — write failed. Check logs above for the DB error.")
        sys.exit(1)
    log.info(f"Saved. query_id = {query_id}")

    log.info("Calling get_response() to read it back...")
    readback = get_response(query_id)
    if readback is None:
        log.error(f"get_response({query_id}) returned None — row not found after insert?")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("READ-BACK CHECK")
    print("=" * 70)
    print("query:           ", readback["query"][:80], "...")
    print("answer:          ", readback["answer"][:80], "...")
    print("confidence:      ", readback["confidence"])
    print("stopped_reason:  ", readback["stopped_reason"])
    print("evidence rows:   ", len(readback["evidence"]))
    print("sub_question rows:", len(readback["sub_questions"]))
    print("hypothesis:      ", "present" if readback["hypothesis"] else "MISSING")

    # The one check that actually matters most: chunk_id came back byte-exact.
    original_chunk_ids = sorted(
        ev.source.chunk_id for ev in response.evidence if ev.source.chunk_id
    )
    readback_chunk_ids = sorted(
        ev["source"]["chunk_id"] for ev in readback["evidence"]
        if ev["source"].get("chunk_id")
    )
    print("\nchunk_id preservation check:")
    print("  original: ", original_chunk_ids)
    print("  read-back:", readback_chunk_ids)
    assert original_chunk_ids == readback_chunk_ids, "chunk_id MISMATCH — proof-chunk lookup would break!"
    print("  MATCH — chunk_ids preserved byte-exact.")

    log.info("Calling list_queries() to confirm it shows up in history...")
    recent = list_queries(limit=5)
    found = any(r["id"] == query_id for r in recent)
    print(f"\nAppears in list_queries(): {'YES' if found else 'NO — PROBLEM'}")

    print("\n" + "=" * 70)
    print("ALL CHECKS PASSED" if found else "SOMETHING FAILED — see above")
    print("=" * 70)


if __name__ == "__main__":
    main()