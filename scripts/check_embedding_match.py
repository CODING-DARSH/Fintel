"""
Check that FastEmbed's bge-base vectors match the sentence-transformers (torch)
vectors your Qdrant index was built with. Run this ONCE before switching the API.

Needs both libraries and your Qdrant settings, so run it in the pipeline image:

  docker compose run --rm --no-deps -v "${PWD}/scripts:/app/scripts" pipeline \
      sh -c "pip install fastembed && python scripts/check_embedding_match.py"

PASS means: every query's two vectors have cosine similarity >= 0.999 and the
top-10 Qdrant hits are (almost) identical. If it fails, do not deploy the
FastEmbed version against the existing index; re-embed with FastEmbed instead.
"""
import os
import sys

import numpy as np
from dotenv import load_dotenv

load_dotenv()

MODEL = "BAAI/bge-base-en-v1.5"
COLLECTION = "chunks"
COS_MIN = 0.999
OVERLAP_MIN = 9  # of the top 10

QUERIES = [
    "What are Amazon's main business risks?",
    "What supply chain risks does Amazon disclose?",
    "What cybersecurity risks does Amazon disclose?",
    "Which companies are exposed to fuel cost risk?",
    "Which pharma companies face regulatory risk?",
    "How would rising fuel prices affect Amazon?",
    "Who are the key executives at Microsoft?",
    "Which companies have significant China exposure?",
    "What caused margin compression at energy companies?",
    "How do rising interest rates affect tech companies?",
]


def cosine(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    from fastembed import TextEmbedding
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer

    torch_model = SentenceTransformer(MODEL)
    fast_model = TextEmbedding(model_name=MODEL)
    qdrant = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=60)

    worst_cos, worst_overlap, failures = 1.0, 10, 0
    print(f"{'cosine':>8} {'top10 overlap':>14}  query")
    for q in QUERIES:
        v_torch = torch_model.encode([q], show_progress_bar=False)[0]
        v_fast = next(iter(fast_model.embed([q])))
        cos = cosine(v_torch, v_fast)

        def top(v):
            res = qdrant.query_points(COLLECTION, query=[float(x) for x in v], limit=10, with_payload=False)
            return [p.id for p in res.points]

        overlap = len(set(top(v_torch)) & set(top(v_fast)))
        worst_cos, worst_overlap = min(worst_cos, cos), min(worst_overlap, overlap)
        ok = cos >= COS_MIN and overlap >= OVERLAP_MIN
        failures += 0 if ok else 1
        print(f"{cos:8.5f} {overlap:>10}/10  {'ok ' if ok else 'BAD'} {q}")

    print(f"\nworst cosine {worst_cos:.5f}, worst overlap {worst_overlap}/10")
    if failures:
        print(f"FAIL: {failures} of {len(QUERIES)} queries differ. Do not switch yet.")
        sys.exit(1)
    print("PASS: FastEmbed matches the stored vectors. Safe to switch the API.")


if __name__ == "__main__":
    main()