import os
import sys
import uuid
import logging
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
log = logging.getLogger(__name__)

CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))

QDRANT_URL     = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

COLLECTIONS = ["chunks", "cluster_heads"]
BATCH_SIZE  = 50

CHUNK_ID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


def deterministic_id(chunk_id: str) -> str:
    return str(uuid.uuid5(CHUNK_ID_NAMESPACE, chunk_id))


def migrate_collection(chroma_client, qdrant_client, collection_name: str):
    from qdrant_client.models import Distance, VectorParams, PointStruct

    try:
        chroma_col = chroma_client.get_collection(name=collection_name)
    except Exception as e:
        log.warning(f"Chroma collection {collection_name!r} not found, skipping: {e}")
        return 0

    total = chroma_col.count()
    if total == 0:
        log.warning(f"Chroma collection {collection_name!r} is empty, skipping")
        return 0

    log.info(f"{collection_name}: {total} vectors to migrate")

    first_batch = chroma_col.get(limit=1, include=["embeddings"])
    vector_size = len(first_batch["embeddings"][0])
    log.info(f"{collection_name}: vector size = {vector_size}")

    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        log.info(f"{collection_name}: created in Qdrant")
    else:
        log.info(f"{collection_name}: already exists in Qdrant, upserting into it")

    migrated = 0
    offset = 0
    while offset < total:
        batch = chroma_col.get(
            limit=BATCH_SIZE,
            offset=offset,
            include=["embeddings", "documents", "metadatas"],
        )
        ids       = batch["ids"]
        vectors   = batch["embeddings"]
        documents = batch.get("documents") or [None] * len(ids)
        metadatas = batch.get("metadatas") or [{}] * len(ids)

        points = []
        for chunk_id, vector, doc, meta in zip(ids, vectors, documents, metadatas):
            payload = dict(meta or {})
            payload["chunk_id"] = chunk_id
            if doc is not None:
                payload["document"] = doc

            points.append(PointStruct(
                id=deterministic_id(chunk_id),
                vector=vector,
                payload=payload,
            ))

        qdrant_client.upsert(collection_name=collection_name, points=points)
        migrated += len(points)
        offset += BATCH_SIZE
        log.info(f"{collection_name}: {migrated}/{total} migrated")

    return migrated


def main():
    if not QDRANT_URL or not QDRANT_API_KEY:
        log.error("QDRANT_URL and QDRANT_API_KEY must be set in .env")
        sys.exit(1)

    import chromadb
    from qdrant_client import QdrantClient

    chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=180)

    log.info(f"Connected to local Chroma at {CHROMA_HOST}:{CHROMA_PORT}")
    log.info(f"Connected to Qdrant Cloud at {QDRANT_URL}")

    results = {}
    for name in COLLECTIONS:
        results[name] = migrate_collection(chroma_client, qdrant_client, name)

    print("\n" + "=" * 60)
    print("MIGRATION COMPLETE")
    print("=" * 60)
    for name, count in results.items():
        print(f"  {name:<15} {count} vectors migrated")


if __name__ == "__main__":
    main()