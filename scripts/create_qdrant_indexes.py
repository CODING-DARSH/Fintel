import os
import logging
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")
log = logging.getLogger(__name__)

QDRANT_URL     = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")


def main():
    from qdrant_client import QdrantClient
    from qdrant_client.models import PayloadSchemaType

    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    indexes = [
        ("ticker", PayloadSchemaType.KEYWORD),
        ("section_id", PayloadSchemaType.KEYWORD),
        ("filing_type", PayloadSchemaType.KEYWORD),
        ("cluster_id", PayloadSchemaType.INTEGER),
    ]

    for field_name, schema_type in indexes:
        try:
            client.create_payload_index(
                collection_name="chunks",
                field_name=field_name,
                field_schema=schema_type,
            )
            log.info(f"Created index on chunks.{field_name} ({schema_type})")
        except Exception as e:
            log.warning(f"chunks.{field_name}: {e}")

    try:
        client.create_payload_index(
            collection_name="cluster_heads",
            field_name="cluster_id",
            field_schema=PayloadSchemaType.INTEGER,
        )
        log.info("Created index on cluster_heads.cluster_id")
    except Exception as e:
        log.warning(f"cluster_heads.cluster_id: {e}")

    print("\nDone. Indexes created (or already existed).")


if __name__ == "__main__":
    main()