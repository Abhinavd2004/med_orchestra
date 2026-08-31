"""Manual smoke-test script for the offline RAG retrieval layer.

Embeds a fixed demo query and prints the top-5 retrieved chunks with
their scores and metadata, so a human can eyeball relevance. Not a
pytest suite (no test_* functions/assertions) — run it directly:

    python -m backend.rag.test_query

Requires backend/rag/ingest.py to have been run at least once against
the same Qdrant instance (local embedded store or server/cloud).
"""

from backend.rag.embeddings import embed_text
from backend.rag.ingest import COLLECTION_NAME, get_qdrant_client

QUERY = "headache dizziness MRI lesion"


def main() -> None:
    client = get_qdrant_client()
    query_vector = embed_text(QUERY)
    response = client.query_points(collection_name=COLLECTION_NAME, query=query_vector, limit=5)
    results = response.points

    print(f"Query: {QUERY!r}")
    print(f"Top {len(results)} results from {COLLECTION_NAME!r}:\n")

    for rank, hit in enumerate(results, start=1):
        payload = hit.payload
        preview = payload["text"]
        if len(preview) > 200:
            preview = preview[:200] + "..."
        print(
            f"#{rank}  score={hit.score:.4f}  doc_id={payload['doc_id']}  "
            f"source={payload['source']}  page={payload['page']}  "
            f"chunk_length={payload['chunk_length']}"
        )
        print(f"    {preview}\n")


if __name__ == "__main__":
    main()
