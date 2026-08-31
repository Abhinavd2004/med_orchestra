"""Qdrant retrieval for the offline RAG layer.

retrieve() embeds `query` with embed_text() (BioBERT sentence
embeddings — see embeddings.py) and returns the top_k nearest chunks
from the "medorchestrate_kb" Qdrant collection (see ingest.py), in the
same {source, doc_id, page, chunk_length, text} shape ingest.py wrote,
plus a "score" (Qdrant's raw cosine similarity — retriever-stage
relevance, not the answer-relevance reranker.py computes afterwards).
"""

from backend.rag.embeddings import embed_text
from backend.rag.ingest import COLLECTION_NAME, get_qdrant_client


def retrieve(query: str, top_k: int = 10) -> list[dict]:
    client = get_qdrant_client()
    query_vector = embed_text(query)
    response = client.query_points(
        collection_name=COLLECTION_NAME, query=query_vector, limit=top_k
    )

    results = []
    for point in response.points:
        item = dict(point.payload)
        item["score"] = point.score
        results.append(item)
    return results
