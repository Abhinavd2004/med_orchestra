"""Cross-encoder reranking for the RAG retrieval layer.

Reranker choice: a cross-encoder model ("cross-encoder/ms-marco-MiniLM-
L-6-v2", via sentence-transformers' CrossEncoder), not an LLM call.

Why a cross-encoder over an LLM-based reranker (e.g. asking Gemini to
score each candidate 0-1): a cross-encoder jointly encodes each
(query, passage) pair through one transformer and scores their
relevance directly — a real answer-relevance signal, distinct from
retriever.py's cosine similarity between two independently-encoded
embeddings. It also runs locally with no API key, no network
dependency per query, no per-call cost, and is deterministic — all
useful properties for a retrieve-then-rerank step that other agents
(including one in this same pipeline) already depend on Gemini for.
This is standard practice for retrieve-then-rerank pipelines generally.

Honest trade-off: ms-marco-MiniLM-L-6-v2 is a general-domain model
(trained on MS MARCO passage ranking), not fine-tuned on biomedical
text. Swapping in a biomedical-specific cross-encoder, if a suitable
public one is identified later, is a drop-in change — just update
MODEL_NAME below; nothing else in this file or its caller changes.

The model's raw output is an unbounded relevance logit, not a 0-1
score, so it's squashed through a sigmoid to be comparable to
retriever.py's cosine scores and to rag_agent.py's 0-1 score threshold.
"""

import math

from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model: CrossEncoder | None = None


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(MODEL_NAME)
    return _model


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    """Rerank `candidates` (each a dict with at least a "text" key) by
    cross-encoder relevance to `query`.

    Returns the top_k candidates sorted descending, each with its
    original fields preserved but "score" overwritten by the
    (sigmoid-squashed) cross-encoder relevance score — this replaces,
    not supplements, whatever score retriever.py's cosine similarity
    gave it.
    """
    if not candidates:
        return []

    model = _get_model()
    pairs = [(query, candidate["text"]) for candidate in candidates]
    raw_scores = model.predict(pairs)

    reranked = []
    for candidate, raw_score in zip(candidates, raw_scores):
        item = dict(candidate)
        item["score"] = _sigmoid(float(raw_score))
        reranked.append(item)

    reranked.sort(key=lambda item: item["score"], reverse=True)
    return reranked[:top_k]
