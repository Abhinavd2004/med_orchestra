"""RAG agent.

Turns ClinicalFindings (+ ImagingFindings, if present) into a natural-
language clinical query, retrieves top-10 candidate passages from the
offline biomedical knowledge base (backend/rag/retriever.py), reranks
them to the top-5 most relevant with a cross-encoder
(backend/rag/reranker.py — see that module for why a cross-encoder was
chosen over an LLM-based reranker), and returns RAGEvidence.

Fallback: if every reranked result scores below LOW_SCORE_THRESHOLD,
the query may have been too specific for this prototype's small corpus
(e.g. rare imaging phrasing or a long symptom+history list). One retry
is attempted with a simplified query built from just the top symptoms,
dropping history/imaging terms, before giving up and returning whatever
that second attempt produced.

run_rag() also accepts an optional query_override, used by
backend/agents/optimizer_agent.py to drive retrieval with its own
Gemini-refined query instead of this module's default symptom+history
(+imaging) construction. When query_override is given, this module's
own fallback-to-simplified-query step is skipped — the optimizer's
iterative refinement loop is itself a (better-informed) superset of
that fallback, so re-running it here would just undo the optimizer's
chosen strategy.
"""

from backend.models.schemas import ClinicalFindings, ImagingFindings, RAGEvidence
from backend.rag.reranker import rerank
from backend.rag.retriever import retrieve

RETRIEVE_TOP_K = 10
RERANK_TOP_K = 5

# If every reranked result scores below this, the query is treated as
# having failed to find good evidence and gets one simplified retry.
LOW_SCORE_THRESHOLD = 0.3

# When falling back, keep only this many top symptoms in the query.
FALLBACK_MAX_SYMPTOMS = 2


def _build_query(findings: ClinicalFindings, imaging: ImagingFindings | None) -> str:
    parts = list(findings.symptoms) + list(findings.history)
    if imaging is not None:
        parts += list(imaging.findings)
    return " ".join(parts).strip()


def _build_fallback_query(findings: ClinicalFindings) -> str:
    """A simplified, broader query: just the top symptoms, dropping
    history and imaging terms that may be too specific/rare for this
    prototype's small corpus."""
    return " ".join(findings.symptoms[:FALLBACK_MAX_SYMPTOMS]).strip()


def _to_evidence(results: list[dict]) -> RAGEvidence:
    return RAGEvidence(
        evidence=[
            {"text": item["text"], "source": item["source"], "score": item["score"]}
            for item in results
        ]
    )


async def run_rag(
    findings: ClinicalFindings,
    imaging: ImagingFindings | None,
    query_override: str | None = None,
) -> RAGEvidence:
    query = query_override if query_override is not None else _build_query(findings, imaging)
    if not query:
        return RAGEvidence(evidence=[])

    candidates = retrieve(query, top_k=RETRIEVE_TOP_K)
    results = rerank(query, candidates, top_k=RERANK_TOP_K)

    # Only a non-empty, uniformly-low-scoring result set triggers the
    # fallback — an empty result set means retrieval found nothing at
    # all, a different failure mode this prototype doesn't retry. Skipped
    # entirely when query_override is set (see module docstring).
    if (
        query_override is None
        and results
        and all(item["score"] < LOW_SCORE_THRESHOLD for item in results)
    ):
        fallback_query = _build_fallback_query(findings)
        if fallback_query and fallback_query != query:
            fallback_candidates = retrieve(fallback_query, top_k=RETRIEVE_TOP_K)
            fallback_results = rerank(fallback_query, fallback_candidates, top_k=RERANK_TOP_K)
            if fallback_results:
                results = fallback_results

    return _to_evidence(results)
