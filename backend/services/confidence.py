"""Confidence scoring.

Implements the shared confidence formula:

    C = w1 * S_rag + w2 * S_web + w3 * A

where:
  - S_rag: RAG retrieval signal — mean of rag.evidence[].score (the
    reranked cross-encoder scores from backend/rag/reranker.py; already
    top-k by the time they reach here, since backend/agents/rag_agent.py
    caps RAGEvidence at its RERANK_TOP_K items).
  - S_web: evidence-tier-weighted live/web signal — mean of each
    live.sources[] item's evidence_level weight (EVIDENCE_LEVEL_WEIGHTS
    below).
  - A: agreement between evidence streams — see _agreement()'s
    docstring for the exact heuristic and its documented limitation.

THRESHOLD (τ) = 0.65 is exported here as the single source of truth —
anything else that needs this threshold (the optimizer, the API layer)
must import THRESHOLD from this module rather than hardcoding 0.65.

PROTOTYPE WEIGHTS — NOT CLINICALLY VALIDATED. W1_RAG / W2_WEB /
W3_AGREEMENT, EVIDENCE_LEVEL_WEIGHTS, and CONFLICT_PENALTY below are
initial, reasonable-looking values, not derived from any clinical
validation study. They are explicit tuning targets for Phase 15's
evaluation harness and are expected to change once real evaluation
data exists.
"""

from backend.models.schemas import FusionResult, LiveEvidence, RAGEvidence

# PROTOTYPE WEIGHTS — NOT CLINICALLY VALIDATED. Tuning targets for
# Phase 15's evaluation harness. Must sum to 1.0 for C to stay in [0, 1]
# given S_rag, S_web, A are each already bounded to [0, 1].
W1_RAG = 0.4
W2_WEB = 0.3
W3_AGREEMENT = 0.3

THRESHOLD = 0.65

# PROTOTYPE — NOT CLINICALLY VALIDATED. A rough ordinal weighting of the
# evidence_level strings evidence_agent.py assigns via its own keyword
# heuristic — not a validated evidence-grading scale (see that module's
# docstring for the same caveat on the levels themselves).
EVIDENCE_LEVEL_WEIGHTS = {
    "high": 1.0,
    "moderate": 0.6,
    "low": 0.3,
}

# PROTOTYPE — NOT CLINICALLY VALIDATED. How much each flagged conflict
# subtracts from full agreement (1.0). At this value, 4+ conflicts
# drives agreement to 0.
CONFLICT_PENALTY = 0.25


def _s_rag(rag: RAGEvidence) -> float:
    """Mean of rag.evidence[].score. 0.0 if there is no RAG evidence at
    all — distinct from RAG evidence that merely scored low."""
    if not rag.evidence:
        return 0.0
    return sum(item.score for item in rag.evidence) / len(rag.evidence)


def _s_web(live: LiveEvidence) -> float:
    """Mean of each live source's evidence_level weight
    (EVIDENCE_LEVEL_WEIGHTS). 0.0 if there are no live sources at all."""
    if not live.sources:
        return 0.0
    weights = [EVIDENCE_LEVEL_WEIGHTS.get(source.evidence_level, 0.0) for source in live.sources]
    return sum(weights) / len(weights)


def _agreement(fusion: FusionResult) -> float:
    """Agreement heuristic: start at full agreement (1.0) and subtract
    CONFLICT_PENALTY for each item backend/agents/fusion_agent.py
    flagged in fusion.conflicts, floored at 0.0.

    This is a simple COUNT of explicitly-flagged conflicts — not a
    semantic check of whether fusion's top diagnosis is actually
    textually supported by both rag and live evidence. That stronger
    (and much fuzzier to implement and hand-verify in tests)
    alternative is a documented candidate future improvement, not
    implemented here.
    """
    return max(0.0, 1.0 - CONFLICT_PENALTY * len(fusion.conflicts))


def compute_confidence(rag: RAGEvidence, live: LiveEvidence, fusion: FusionResult) -> float:
    s_rag = _s_rag(rag)
    s_web = _s_web(live)
    agreement = _agreement(fusion)

    confidence = W1_RAG * s_rag + W2_WEB * s_web + W3_AGREEMENT * agreement
    return max(0.0, min(1.0, confidence))
