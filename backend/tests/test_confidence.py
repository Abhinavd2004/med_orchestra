"""Tests for backend.services.confidence.

Every case's expected value is hand-computed in a comment right above
the assertion, against the documented formula
C = w1*S_rag + w2*S_web + w3*A (W1_RAG=0.4, W2_WEB=0.3, W3_AGREEMENT=0.3,
CONFLICT_PENALTY=0.25).
"""

import pytest

from backend.models.schemas import FusionResult, LiveEvidence, RAGEvidence
from backend.services import confidence


def _rag(scores: list[float]) -> RAGEvidence:
    return RAGEvidence(
        evidence=[
            {"text": f"passage {i}", "source": "synthetic", "score": score}
            for i, score in enumerate(scores)
        ]
    )


def _live(levels: list[str]) -> LiveEvidence:
    return LiveEvidence(
        sources=[
            {
                "title": f"source {i}",
                "source": "PubMed",
                "url": "https://pubmed.ncbi.nlm.nih.gov/1/",
                "summary": "s",
                "evidence_level": level,
            }
            for i, level in enumerate(levels)
        ]
    )


def _fusion(conflicts: list[str]) -> FusionResult:
    return FusionResult(diagnoses=[], overall_confidence=0.5, conflicts=conflicts)


def test_typical_case_no_conflicts():
    rag = _rag([0.9, 0.7])
    live = _live(["high", "moderate"])
    fusion = _fusion([])

    # S_rag = (0.9+0.7)/2 = 0.8
    # S_web = (1.0+0.6)/2 = 0.8
    # A = 1.0 (no conflicts)
    # C = 0.4*0.8 + 0.3*0.8 + 0.3*1.0 = 0.32 + 0.24 + 0.30 = 0.86
    assert confidence.compute_confidence(rag, live, fusion) == pytest.approx(0.86)


def test_no_live_evidence():
    rag = _rag([0.5])
    live = _live([])
    fusion = _fusion([])

    # S_rag = 0.5, S_web = 0.0 (no live sources at all), A = 1.0
    # C = 0.4*0.5 + 0.3*0 + 0.3*1 = 0.20 + 0 + 0.30 = 0.5
    assert confidence.compute_confidence(rag, live, fusion) == pytest.approx(0.5)


def test_no_rag_evidence():
    rag = _rag([])
    live = _live(["low"])
    fusion = _fusion([])

    # S_rag = 0.0 (no RAG evidence at all), S_web = 0.3, A = 1.0
    # C = 0.4*0 + 0.3*0.3 + 0.3*1 = 0 + 0.09 + 0.30 = 0.39
    assert confidence.compute_confidence(rag, live, fusion) == pytest.approx(0.39)


def test_conflicts_reduce_agreement_proportionally():
    rag = _rag([1.0])
    live = _live(["high"])
    fusion = _fusion(["conflict A", "conflict B"])

    # S_rag = 1.0, S_web = 1.0
    # A = 1.0 - 0.25*2 = 0.5
    # C = 0.4*1 + 0.3*1 + 0.3*0.5 = 0.40 + 0.30 + 0.15 = 0.85
    assert confidence.compute_confidence(rag, live, fusion) == pytest.approx(0.85)


def test_all_conflicts_floors_agreement_at_zero_not_negative():
    rag = _rag([1.0])
    live = _live(["high"])
    fusion = _fusion(["c1", "c2", "c3", "c4", "c5"])  # 5 * 0.25 = 1.25 -> floored

    # A = max(0, 1 - 0.25*5) = max(0, -0.25) = 0.0
    # C = 0.4*1 + 0.3*1 + 0.3*0 = 0.40 + 0.30 + 0 = 0.70
    result = confidence.compute_confidence(rag, live, fusion)
    assert result == pytest.approx(0.7)
    assert result >= 0.0


def test_completely_empty_inputs_no_crash():
    rag = _rag([])
    live = _live([])
    fusion = _fusion([])

    # S_rag = 0, S_web = 0, A = 1.0 (no conflicts to penalize)
    # C = 0.4*0 + 0.3*0 + 0.3*1 = 0.30
    assert confidence.compute_confidence(rag, live, fusion) == pytest.approx(0.3)


def test_threshold_exported_as_named_constant():
    assert confidence.THRESHOLD == 0.65
