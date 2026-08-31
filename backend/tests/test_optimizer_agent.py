"""Tests for backend.agents.optimizer_agent.

rag_agent.run_rag, evidence_agent.gather_live_evidence, fusion_agent.fuse,
and optimizer_agent._refine_query (the Gemini-backed query-refinement
step) are all mocked directly as async functions returning canned
values — this suite tests the optimizer's OWN control flow (looping,
threshold-stopping, best-result tracking, per-iteration crash safety),
not the real retrieval/fusion/LLM pipelines those functions wrap
(already covered by their own test suites).

confidence.compute_confidence is NOT mocked — it's a pure function, so
letting it run for real against the canned RAGEvidence/LiveEvidence/
FusionResult objects below is what actually produces the confidence
values these tests assert on, by construction.
"""

from unittest.mock import AsyncMock

import pytest

from backend.agents import optimizer_agent
from backend.models.schemas import (
    CaseInput,
    ClinicalFindings,
    FusionResult,
    LiveEvidence,
    Patient,
    RAGEvidence,
)
from backend.services.confidence import THRESHOLD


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


def _fusion(name: str, conflicts: list[str] | None = None) -> FusionResult:
    return FusionResult(diagnoses=[{"name": name}], overall_confidence=0.5, conflicts=conflicts or [])


CASE = CaseInput(
    case_id="TEST1",
    patient=Patient(age=45, sex="male"),
    clinical_text="headache and dizziness, history of hypertension",
    history=["hypertension"],
)
CLINICAL = ClinicalFindings(symptoms=["headache", "dizziness"], history=["hypertension"])


async def test_clears_threshold_on_first_iteration(monkeypatch):
    initial_fusion = _fusion("initial-diagnosis", conflicts=["some conflict"])
    initial_confidence = 0.5  # below THRESHOLD

    monkeypatch.setattr(
        optimizer_agent,
        "_refine_query",
        AsyncMock(return_value=("expand", "headache dizziness hypertension stroke")),
    )
    monkeypatch.setattr(optimizer_agent.rag_agent, "run_rag", AsyncMock(return_value=_rag([0.9, 0.9])))
    monkeypatch.setattr(
        optimizer_agent.evidence_agent, "gather_live_evidence", AsyncMock(return_value=_live(["high", "high"]))
    )
    monkeypatch.setattr(
        optimizer_agent.fusion_agent, "fuse", AsyncMock(return_value=_fusion("iteration-1-diagnosis"))
    )

    result = await optimizer_agent.optimize(CASE, CLINICAL, None, initial_fusion, initial_confidence)

    # S_rag=0.9, S_web=1.0, A=1.0 -> C = 0.4*0.9 + 0.3*1.0 + 0.3*1.0 = 0.96
    assert result["iterations"] == 1
    assert result["review_required"] is False
    assert result["final_confidence"] >= THRESHOLD
    assert result["final_fusion"].diagnoses[0]["name"] == "iteration-1-diagnosis"
    assert len(result["iteration_log"]) == 1
    assert result["iteration_log"][0]["strategy"] == "expand"
    assert result["iteration_log"][0]["query"] == "headache dizziness hypertension stroke"


async def test_never_clears_threshold_returns_best_across_all_iterations(monkeypatch):
    initial_fusion = _fusion("initial-diagnosis")
    initial_confidence = 0.30

    refine_mock = AsyncMock(
        side_effect=[("expand", "query-1"), ("narrow", "query-2"), ("paraphrase", "query-3")]
    )
    monkeypatch.setattr(optimizer_agent, "_refine_query", refine_mock)

    rag_mock = AsyncMock(side_effect=[_rag([0.3]), _rag([0.5]), _rag([0.1])])
    monkeypatch.setattr(optimizer_agent.rag_agent, "run_rag", rag_mock)
    monkeypatch.setattr(optimizer_agent.evidence_agent, "gather_live_evidence", AsyncMock(return_value=_live([])))
    fusion_mock = AsyncMock(
        side_effect=[
            _fusion("iteration-1-diagnosis"),
            _fusion("iteration-2-diagnosis"),
            _fusion("iteration-3-diagnosis"),
        ]
    )
    monkeypatch.setattr(optimizer_agent.fusion_agent, "fuse", fusion_mock)

    result = await optimizer_agent.optimize(CASE, CLINICAL, None, initial_fusion, initial_confidence)

    # iter1: S_rag=0.3 -> C=0.4*0.3+0.3=0.42
    # iter2: S_rag=0.5 -> C=0.4*0.5+0.3=0.50  <- best of all (incl. initial 0.30)
    # iter3: S_rag=0.1 -> C=0.4*0.1+0.3=0.34
    # all below THRESHOLD (0.65)
    assert result["iterations"] == 3
    assert result["review_required"] is True
    assert len(result["iteration_log"]) == 3
    assert result["final_confidence"] == pytest.approx(0.5)
    assert result["final_fusion"].diagnoses[0]["name"] == "iteration-2-diagnosis"
    assert refine_mock.await_count == 3
    assert rag_mock.await_count == 3


async def test_failed_iteration_is_logged_and_loop_still_terminates_safely(monkeypatch):
    initial_fusion = _fusion("initial-diagnosis")
    initial_confidence = 0.20

    refine_mock = AsyncMock(
        side_effect=[("expand", "query-1"), RuntimeError("boom"), ("paraphrase", "query-3")]
    )
    monkeypatch.setattr(optimizer_agent, "_refine_query", refine_mock)

    rag_mock = AsyncMock(side_effect=[_rag([0.35]), _rag([0.45])])
    monkeypatch.setattr(optimizer_agent.rag_agent, "run_rag", rag_mock)
    monkeypatch.setattr(optimizer_agent.evidence_agent, "gather_live_evidence", AsyncMock(return_value=_live([])))
    fusion_mock = AsyncMock(
        side_effect=[_fusion("iteration-1-diagnosis"), _fusion("iteration-3-diagnosis")]
    )
    monkeypatch.setattr(optimizer_agent.fusion_agent, "fuse", fusion_mock)

    result = await optimizer_agent.optimize(CASE, CLINICAL, None, initial_fusion, initial_confidence)

    # iter1: S_rag=0.35 -> C=0.4*0.35+0.3=0.44
    # iter2: _refine_query raises -> logged as a failed iteration, no rag/live/fusion call made
    # iter3: S_rag=0.45 -> C=0.4*0.45+0.3=0.48  <- best of all
    assert result["iterations"] == 3  # all 3 attempted, even though #2 failed
    assert result["review_required"] is True
    assert len(result["iteration_log"]) == 3
    assert result["iteration_log"][1]["strategy"] is None
    assert "error" in result["iteration_log"][1]
    assert result["final_confidence"] == pytest.approx(0.48)
    assert result["final_fusion"].diagnoses[0]["name"] == "iteration-3-diagnosis"
    assert rag_mock.await_count == 2  # only the 2 successful iterations reached rag_agent


async def test_already_above_threshold_short_circuits_without_any_iteration(monkeypatch):
    initial_fusion = _fusion("initial-diagnosis")
    initial_confidence = 0.9

    refine_mock = AsyncMock()
    monkeypatch.setattr(optimizer_agent, "_refine_query", refine_mock)
    rag_mock = AsyncMock()
    monkeypatch.setattr(optimizer_agent.rag_agent, "run_rag", rag_mock)

    result = await optimizer_agent.optimize(CASE, CLINICAL, None, initial_fusion, initial_confidence)

    assert result == {
        "final_fusion": initial_fusion,
        "final_confidence": 0.9,
        "iterations": 0,
        "review_required": False,
        "iteration_log": [],
    }
    refine_mock.assert_not_called()
    rag_mock.assert_not_called()
