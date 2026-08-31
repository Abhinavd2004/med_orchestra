"""Tests for backend.services.orchestrator.run_case().

Every external call (Gemini via each agent, Qdrant via rag_agent,
PubMed/MedlinePlus via evidence_agent) is mocked directly at the
function level orchestrator.py calls, so this suite is fully offline
and fast. run_case() never invokes CrewAI's Crew.kickoff() (see
orchestrator.py's module docstring for why), so no CrewAI/Gemini
plumbing needs mocking here at all.

rag_agent._build_query — a pure function orchestrator.py calls
directly — is NOT mocked; it runs for real against the (mocked)
ClinicalFindings/ImagingFindings objects.
"""

from unittest.mock import AsyncMock

import pytest

from backend.models.schemas import (
    CaseInput,
    ClinicalFindings,
    FinalReport,
    FusionResult,
    ImagingFindings,
    LiveEvidence,
    Patient,
    RAGEvidence,
)
from backend.services import orchestrator
from backend.services.confidence import THRESHOLD


def _rag(scores):
    return RAGEvidence(
        evidence=[{"text": f"passage {i}", "source": "synthetic", "score": s} for i, s in enumerate(scores)]
    )


def _live(levels):
    return LiveEvidence(
        sources=[
            {"title": f"source {i}", "source": "PubMed", "url": "http://x", "summary": "s", "evidence_level": l}
            for i, l in enumerate(levels)
        ]
    )


async def test_text_only_run_clears_threshold_without_imaging_or_optimizer(monkeypatch):
    case = CaseInput(
        case_id="CASE-TEXT-ONLY",
        patient=Patient(age=45, sex="male"),
        clinical_text="headache and dizziness, history of hypertension",
        history=["hypertension"],
    )

    clinical = ClinicalFindings(symptoms=["headache", "dizziness"], history=["hypertension"])
    monkeypatch.setattr(orchestrator, "extract_clinical_findings", AsyncMock(return_value=clinical))

    imaging_mock = AsyncMock()
    monkeypatch.setattr(orchestrator.imaging_agent, "analyze_image", imaging_mock)

    rag = _rag([0.9, 0.85])
    monkeypatch.setattr(orchestrator.rag_agent, "run_rag", AsyncMock(return_value=rag))

    live = _live(["high", "moderate"])
    monkeypatch.setattr(orchestrator.evidence_agent, "gather_live_evidence", AsyncMock(return_value=live))

    fusion = FusionResult(diagnoses=[{"name": "hypertension-related headache"}], overall_confidence=0.5, conflicts=[])
    monkeypatch.setattr(orchestrator.fusion_agent, "fuse", AsyncMock(return_value=fusion))

    optimizer_mock = AsyncMock()
    monkeypatch.setattr(orchestrator.optimizer_agent, "optimize", optimizer_mock)

    report = await orchestrator.run_case(case)

    # S_rag=0.875, S_web=0.8, A=1.0 -> C = 0.4*0.875+0.3*0.8+0.3*1 = 0.89
    assert isinstance(report, FinalReport)
    assert report.case_id == "CASE-TEXT-ONLY"
    assert report.diagnoses == [{"name": "hypertension-related headache"}]
    assert report.confidence == pytest.approx(0.89)
    assert report.confidence >= THRESHOLD
    assert report.review_required is False

    rag_types = [e for e in report.evidence if e["type"] == "rag"]
    live_types = [e for e in report.evidence if e["type"] == "live"]
    assert len(rag_types) == 2
    assert len(live_types) == 2

    imaging_mock.assert_not_called()
    optimizer_mock.assert_not_called()


async def test_text_and_image_run_below_threshold_engages_optimizer(monkeypatch):
    case = CaseInput(
        case_id="CASE-TEXT-IMAGE",
        patient=Patient(age=45, sex="male"),
        clinical_text="headache and dizziness",
        image_path="data/images/synthetic_demo_brain_mri_001.png",
    )

    clinical = ClinicalFindings(symptoms=["headache", "dizziness"])
    monkeypatch.setattr(orchestrator, "extract_clinical_findings", AsyncMock(return_value=clinical))

    imaging = ImagingFindings(modality="MRI brain scan", findings=["white matter hyperintensity"], confidence=0.7)
    imaging_mock = AsyncMock(return_value=imaging)
    monkeypatch.setattr(orchestrator.imaging_agent, "analyze_image", imaging_mock)

    rag = _rag([0.3])
    rag_mock = AsyncMock(return_value=rag)
    monkeypatch.setattr(orchestrator.rag_agent, "run_rag", rag_mock)

    live = _live([])
    monkeypatch.setattr(orchestrator.evidence_agent, "gather_live_evidence", AsyncMock(return_value=live))

    initial_fusion = FusionResult(diagnoses=[{"name": "initial-diagnosis"}], overall_confidence=0.4, conflicts=[])
    monkeypatch.setattr(orchestrator.fusion_agent, "fuse", AsyncMock(return_value=initial_fusion))

    optimized_fusion = FusionResult(diagnoses=[{"name": "optimized-diagnosis"}], overall_confidence=0.7, conflicts=[])
    optimizer_mock = AsyncMock(
        return_value={
            "final_fusion": optimized_fusion,
            "final_confidence": 0.7,
            "iterations": 2,
            "review_required": False,
            "iteration_log": [{"iteration": 1, "strategy": "expand", "query": "q1", "confidence": 0.5}],
        }
    )
    monkeypatch.setattr(orchestrator.optimizer_agent, "optimize", optimizer_mock)

    report = await orchestrator.run_case(case)

    # S_rag=0.3, S_web=0, A=1 -> C=0.4*0.3+0.3=0.42, below THRESHOLD -> optimizer runs
    imaging_mock.assert_awaited_once_with(case.image_path)
    rag_mock.assert_awaited_once_with(clinical, imaging)
    optimizer_mock.assert_awaited_once()

    assert report.diagnoses == [{"name": "optimized-diagnosis"}]
    assert report.confidence == pytest.approx(0.7)
    assert report.review_required is False


async def test_rag_failure_degrades_gracefully_without_crashing(monkeypatch):
    case = CaseInput(
        case_id="CASE-RAG-FAILS",
        patient=Patient(age=30, sex="female"),
        clinical_text="headache",
    )

    clinical = ClinicalFindings(symptoms=["headache"])
    monkeypatch.setattr(orchestrator, "extract_clinical_findings", AsyncMock(return_value=clinical))
    monkeypatch.setattr(orchestrator.imaging_agent, "analyze_image", AsyncMock())

    async def boom(*args, **kwargs):
        raise RuntimeError("Qdrant unreachable")

    monkeypatch.setattr(orchestrator.rag_agent, "run_rag", boom)

    live = _live(["moderate"])
    live_mock = AsyncMock(return_value=live)
    monkeypatch.setattr(orchestrator.evidence_agent, "gather_live_evidence", live_mock)

    fusion = FusionResult(diagnoses=[], overall_confidence=0.1, conflicts=[])
    monkeypatch.setattr(orchestrator.fusion_agent, "fuse", AsyncMock(return_value=fusion))
    monkeypatch.setattr(
        orchestrator.optimizer_agent,
        "optimize",
        AsyncMock(
            return_value={
                "final_fusion": fusion,
                "final_confidence": 0.1,
                "iterations": 3,
                "review_required": True,
                "iteration_log": [],
            }
        ),
    )

    report = await orchestrator.run_case(case)

    assert isinstance(report, FinalReport)
    assert report.review_required is True
    rag_types = [e for e in report.evidence if e["type"] == "rag"]
    assert rag_types == []  # degraded to empty RAGEvidence, not crashed
    live_mock.assert_awaited_once()  # the rest of the pipeline still ran
