"""Full-matrix integration tests for MedOrchestrate, covering the build
guide's case-shape and failure-mode matrix end to end.

These exercise the REAL orchestrator.run_case() — and, for the
optimizer-related tests, the REAL optimizer_agent.optimize() loop too —
with only the actual external boundaries mocked: Gemini (clinical
extraction, fusion, optimizer query refinement), Qdrant (via
rag_agent.run_rag), PubMed/MedlinePlus (via
evidence_agent.gather_live_evidence), and BiomedCLIP (via
imaging_agent.analyze_image). Each agent's own internal logic already
has its dedicated unit test suite (test_clinical_agent.py,
test_rag_agent.py, etc.) — this file is about whether the ORCHESTRATOR
wires them together correctly across the matrix, using only synthetic,
de-identified data (no real patient information anywhere in this repo).

orchestrator.py, optimizer_agent.py, and rag_agent.py all hold
references to the SAME shared module objects (e.g. `rag_agent`,
`evidence_agent`, `fusion_agent` are singletons in sys.modules), so
patching an attribute via `orchestrator.rag_agent.run_rag` also affects
what optimizer_agent.py sees when it calls `rag_agent.run_rag` — one
patch covers both call paths.
"""

from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.api import routes
from backend.main import app
from backend.models.schemas import (
    CaseInput,
    ClinicalFindings,
    FusionResult,
    ImagingFindings,
    LiveEvidence,
    Patient,
    RAGEvidence,
)
from backend.services import orchestrator
from backend.services.confidence import THRESHOLD

client = TestClient(app)


def _rag(scores: list[float]) -> RAGEvidence:
    return RAGEvidence(
        evidence=[
            {"text": f"synthetic passage {i}", "source": "synthetic", "score": score}
            for i, score in enumerate(scores)
        ]
    )


def _live(levels: list[str]) -> LiveEvidence:
    return LiveEvidence(
        sources=[
            {
                "title": f"synthetic source {i}",
                "source": "PubMed",
                "url": "https://pubmed.ncbi.nlm.nih.gov/1/",
                "summary": "synthetic summary",
                "evidence_level": level,
            }
            for i, level in enumerate(levels)
        ]
    )


def _clinical(**overrides) -> ClinicalFindings:
    defaults = dict(symptoms=["headache", "dizziness"], history=["hypertension"])
    defaults.update(overrides)
    return ClinicalFindings(**defaults)


def _case(case_id: str, **kwargs) -> CaseInput:
    return CaseInput(case_id=case_id, patient=Patient(age=45, sex="male"), **kwargs)


def _fusion(diagnoses=None, confidence=0.6, conflicts=None) -> FusionResult:
    return FusionResult(
        diagnoses=diagnoses if diagnoses is not None else [{"name": "synthetic diagnosis", "confidence": confidence, "rank": 1}],
        overall_confidence=confidence,
        conflicts=conflicts or [],
    )


def _mock_clinical(monkeypatch, findings: ClinicalFindings):
    monkeypatch.setattr(orchestrator, "extract_clinical_findings", AsyncMock(return_value=findings))


def _mock_imaging(monkeypatch, findings):
    monkeypatch.setattr(orchestrator.imaging_agent, "analyze_image", AsyncMock(return_value=findings))


def _mock_rag(monkeypatch, result: RAGEvidence):
    monkeypatch.setattr(orchestrator.rag_agent, "run_rag", AsyncMock(return_value=result))


def _mock_evidence(monkeypatch, result: LiveEvidence):
    monkeypatch.setattr(orchestrator.evidence_agent, "gather_live_evidence", AsyncMock(return_value=result))


def _mock_fusion(monkeypatch, result: FusionResult):
    monkeypatch.setattr(orchestrator.fusion_agent, "fuse", AsyncMock(return_value=result))


# --- 1. Text only -----------------------------------------------------


async def test_text_only_full_pipeline_produces_report(monkeypatch):
    _mock_clinical(monkeypatch, _clinical())
    imaging_spy = AsyncMock()
    monkeypatch.setattr(orchestrator.imaging_agent, "analyze_image", imaging_spy)
    _mock_rag(monkeypatch, _rag([0.9, 0.8]))
    _mock_evidence(monkeypatch, _live(["high"]))
    _mock_fusion(monkeypatch, _fusion(confidence=0.7))

    case = _case(
        "INTEG-TEXT-ONLY",
        clinical_text="headache and dizziness, history of hypertension",
        history=["hypertension"],
    )
    report = await orchestrator.run_case(case)

    assert report.case_id == "INTEG-TEXT-ONLY"
    assert report.diagnoses
    assert report.patient == {"age": 45, "sex": "male"}
    imaging_spy.assert_not_called()


# --- 2. Image only ------------------------------------------------------


async def test_image_only_full_pipeline_produces_report(monkeypatch):
    # extract_clinical_findings runs for REAL here (not mocked) --
    # clinical_text and medical_report are both None, so Phase 1's own
    # short-circuit returns an empty ClinicalFindings without any Gemini
    # call, which is exactly the behavior being exercised.
    imaging_result = ImagingFindings(
        modality="MRI brain scan", findings=["white matter hyperintensity"], confidence=0.75
    )
    _mock_imaging(monkeypatch, imaging_result)
    _mock_rag(monkeypatch, _rag([0.6]))
    _mock_evidence(monkeypatch, _live(["moderate"]))
    _mock_fusion(monkeypatch, _fusion(confidence=0.6))

    case = _case("INTEG-IMAGE-ONLY", image_path="data/images/synthetic_demo_brain_mri_001.png")
    report = await orchestrator.run_case(case)

    assert report.case_id == "INTEG-IMAGE-ONLY"
    assert report.imaging == imaging_result.model_dump()
    assert report.diagnoses


# --- 3. Text + MRI image -> fused report --------------------------------


async def test_text_and_image_produces_fused_report(monkeypatch):
    _mock_clinical(monkeypatch, _clinical())
    imaging_result = ImagingFindings(
        modality="MRI brain scan", findings=["white matter hyperintensity"], confidence=0.75
    )
    _mock_imaging(monkeypatch, imaging_result)
    _mock_rag(monkeypatch, _rag([0.8]))
    _mock_evidence(monkeypatch, _live(["high"]))
    fusion_mock = AsyncMock(return_value=_fusion(confidence=0.8))
    monkeypatch.setattr(orchestrator.fusion_agent, "fuse", fusion_mock)

    case = _case(
        "INTEG-TEXT-IMAGE",
        clinical_text="headache and dizziness",
        image_path="data/images/synthetic_demo_brain_mri_001.png",
    )
    report = await orchestrator.run_case(case)

    fusion_mock.assert_awaited_once()
    _, passed_imaging, passed_rag, passed_live = fusion_mock.await_args.args
    assert passed_imaging == imaging_result
    assert passed_rag.evidence
    assert passed_live.sources
    assert report.imaging == imaging_result.model_dump()
    assert report.diagnoses


# --- 4. Text + MRI report (text) -> Clinical Agent gets both fields -----


async def test_text_and_medical_report_both_reach_clinical_agent(monkeypatch):
    clinical_mock = AsyncMock(return_value=_clinical())
    monkeypatch.setattr(orchestrator, "extract_clinical_findings", clinical_mock)
    _mock_rag(monkeypatch, _rag([0.7]))
    _mock_evidence(monkeypatch, _live(["moderate"]))
    _mock_fusion(monkeypatch, _fusion(confidence=0.6))

    case = _case(
        "INTEG-TEXT-REPORT",
        clinical_text="headache and dizziness",
        medical_report="MRI report: mild white matter changes, no acute findings.",
    )
    await orchestrator.run_case(case)

    clinical_mock.assert_awaited_once_with(
        "headache and dizziness", "MRI report: mild white matter changes, no acute findings."
    )


# --- 5. High confidence -> optimizer does not run -----------------------


async def test_high_confidence_case_does_not_trigger_optimizer(monkeypatch):
    _mock_clinical(monkeypatch, _clinical())
    _mock_rag(monkeypatch, _rag([0.95, 0.9]))
    _mock_evidence(monkeypatch, _live(["high", "high"]))
    _mock_fusion(monkeypatch, _fusion(confidence=0.9))
    optimizer_spy = AsyncMock()
    monkeypatch.setattr(orchestrator.optimizer_agent, "optimize", optimizer_spy)

    case = _case("INTEG-HIGH-CONF", clinical_text="headache and dizziness", history=["hypertension"])
    report = await orchestrator.run_case(case)

    # S_rag=0.925, S_web=1.0, A=1.0 -> C = 0.4*0.925+0.3*1+0.3*1 = 0.97
    optimizer_spy.assert_not_called()
    assert report.confidence >= THRESHOLD
    assert report.review_required is False
    assert report.optimizer_iterations == 0


# --- 6 & 7. Low confidence -> optimizer runs, capped at 3, still low ---


async def test_low_confidence_case_runs_optimizer_capped_at_three_and_flags_review(monkeypatch):
    _mock_clinical(monkeypatch, _clinical(symptoms=["vague malaise"], history=[]))

    # Initial pass + 3 optimizer iterations, all kept deliberately low so
    # confidence never clears THRESHOLD (0.65).
    rag_mock = AsyncMock(side_effect=[_rag([0.1]), _rag([0.15]), _rag([0.1]), _rag([0.12])])
    monkeypatch.setattr(orchestrator.rag_agent, "run_rag", rag_mock)
    monkeypatch.setattr(orchestrator.evidence_agent, "gather_live_evidence", AsyncMock(return_value=_live([])))
    monkeypatch.setattr(orchestrator.fusion_agent, "fuse", AsyncMock(return_value=_fusion(confidence=0.3)))

    refine_mock = AsyncMock(
        side_effect=[("expand", "query-1"), ("narrow", "query-2"), ("paraphrase", "query-3")]
    )
    monkeypatch.setattr(orchestrator.optimizer_agent, "_refine_query", refine_mock)

    case = _case("INTEG-LOW-CONF", clinical_text="vague malaise", history=[])
    report = await orchestrator.run_case(case)

    assert refine_mock.await_count == 3  # capped at 3, never a 4th
    assert rag_mock.await_count == 4  # 1 initial pass + 3 optimizer iterations
    assert report.optimizer_iterations == 3
    assert report.review_required is True
    assert report.confidence < THRESHOLD


# --- 8. RAG failure (Qdrant unreachable) --------------------------------


async def test_rag_failure_continues_without_fabricating_evidence(monkeypatch):
    _mock_clinical(monkeypatch, _clinical())
    monkeypatch.setattr(orchestrator.imaging_agent, "analyze_image", AsyncMock())

    async def _raise_qdrant_error(*args, **kwargs):
        raise ConnectionError("Qdrant unreachable")

    monkeypatch.setattr(orchestrator.rag_agent, "run_rag", _raise_qdrant_error)
    _mock_evidence(monkeypatch, _live(["moderate"]))
    _mock_fusion(monkeypatch, _fusion(confidence=0.5))
    monkeypatch.setattr(
        orchestrator.optimizer_agent,
        "optimize",
        AsyncMock(
            return_value={
                "final_fusion": _fusion(confidence=0.5),
                "final_confidence": 0.5,
                "iterations": 1,
                "review_required": True,
                "iteration_log": [],
            }
        ),
    )

    case = _case("INTEG-RAG-FAIL", clinical_text="headache", history=[])
    report = await orchestrator.run_case(case)  # must not raise

    rag_items = [item for item in report.evidence if item["type"] == "rag"]
    assert rag_items == []  # degraded to empty -- never fabricated
    live_items = [item for item in report.evidence if item["type"] == "live"]
    assert len(live_items) == 1  # the rest of the pipeline still ran


# --- 9. Web failure (PubMed unreachable) --------------------------------


async def test_web_failure_continues_offline_and_flags_live_evidence_unavailable(monkeypatch):
    _mock_clinical(monkeypatch, _clinical())
    monkeypatch.setattr(orchestrator.imaging_agent, "analyze_image", AsyncMock())
    _mock_rag(monkeypatch, _rag([0.85, 0.8]))

    async def _raise_pubmed_error(*args, **kwargs):
        raise TimeoutError("PubMed unreachable")

    monkeypatch.setattr(orchestrator.evidence_agent, "gather_live_evidence", _raise_pubmed_error)
    _mock_fusion(monkeypatch, _fusion(confidence=0.7))

    case = _case("INTEG-WEB-FAIL", clinical_text="headache and dizziness", history=["hypertension"])
    report = await orchestrator.run_case(case)  # must not raise

    assert report.live_evidence_available is False
    live_items = [item for item in report.evidence if item["type"] == "live"]
    assert live_items == []
    rag_items = [item for item in report.evidence if item["type"] == "rag"]
    assert len(rag_items) == 2  # offline evidence still used


async def test_successful_but_empty_live_evidence_still_marked_available(monkeypatch):
    """A genuine search that legitimately found zero sources is a
    different situation from a failed search -- live_evidence_available
    stays True; the empty evidence list already conveys "found nothing"."""
    _mock_clinical(monkeypatch, _clinical())
    monkeypatch.setattr(orchestrator.imaging_agent, "analyze_image", AsyncMock())
    _mock_rag(monkeypatch, _rag([0.8]))
    _mock_evidence(monkeypatch, _live([]))
    _mock_fusion(monkeypatch, _fusion(confidence=0.6))

    case = _case("INTEG-WEB-EMPTY", clinical_text="headache and dizziness", history=["hypertension"])
    report = await orchestrator.run_case(case)

    assert report.live_evidence_available is True
    assert [item for item in report.evidence if item["type"] == "live"] == []


# --- 10. Invalid image upload -> 422, not 500 ---------------------------


def test_invalid_image_upload_returns_422_not_500(monkeypatch):
    run_case_spy = AsyncMock()
    monkeypatch.setattr(routes, "run_case", run_case_spy)

    resp = client.post(
        "/diagnose",
        data={"patient_age": "45", "patient_sex": "male", "clinical_text": "headache"},
        files={"image": ("notes.txt", b"this is not an image", "text/plain")},
    )

    assert resp.status_code == 422
    assert resp.status_code != 500
    run_case_spy.assert_not_called()  # rejected before the pipeline ever ran


def test_valid_image_extension_is_accepted(monkeypatch):
    async def fake_run_case(case):
        assert case.image_path is not None
        from backend.models.schemas import FinalReport

        return FinalReport(case_id=case.case_id, confidence=0.5, review_required=False)

    monkeypatch.setattr(routes, "run_case", fake_run_case)

    resp = client.post(
        "/diagnose",
        data={"patient_age": "45", "patient_sex": "male", "clinical_text": "headache"},
        files={"image": ("scan.png", b"fake-png-bytes", "image/png")},
    )

    assert resp.status_code == 200
