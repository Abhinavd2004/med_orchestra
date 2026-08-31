"""Tests for backend.agents.fusion_agent.

The Gemini API is fully mocked via the mock_gemini fixture below (same
pattern as test_clinical_agent.py), so this suite requires no network
access and no API key.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.agents import fusion_agent
from backend.models.schemas import (
    ClinicalFindings,
    FusionResult,
    ImagingFindings,
    LiveEvidence,
    RAGEvidence,
)


def _make_response(text: str):
    return SimpleNamespace(text=text)


@pytest.fixture
def mock_gemini(monkeypatch):
    def _install(*json_payloads):
        generate_content = AsyncMock(side_effect=[_make_response(p) for p in json_payloads])
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
        )
        monkeypatch.setattr(fusion_agent, "_get_client", lambda: fake_client)
        return generate_content

    return _install


async def test_text_only_input(mock_gemini):
    clinical = ClinicalFindings(
        demographics={"age": 45, "sex": "male"},
        symptoms=["headache", "dizziness"],
        history=["hypertension"],
        labs={},
        imaging_text_findings=[],
    )
    rag = RAGEvidence(
        evidence=[
            {
                "text": "Chronic hypertension is a major risk factor for stroke.",
                "source": "synthetic",
                "score": 0.95,
            }
        ]
    )
    live = LiveEvidence(sources=[])

    payload = json.dumps(
        {
            "diagnoses": [
                {
                    "name": "Hypertension-related headache",
                    "confidence": 0.6,
                    "supporting_evidence": ["Chronic hypertension is a major risk factor for stroke."],
                    "rank": 1,
                }
            ],
            "overall_confidence": 0.55,
            "conflicts": [],
        }
    )
    create = mock_gemini(payload)

    result = await fusion_agent.fuse(clinical, None, rag, live)

    assert isinstance(result, FusionResult)
    assert result.diagnoses[0]["name"] == "Hypertension-related headache"
    assert result.overall_confidence == pytest.approx(0.55)
    assert result.conflicts == []
    create.assert_awaited_once()

    sent_text = create.await_args.kwargs["contents"][0].parts[0].text
    assert "no imaging performed" in sent_text


async def test_text_and_image_input_includes_imaging_in_prompt(mock_gemini):
    clinical = ClinicalFindings(symptoms=["headache", "dizziness"], history=["hypertension"])
    imaging = ImagingFindings(
        modality="MRI brain scan", findings=["white matter hyperintensity"], confidence=0.7
    )
    rag = RAGEvidence(evidence=[])
    live = LiveEvidence(sources=[])

    payload = json.dumps(
        {
            "diagnoses": [
                {
                    "name": "Small vessel ischemic changes",
                    "confidence": 0.5,
                    "supporting_evidence": [],
                    "rank": 1,
                }
            ],
            "overall_confidence": 0.5,
            "conflicts": [],
        }
    )
    create = mock_gemini(payload)

    result = await fusion_agent.fuse(clinical, imaging, rag, live)

    sent_text = create.await_args.kwargs["contents"][0].parts[0].text
    assert "MRI brain scan" in sent_text
    assert "white matter hyperintensity" in sent_text
    assert result.diagnoses[0]["name"] == "Small vessel ischemic changes"


async def test_conflicting_evidence_produces_nonempty_conflicts(mock_gemini):
    clinical = ClinicalFindings(symptoms=["headache", "dizziness"], history=["hypertension"])
    rag = RAGEvidence(
        evidence=[
            {
                "text": "Vestibular migraine causes episodic vertigo without a structural cause.",
                "source": "synthetic",
                "score": 0.8,
            }
        ]
    )
    live = LiveEvidence(
        sources=[
            {
                "title": "Posterior circulation stroke presenting as isolated vertigo",
                "source": "PubMed",
                "url": "https://pubmed.ncbi.nlm.nih.gov/1/",
                "summary": "Describes stroke as a structural cause of vertigo.",
                "evidence_level": "moderate",
            }
        ]
    )

    payload = json.dumps(
        {
            "diagnoses": [
                {
                    "name": "Vestibular migraine",
                    "confidence": 0.5,
                    "supporting_evidence": [
                        "Vestibular migraine causes episodic vertigo without a structural cause."
                    ],
                    "rank": 1,
                },
                {
                    "name": "Posterior circulation stroke",
                    "confidence": 0.4,
                    "supporting_evidence": ["Describes stroke as a structural cause of vertigo."],
                    "rank": 2,
                },
            ],
            "overall_confidence": 0.45,
            "conflicts": [
                "RAG evidence suggests a benign functional cause (vestibular migraine) while "
                "live evidence raises a structural/vascular cause (posterior circulation stroke)."
            ],
        }
    )
    create = mock_gemini(payload)

    result = await fusion_agent.fuse(clinical, None, rag, live)

    sent_text = create.await_args.kwargs["contents"][0].parts[0].text
    assert "Vestibular migraine causes episodic vertigo" in sent_text
    assert "Posterior circulation stroke presenting as isolated vertigo" in sent_text

    assert len(result.conflicts) == 1
    assert "stroke" in result.conflicts[0].lower()


async def test_empty_evidence_does_not_crash_and_returns_low_confidence(mock_gemini):
    clinical = ClinicalFindings()
    rag = RAGEvidence(evidence=[])
    live = LiveEvidence(sources=[])

    payload = json.dumps({"diagnoses": [], "overall_confidence": 0.05, "conflicts": []})
    mock_gemini(payload)

    result = await fusion_agent.fuse(clinical, None, rag, live)

    assert isinstance(result, FusionResult)
    assert result.diagnoses == []
    assert result.overall_confidence < 0.3


def test_system_prompt_forbids_inventing_citations():
    assert "invent" in fusion_agent.SYSTEM_PROMPT.lower()
    assert "supporting_evidence" in fusion_agent.SYSTEM_PROMPT
