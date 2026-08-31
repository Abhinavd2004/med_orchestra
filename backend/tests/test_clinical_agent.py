"""Tests for backend.agents.clinical_agent.

The Gemini API is fully mocked via the mock_gemini fixture below, so
this suite requires no network access and no API key.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.agents import clinical_agent
from backend.models.schemas import ClinicalFindings


def _make_response(text: str):
    return SimpleNamespace(text=text)


@pytest.fixture
def mock_gemini(monkeypatch):
    """Patch the Gemini client. Call with one canned JSON string per
    expected API call (in order) and it returns the AsyncMock used for
    `models.generate_content`, so tests can assert on call count."""

    def _install(*json_payloads):
        generate_content = AsyncMock(side_effect=[_make_response(p) for p in json_payloads])
        fake_client = SimpleNamespace(
            aio=SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
        )
        monkeypatch.setattr(clinical_agent, "_get_client", lambda: fake_client)
        return generate_content

    return _install


async def test_text_only(mock_gemini):
    payload = json.dumps(
        {
            "demographics": {"age": 45, "sex": "male"},
            "symptoms": ["headache", "dizziness"],
            "history": ["hypertension"],
            "labs": {},
            "imaging_text_findings": [],
        }
    )
    create = mock_gemini(payload)

    result = await clinical_agent.extract_clinical_findings(
        "45-year-old male with headache and dizziness, history of HTN", None
    )

    assert isinstance(result, ClinicalFindings)
    assert result.demographics == {"age": 45, "sex": "male"}
    assert result.symptoms == ["headache", "dizziness"]
    assert result.history == ["hypertension"]
    create.assert_awaited_once()


async def test_report_only(mock_gemini):
    payload = json.dumps(
        {
            "demographics": {},
            "symptoms": [],
            "history": ["type 2 diabetes mellitus"],
            "labs": {},
            "imaging_text_findings": ["mild cerebral atrophy on prior CT"],
        }
    )
    mock_gemini(payload)

    result = await clinical_agent.extract_clinical_findings(
        None, "Discharge summary notes history of T2DM. Prior CT: mild cerebral atrophy."
    )

    assert result.history == ["type 2 diabetes mellitus"]
    assert result.imaging_text_findings == ["mild cerebral atrophy on prior CT"]


async def test_both_text_and_report(mock_gemini):
    payload = json.dumps(
        {
            "demographics": {"age": 60, "sex": "female"},
            "symptoms": ["chest pain"],
            "history": ["coronary artery disease"],
            "labs": {},
            "imaging_text_findings": [],
        }
    )
    create = mock_gemini(payload)

    result = await clinical_agent.extract_clinical_findings(
        "60-year-old female presents with chest pain",
        "History of CAD noted in prior cardiology report.",
    )

    assert result.symptoms == ["chest pain"]
    assert result.history == ["coronary artery disease"]

    sent_contents = create.await_args.kwargs["contents"]
    sent_text = sent_contents[0].parts[0].text
    assert "chest pain" in sent_text
    assert "CAD" in sent_text


async def test_neither_field_provided(monkeypatch):
    def _boom():
        raise AssertionError("Gemini should not be called when there is no input")

    monkeypatch.setattr(clinical_agent, "_get_client", _boom)

    result = await clinical_agent.extract_clinical_findings(None, None)

    assert result == ClinicalFindings()


async def test_explicit_labs_in_text(mock_gemini):
    payload = json.dumps(
        {
            "demographics": {},
            "symptoms": ["fatigue"],
            "history": [],
            "labs": {"hemoglobin": "12.1"},
            "imaging_text_findings": [],
        }
    )
    mock_gemini(payload)

    result = await clinical_agent.extract_clinical_findings(
        "Patient reports fatigue. Labs: hemoglobin 12.1", None
    )

    assert result.labs == {"hemoglobin": "12.1"}
    assert result.symptoms == ["fatigue"]


async def test_retries_once_then_succeeds_on_invalid_json(mock_gemini):
    good_payload = json.dumps(
        {
            "demographics": {},
            "symptoms": ["fatigue"],
            "history": [],
            "labs": {},
            "imaging_text_findings": [],
        }
    )
    create = mock_gemini("this is not json", good_payload)

    result = await clinical_agent.extract_clinical_findings("fatigue", None)

    assert result.symptoms == ["fatigue"]
    assert create.await_count == 2
    retry_contents = create.await_args.kwargs["contents"]
    assert retry_contents[-1].parts[0].text == clinical_agent.CORRECTION_MESSAGE


async def test_raises_clear_error_after_failed_retry(mock_gemini):
    mock_gemini("not json", "still not json")

    with pytest.raises(ValueError, match="failed to obtain valid ClinicalFindings JSON"):
        await clinical_agent.extract_clinical_findings("something", None)
