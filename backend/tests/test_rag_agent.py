"""Tests for backend.agents.rag_agent.

Qdrant and the cross-encoder reranker model are both mocked at their
external-dependency seams: retriever.get_qdrant_client / retriever.
embed_text, and reranker._get_model. The real retrieve() and rerank()
function bodies still run, just against fake data — so this suite
exercises the actual query-building and fallback logic in rag_agent.py
end-to-end without any network access or model downloads.
"""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.agents import rag_agent
from backend.models.schemas import ClinicalFindings, ImagingFindings, RAGEvidence
from backend.rag import reranker, retriever


def _logit(probability: float) -> float:
    """Inverse of reranker._sigmoid, so tests can specify the desired
    post-sigmoid score and hand the fake cross-encoder the matching
    raw logit."""
    return math.log(probability / (1 - probability))


def _fake_point(text: str, source: str, doc_id: str, score: float) -> SimpleNamespace:
    return SimpleNamespace(
        payload={
            "text": text,
            "source": source,
            "doc_id": doc_id,
            "page": 1,
            "chunk_length": len(text.split()),
        },
        score=score,
    )


def _install_fake_qdrant(monkeypatch, embed_text_mock, point_batches: list[list]):
    """point_batches[i] is returned for the i-th call to query_points,
    in order (the primary retrieve() call, then the fallback one, if
    it happens)."""
    fake_client = MagicMock()
    fake_client.query_points.side_effect = [
        SimpleNamespace(points=batch) for batch in point_batches
    ]
    monkeypatch.setattr(retriever, "get_qdrant_client", lambda: fake_client)
    monkeypatch.setattr(retriever, "embed_text", embed_text_mock)
    return fake_client


def _install_fake_reranker(monkeypatch, score_batches: list[list[float]]):
    """score_batches[i] (already post-sigmoid probabilities) is what the
    i-th rerank() call should end up returning; converted to raw logits
    for the fake cross-encoder's predict()."""
    fake_model = MagicMock()
    fake_model.predict.side_effect = [[_logit(p) for p in batch] for batch in score_batches]
    monkeypatch.setattr(reranker, "_get_model", lambda: fake_model)
    return fake_model


async def test_query_built_from_symptoms_history_and_imaging(monkeypatch):
    findings = ClinicalFindings(
        demographics={"age": 45, "sex": "male"},
        symptoms=["headache", "dizziness"],
        history=["hypertension"],
        labs={},
        imaging_text_findings=[],
    )
    imaging = ImagingFindings(
        modality="MRI brain scan",
        findings=["white matter hyperintensity"],
        confidence=0.8,
    )

    embed_text_mock = MagicMock(side_effect=lambda text: [0.0])
    points = [_fake_point("some passage", "synthetic", "doc-1", 0.9)]
    fake_client = _install_fake_qdrant(monkeypatch, embed_text_mock, [points])
    _install_fake_reranker(monkeypatch, [[0.8]])

    result = await rag_agent.run_rag(findings, imaging)

    used_query = embed_text_mock.call_args_list[0].args[0]
    assert used_query == "headache dizziness hypertension white matter hyperintensity"
    assert fake_client.query_points.call_args.kwargs["limit"] == rag_agent.RETRIEVE_TOP_K

    assert isinstance(result, RAGEvidence)
    assert len(result.evidence) == 1
    assert result.evidence[0].text == "some passage"
    assert result.evidence[0].source == "synthetic"
    assert result.evidence[0].score == pytest.approx(0.8, abs=0.01)


async def test_query_built_without_imaging_when_none(monkeypatch):
    findings = ClinicalFindings(symptoms=["chest pain"], history=["coronary artery disease"])

    embed_text_mock = MagicMock(side_effect=lambda text: [0.0])
    points = [_fake_point("cardiac passage", "synthetic", "doc-2", 0.9)]
    _install_fake_qdrant(monkeypatch, embed_text_mock, [points])
    _install_fake_reranker(monkeypatch, [[0.6]])

    await rag_agent.run_rag(findings, None)

    used_query = embed_text_mock.call_args_list[0].args[0]
    assert used_query == "chest pain coronary artery disease"


async def test_fallback_retries_with_simplified_query_when_scores_low(monkeypatch):
    findings = ClinicalFindings(
        symptoms=["headache", "dizziness"],
        history=["hypertension", "prior stroke"],
    )

    embed_text_mock = MagicMock(side_effect=lambda text: [0.0])
    low_points = [_fake_point("irrelevant passage", "synthetic", "doc-low", 0.9)]
    high_points = [_fake_point("relevant passage", "synthetic", "doc-high", 0.9)]
    _install_fake_qdrant(monkeypatch, embed_text_mock, [low_points, high_points])
    _install_fake_reranker(monkeypatch, [[0.1], [0.7]])

    result = await rag_agent.run_rag(findings, None)

    queries_used = [call.args[0] for call in embed_text_mock.call_args_list]
    assert queries_used == [
        "headache dizziness hypertension prior stroke",
        "headache dizziness",
    ]
    assert len(result.evidence) == 1
    assert result.evidence[0].text == "relevant passage"
    assert result.evidence[0].score == pytest.approx(0.7, abs=0.01)


async def test_fallback_not_triggered_when_scores_clear_threshold(monkeypatch):
    findings = ClinicalFindings(symptoms=["headache"], history=["hypertension"])

    embed_text_mock = MagicMock(side_effect=lambda text: [0.0])
    points = [_fake_point("decent passage", "synthetic", "doc-3", 0.9)]
    _install_fake_qdrant(monkeypatch, embed_text_mock, [points])
    _install_fake_reranker(monkeypatch, [[0.5]])

    await rag_agent.run_rag(findings, None)

    assert embed_text_mock.call_count == 1


async def test_no_findings_returns_empty_evidence_without_retrieval(monkeypatch):
    findings = ClinicalFindings()

    fake_client = MagicMock()
    monkeypatch.setattr(retriever, "get_qdrant_client", lambda: fake_client)
    fake_model = MagicMock()
    monkeypatch.setattr(reranker, "_get_model", lambda: fake_model)

    result = await rag_agent.run_rag(findings, None)

    assert result == RAGEvidence(evidence=[])
    fake_client.query_points.assert_not_called()
    fake_model.predict.assert_not_called()
