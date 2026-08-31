"""Tests for backend.tests.run_evaluation's rate-limit retry/backoff
wrapper. The evaluation run itself (real Gemini/Qdrant/PubMed) is
intentionally not something this pytest suite invokes — this validates
the retry/backoff logic in isolation, against fake exceptions shaped
like the real Gemini 429 errors this project has actually hit
(GenerateRequestsPerMinutePerProjectPerModel-FreeTier and
GenerateRequestsPerDayPerProjectPerModel-FreeTier).
"""

from unittest.mock import AsyncMock

import pytest

from backend.tests import run_evaluation


class _FakeRateLimitError(Exception):
    pass


def _per_minute_error(retry_seconds: float = 2.0) -> Exception:
    return _FakeRateLimitError(
        "ClientError: 429 RESOURCE_EXHAUSTED. {'error': {'quotaId': "
        f"'GenerateRequestsPerMinutePerProjectPerModel-FreeTier'}}}} Please retry in {retry_seconds}s."
    )


def _per_day_error() -> Exception:
    return _FakeRateLimitError(
        "ClientError: 429 RESOURCE_EXHAUSTED. {'error': {'quotaId': "
        "'GenerateRequestsPerDayPerProjectPerModel-FreeTier'}} Please retry in 30s."
    )


@pytest.fixture(autouse=True)
def _reset_daily_quota_warning():
    run_evaluation._daily_quota_warned = False
    yield
    run_evaluation._daily_quota_warned = False


async def test_retries_per_minute_rate_limit_and_eventually_succeeds(monkeypatch):
    monkeypatch.setattr(run_evaluation.asyncio, "sleep", AsyncMock())
    calls = {"count": 0}

    async def flaky(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] < 3:
            raise _per_minute_error(retry_seconds=0.01)
        return "ok"

    result = await run_evaluation.with_rate_limit_retry(flaky)()

    assert result == "ok"
    assert calls["count"] == 3


async def test_gives_up_after_max_retries_and_raises_last_error(monkeypatch):
    sleep_mock = AsyncMock()
    monkeypatch.setattr(run_evaluation.asyncio, "sleep", sleep_mock)
    calls = {"count": 0}

    async def always_fails(*args, **kwargs):
        calls["count"] += 1
        raise _per_minute_error(retry_seconds=0.01)

    with pytest.raises(_FakeRateLimitError):
        await run_evaluation.with_rate_limit_retry(always_fails)()

    assert calls["count"] == run_evaluation._RATE_LIMIT_MAX_RETRIES + 1
    assert sleep_mock.await_count == run_evaluation._RATE_LIMIT_MAX_RETRIES


async def test_daily_quota_error_is_not_retried(monkeypatch):
    sleep_mock = AsyncMock()
    monkeypatch.setattr(run_evaluation.asyncio, "sleep", sleep_mock)
    calls = {"count": 0}

    async def daily_exhausted(*args, **kwargs):
        calls["count"] += 1
        raise _per_day_error()

    with pytest.raises(_FakeRateLimitError):
        await run_evaluation.with_rate_limit_retry(daily_exhausted)()

    assert calls["count"] == 1  # no retry attempted at all
    sleep_mock.assert_not_called()


async def test_non_rate_limit_error_is_not_retried(monkeypatch):
    sleep_mock = AsyncMock()
    monkeypatch.setattr(run_evaluation.asyncio, "sleep", sleep_mock)
    calls = {"count": 0}

    async def other_error(*args, **kwargs):
        calls["count"] += 1
        raise ValueError("something unrelated broke")

    with pytest.raises(ValueError):
        await run_evaluation.with_rate_limit_retry(other_error)()

    assert calls["count"] == 1
    sleep_mock.assert_not_called()


def test_parse_retry_delay_seconds_extracts_suggested_delay():
    exc = _per_minute_error(retry_seconds=42.5)
    assert run_evaluation._parse_retry_delay_seconds(exc) == pytest.approx(43.5)


def test_parse_retry_delay_seconds_falls_back_to_default_when_unparseable():
    exc = _FakeRateLimitError("429 RESOURCE_EXHAUSTED with no retry hint")
    assert run_evaluation._parse_retry_delay_seconds(exc) == run_evaluation._RATE_LIMIT_DEFAULT_DELAY_SECONDS


def test_install_rate_limit_retries_wraps_all_three_entry_points(monkeypatch):
    from backend.agents import fusion_agent, optimizer_agent
    from backend.services import orchestrator

    original_clinical = orchestrator.extract_clinical_findings
    original_fuse = fusion_agent.fuse
    original_refine = optimizer_agent._refine_query

    run_evaluation.install_rate_limit_retries()
    try:
        assert orchestrator.extract_clinical_findings is not original_clinical
        assert run_evaluation.extract_clinical_findings is orchestrator.extract_clinical_findings
        assert fusion_agent.fuse is not original_fuse
        assert optimizer_agent._refine_query is not original_refine
    finally:
        orchestrator.extract_clinical_findings = original_clinical
        run_evaluation.extract_clinical_findings = original_clinical
        fusion_agent.fuse = original_fuse
        optimizer_agent._refine_query = original_refine
