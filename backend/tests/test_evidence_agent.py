"""Tests for backend.agents.evidence_agent.

httpx is mocked by installing a fake AsyncClient in place of
httpx.AsyncClient, covering success, timeout (with the documented
retry), and empty-results cases for search_pubmed. gather_live_evidence
is tested by mocking search_pubmed/search_medlineplus directly, to
isolate the merge + in-memory cache behavior from the HTTP layer.
"""

import httpx
import pytest

import backend.agents.evidence_agent as evidence_agent

ESEARCH_URL = evidence_agent.PUBMED_ESEARCH_URL
EFETCH_URL = evidence_agent.PUBMED_EFETCH_URL

PUBMED_ABSTRACT_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
<PubmedArticle>
<MedlineCitation>
<PMID Version="1">12345678</PMID>
<Article>
<ArticleTitle>Randomized Controlled Trial of Something Relevant</ArticleTitle>
<Abstract><AbstractText>This is the abstract text describing the trial results in detail.</AbstractText></Abstract>
<Journal><JournalIssue><PubDate><Year>2024</Year><Month>Jun</Month></PubDate></JournalIssue></Journal>
</Article>
</MedlineCitation>
</PubmedArticle>
</PubmedArticleSet>"""


class _FakeAsyncClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        return False

    async def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        result = self._responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


def _json_response(url: str, payload: dict) -> httpx.Response:
    return httpx.Response(200, json=payload, request=httpx.Request("GET", url))


def _xml_response(url: str, text: str) -> httpx.Response:
    return httpx.Response(200, content=text.encode("utf-8"), request=httpx.Request("GET", url))


def _install_fake_client(monkeypatch, responses):
    fake_client = _FakeAsyncClient(responses)
    monkeypatch.setattr(evidence_agent.httpx, "AsyncClient", lambda **kwargs: fake_client)
    return fake_client


async def test_search_pubmed_success(monkeypatch):
    esearch_payload = {"esearchresult": {"idlist": ["12345678"]}}
    fake_client = _install_fake_client(
        monkeypatch,
        [
            _json_response(ESEARCH_URL, esearch_payload),
            _xml_response(EFETCH_URL, PUBMED_ABSTRACT_XML),
        ],
    )

    results = await evidence_agent.search_pubmed("headache dizziness hypertension")

    assert len(results) == 1
    item = results[0]
    assert item["title"] == "Randomized Controlled Trial of Something Relevant"
    assert item["url"] == "https://pubmed.ncbi.nlm.nih.gov/12345678/"
    assert "abstract text" in item["summary"]
    assert item["evidence_level"] == "high"
    assert "2024" in item["source"]
    assert len(fake_client.calls) == 2


async def test_search_pubmed_empty_results_short_circuits_before_efetch(monkeypatch):
    esearch_payload = {"esearchresult": {"idlist": []}}
    fake_client = _install_fake_client(monkeypatch, [_json_response(ESEARCH_URL, esearch_payload)])

    results = await evidence_agent.search_pubmed("an extremely obscure query")

    assert results == []
    assert len(fake_client.calls) == 1


async def test_search_pubmed_timeout_returns_empty_list_after_one_retry(monkeypatch):
    fake_client = _install_fake_client(
        monkeypatch,
        [httpx.TimeoutException("timed out"), httpx.TimeoutException("timed out")],
    )

    results = await evidence_agent.search_pubmed("headache")

    assert results == []
    assert len(fake_client.calls) == 2  # initial attempt + 1 documented retry


async def test_gather_live_evidence_merges_pubmed_and_medlineplus_and_caches(monkeypatch):
    calls = {"pubmed": 0, "medlineplus": 0}

    async def fake_pubmed(query, max_results=5):
        calls["pubmed"] += 1
        return [
            {
                "title": "PM result",
                "source": "PubMed",
                "url": "https://pubmed.ncbi.nlm.nih.gov/1/",
                "summary": "s",
                "evidence_level": "moderate",
            }
        ]

    async def fake_medlineplus(query, max_results=3):
        calls["medlineplus"] += 1
        return [
            {
                "title": "MP result",
                "source": "MedlinePlus",
                "url": "https://medlineplus.gov/x.html",
                "summary": "s",
                "evidence_level": "moderate",
            }
        ]

    monkeypatch.setattr(evidence_agent, "search_pubmed", fake_pubmed)
    monkeypatch.setattr(evidence_agent, "search_medlineplus", fake_medlineplus)
    evidence_agent._cache.clear()

    result1 = await evidence_agent.gather_live_evidence("headache dizziness hypertension")
    result2 = await evidence_agent.gather_live_evidence("headache dizziness hypertension")

    titles = {source.title for source in result1.sources}
    assert titles == {"PM result", "MP result"}
    assert result1 == result2
    assert calls == {"pubmed": 1, "medlineplus": 1}  # second call served from cache


async def test_gather_live_evidence_returns_empty_when_both_sources_fail(monkeypatch):
    async def fake_empty(query, max_results=5):
        return []

    monkeypatch.setattr(evidence_agent, "search_pubmed", fake_empty)
    monkeypatch.setattr(evidence_agent, "search_medlineplus", fake_empty)
    evidence_agent._cache.clear()

    result = await evidence_agent.gather_live_evidence("a query with no live evidence")

    assert result.sources == []
