"""Live evidence agent.

Retrieves CURRENT evidence not in the offline knowledge base
(backend/rag/*) from two keyless public sources:

  - PubMed, via NCBI E-utilities (esearch + efetch) — the primary
    source.
  - MedlinePlus Health Topics, via NLM's public wsearch API — this
    prototype's one additional "guideline-adjacent" source. Honest
    note: MedlinePlus is a consumer-health reference curated by the
    National Library of Medicine, NOT a formal clinical practice
    guideline body like WHO or NICE. It was chosen because it requires
    no API key and has a stable public response shape (confirmed live
    against both APIs while writing this module); swapping in a real
    WHO/NICE search is future work if either exposes something
    similarly keyless.

Both are normalized into the shared LiveEvidence schema. Network calls
use a documented timeout + one retry; any failure (timeout, HTTP error,
malformed response) is caught per-source and yields zero results from
that source rather than raising — the overall pipeline must keep
working with offline (RAG) evidence alone if live evidence is
unavailable. An empty LiveEvidence.sources list IS the "live evidence
unavailable" signal callers check for upstream (there's no separate
flag in the shared schema — see backend/models/schemas.py).

A simple in-memory dict cache (keyed by the exact query string) avoids
repeat network calls within a process/session. It is not persisted and
is cleared on process restart — not a substitute for a real cache.

Deliberate scope simplification: the spec allows either "an abstract
snippet or auto-summarized via an LLM if the abstract is long" for
PubMed summaries. This module always truncates (the "abstract snippet"
option), rather than calling Gemini to summarize — kept dependency-
free so this agent's core function doesn't depend on a configured LLM
API key, in keeping with this module's own "never raise, degrade
gracefully" contract. Swapping in Gemini-based summarization for very
long abstracts is a straightforward future enhancement (see
backend/agents/clinical_agent.py for the established Gemini-call
pattern to reuse).
"""

import asyncio
import html
import re
from xml.etree import ElementTree

import httpx

from backend.models.schemas import LiveEvidence

PUBMED_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
MEDLINEPLUS_URL = "https://wsearch.nlm.nih.gov/ws/query"

HTTP_TIMEOUT_SECONDS = 10.0
HTTP_MAX_RETRIES = 1  # one retry on top of the initial attempt

SUMMARY_MAX_CHARS = 400

# --- Evidence-level heuristic --------------------------------------------
# PROTOTYPE SIMPLIFICATION — a plain keyword match against the article
# title, NOT a validated evidence-grading system (no GRADE, no Oxford
# CEBM levels-of-evidence methodology applied). It exists to give a
# clinician a rough, immediately-legible signal, not a certified grade.
HIGH_EVIDENCE_KEYWORDS = [
    "guideline",
    "meta-analysis",
    "meta analysis",
    "systematic review",
    "randomized controlled trial",
    "randomised controlled trial",
    " rct ",
]
LOW_EVIDENCE_KEYWORDS = [
    "case report",
    "case series",
    "letter",
    "editorial",
    "expert opinion",
]


def _evidence_level(title: str) -> str:
    lowered = f" {title.lower()} "
    if any(keyword in lowered for keyword in HIGH_EVIDENCE_KEYWORDS):
        return "high"
    if any(keyword in lowered for keyword in LOW_EVIDENCE_KEYWORDS):
        return "low"
    return "moderate"


def _strip_html(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def _truncate(text: str, max_chars: int = SUMMARY_MAX_CHARS) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "..."


_cache: dict[str, LiveEvidence] = {}


async def _get_with_retry(client: httpx.AsyncClient, url: str, params: dict) -> httpx.Response:
    last_exc: Exception | None = None
    for _attempt in range(HTTP_MAX_RETRIES + 1):
        try:
            response = await client.get(url, params=params, timeout=HTTP_TIMEOUT_SECONDS)
            response.raise_for_status()
            return response
        except httpx.HTTPError as exc:
            last_exc = exc
    raise last_exc


def _format_pub_date(pub_date_elem) -> str | None:
    year = pub_date_elem.findtext("Year")
    month = pub_date_elem.findtext("Month")
    if year and month:
        return f"{month} {year}"
    if year:
        return year
    return pub_date_elem.findtext("MedlineDate")


def _parse_pubmed_xml(xml_text: str) -> list[dict]:
    root = ElementTree.fromstring(xml_text)
    results = []
    for article in root.findall(".//PubmedArticle"):
        pmid_elem = article.find(".//PMID")
        title_elem = article.find(".//ArticleTitle")
        if pmid_elem is None or title_elem is None or not pmid_elem.text:
            continue
        pmid = pmid_elem.text
        title = "".join(title_elem.itertext()).strip()

        abstract_parts = [
            "".join(elem.itertext()) for elem in article.findall(".//Abstract/AbstractText")
        ]
        abstract = " ".join(part.strip() for part in abstract_parts if part.strip())
        summary = _truncate(abstract) if abstract else "No abstract available."

        pub_date_elem = article.find(".//Article/Journal/JournalIssue/PubDate")
        pub_date = _format_pub_date(pub_date_elem) if pub_date_elem is not None else None
        source = f"PubMed ({pub_date})" if pub_date else "PubMed"

        results.append(
            {
                "title": title,
                "source": source,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "summary": summary,
                "evidence_level": _evidence_level(title),
            }
        )
    return results


async def search_pubmed(query: str, max_results: int = 5) -> list[dict]:
    """Search PubMed via NCBI E-utilities (esearch for PMIDs, then
    efetch for title/abstract/date). Returns a list of dicts shaped
    like LiveSource: {title, source, url, summary, evidence_level}.
    Returns [] on any failure — timeout, HTTP error, no results, or a
    malformed response — never raises.
    """
    try:
        async with httpx.AsyncClient() as client:
            esearch_response = await _get_with_retry(
                client,
                PUBMED_ESEARCH_URL,
                {"db": "pubmed", "term": query, "retmax": max_results, "retmode": "json"},
            )
            pmids = esearch_response.json().get("esearchresult", {}).get("idlist", [])
            if not pmids:
                return []

            efetch_response = await _get_with_retry(
                client,
                PUBMED_EFETCH_URL,
                {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "rettype": "abstract"},
            )
            return _parse_pubmed_xml(efetch_response.text)
    except Exception:
        return []


def _parse_medlineplus_xml(xml_text: str) -> list[dict]:
    root = ElementTree.fromstring(xml_text)
    results = []
    for document in root.findall(".//document"):
        url = document.get("url")
        title = None
        snippet = None
        full_summary = None
        for content in document.findall("content"):
            name = content.get("name")
            if name == "title" and title is None:
                title = _strip_html(content.text)
            elif name == "snippet" and snippet is None:
                snippet = _strip_html(content.text)
            elif name == "FullSummary" and full_summary is None:
                full_summary = _strip_html(content.text)
        if not title or not url:
            continue

        summary_source = full_summary or snippet or ""
        results.append(
            {
                "title": title,
                "source": "MedlinePlus",
                "url": url,
                "summary": _truncate(summary_source) if summary_source else "No summary available.",
                # Fixed, not keyword-derived: MedlinePlus is a curated
                # reference source, not a specific graded study.
                "evidence_level": "moderate",
            }
        )
    return results


async def search_medlineplus(query: str, max_results: int = 3) -> list[dict]:
    """Search MedlinePlus Health Topics via NLM's public wsearch API.
    Returns a list of dicts shaped like LiveSource. Returns [] on any
    failure — never raises. See module docstring for why this is used
    as the "guideline source" and its honest limitations.
    """
    try:
        async with httpx.AsyncClient() as client:
            response = await _get_with_retry(
                client,
                MEDLINEPLUS_URL,
                {"db": "healthTopics", "term": query, "retmax": max_results},
            )
            return _parse_medlineplus_xml(response.text)
    except Exception:
        return []


async def gather_live_evidence(query: str) -> LiveEvidence:
    """Fetch and merge PubMed + MedlinePlus results for `query` into a
    single LiveEvidence, cached in-process by exact query string.
    Never raises: a per-source failure just contributes zero results
    from that source, and if both fail, this returns
    LiveEvidence(sources=[]) so the pipeline can continue with offline
    (RAG) evidence alone.
    """
    if query in _cache:
        return _cache[query]

    pubmed_results, medlineplus_results = await asyncio.gather(
        search_pubmed(query), search_medlineplus(query)
    )

    evidence = LiveEvidence(sources=pubmed_results + medlineplus_results)
    _cache[query] = evidence
    return evidence
