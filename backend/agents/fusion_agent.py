"""Fusion agent.

Combines ClinicalFindings, ImagingFindings (optional), RAGEvidence, and
LiveEvidence into a single ranked differential diagnosis via a
schema-constrained Gemini call. Works with any subset of inputs
present — imaging may be None, rag.evidence and live.sources may both
be empty; the prompt describes only what's actually there, never
inventing placeholder data for missing pieces.

overall_confidence here is a RAW fusion-model confidence signal — this
agent's own reasoning-based estimate, not the final blended score.
Phase 6's confidence.py combines this with other signals (S_rag, S_web,
A) via the documented w1/w2/w3 formula; that blending is explicitly out
of scope here.

Anti-hallucination: the prompt explicitly forbids inventing citations —
every supporting_evidence string must be traceable to something
actually present in rag.evidence or live.sources. This is a prompt
instruction, not a mechanically enforced guarantee (there's no
post-hoc verification that a returned string is a substring of the
input evidence) — the same class of limitation as clinical_agent.py's
extraction accuracy.
"""

import json
import os

from google import genai
from google.genai import types

from backend.models.schemas import (
    ClinicalFindings,
    FusionResult,
    ImagingFindings,
    LiveEvidence,
    RAGEvidence,
)

MODEL = "gemini-3.6-flash"

SYSTEM_PROMPT = """You are a clinical reasoning system producing a ranked \
differential diagnosis from the evidence given to you. Return ONLY a \
single JSON object — no prose, no markdown code fences, no explanation \
— matching this exact shape:

{
  "diagnoses": [
    {"name": "<string>", "confidence": <float 0-1>, "supporting_evidence": ["<string>", ...], "rank": <int, starting at 1>}
  ],
  "overall_confidence": <float 0-1>,
  "conflicts": ["<string>", ...]
}

Rules:
- Rank diagnoses most-to-least likely, "rank" starting at 1.
- "confidence" per diagnosis and "overall_confidence" are your own
  reasoning-based estimates (0 = no support, 1 = fully supported), not
  a formal statistical calculation.
- CRITICAL: every string in "supporting_evidence" MUST be a claim that
  is actually present in the RAG evidence or live evidence given to
  you below. Do NOT invent, fabricate, or paraphrase beyond
  recognition a citation that isn't there. If a diagnosis has little
  or no supporting text from the given evidence, say so honestly with
  a lower confidence rather than inventing support for it.
- If different evidence sources disagree — e.g. imaging findings point
  toward one diagnosis while RAG or live evidence points toward
  another, or RAG and live evidence conflict with each other —
  describe each disagreement as one short, human-readable string in
  "conflicts". If there is no disagreement, "conflicts" must be [].
- If little or no evidence is given, you may return a short or empty
  "diagnoses" list, but "overall_confidence" must honestly reflect
  that lack of evidence (i.e. it should be low).
- Output valid JSON only. Do not wrap it in markdown fences."""

CORRECTION_MESSAGE = (
    "Your previous response was not valid JSON matching the required "
    "schema. Return valid JSON only — a single JSON object with keys "
    "diagnoses, overall_confidence, conflicts, structured exactly as "
    "instructed. No prose, no markdown fences, no explanation."
)


def _get_client() -> genai.Client:
    return genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


def _format_rag_evidence(rag: RAGEvidence) -> str:
    if not rag.evidence:
        return "(none provided)"
    return "\n".join(
        f"{i}. [{item.source}, score={item.score:.2f}] {item.text}"
        for i, item in enumerate(rag.evidence, start=1)
    )


def _format_live_evidence(live: LiveEvidence) -> str:
    if not live.sources:
        return "(none provided)"
    return "\n".join(
        f"{i}. [{item.source}, evidence_level={item.evidence_level}] "
        f"{item.title} — {item.summary} ({item.url})"
        for i, item in enumerate(live.sources, start=1)
    )


def _build_user_content(
    clinical: ClinicalFindings,
    imaging: ImagingFindings | None,
    rag: RAGEvidence,
    live: LiveEvidence,
) -> str:
    if imaging is not None:
        imaging_block = (
            f"Modality: {imaging.modality}\n"
            f"Findings: {', '.join(imaging.findings) if imaging.findings else '(none)'}\n"
            f"Imaging model confidence: {imaging.confidence:.2f}"
        )
    else:
        imaging_block = "(no imaging performed for this case)"

    return f"""Clinical findings:
Demographics: {clinical.demographics or '(none provided)'}
Symptoms: {', '.join(clinical.symptoms) if clinical.symptoms else '(none provided)'}
History: {', '.join(clinical.history) if clinical.history else '(none provided)'}
Labs: {clinical.labs or '(none provided)'}
Imaging-related findings mentioned in clinical text/reports (not an actual image): {', '.join(clinical.imaging_text_findings) if clinical.imaging_text_findings else '(none provided)'}

Imaging analysis:
{imaging_block}

Retrieved offline evidence (RAG):
{_format_rag_evidence(rag)}

Live evidence (current literature/references):
{_format_live_evidence(live)}"""


def _extract_text(response) -> str:
    return response.text


def _parse(raw: str) -> FusionResult:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
    data = json.loads(cleaned)
    return FusionResult(**data)


async def fuse(
    clinical: ClinicalFindings,
    imaging: ImagingFindings | None,
    rag: RAGEvidence,
    live: LiveEvidence,
) -> FusionResult:
    client = _get_client()
    config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, max_output_tokens=2048)
    contents = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=_build_user_content(clinical, imaging, rag, live))],
        )
    ]

    response = await client.aio.models.generate_content(model=MODEL, contents=contents, config=config)
    raw = _extract_text(response)

    try:
        return _parse(raw)
    except (json.JSONDecodeError, ValueError) as first_error:
        contents.append(types.Content(role="model", parts=[types.Part.from_text(text=raw)]))
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=CORRECTION_MESSAGE)]))

        retry_response = await client.aio.models.generate_content(
            model=MODEL, contents=contents, config=config
        )
        retry_raw = _extract_text(retry_response)

        try:
            return _parse(retry_raw)
        except (json.JSONDecodeError, ValueError) as second_error:
            raise ValueError(
                "fusion_agent: failed to obtain valid FusionResult JSON from "
                f"Gemini after one retry. First error: {first_error!r}; retry "
                f"error: {second_error!r}; raw retry response: {retry_raw!r}"
            ) from second_error
