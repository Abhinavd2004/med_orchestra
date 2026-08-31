"""Clinical extraction agent.

Converts unstructured clinical_text and/or medical_report strings into
the shared ClinicalFindings schema (backend/models/schemas.py) via a
schema-constrained Gemini extraction call. No custom NER model — this
is LLM extraction only, validated by Pydantic.
"""

import json
import os

from google import genai
from google.genai import types

from backend.models.schemas import ClinicalFindings

MODEL = "gemini-3.6-flash"

SYSTEM_PROMPT = """You are a clinical data extraction system. Given raw \
clinical text and/or a medical report, extract structured findings and \
return ONLY a single JSON object matching this exact shape — no prose, \
no markdown code fences, no explanation, just the JSON object:

{
  "demographics": {},
  "symptoms": [],
  "history": [],
  "labs": {},
  "imaging_text_findings": []
}

Rules:
- "demographics": any age/sex/patient identifiers mentioned in the text \
(e.g. {"age": 45, "sex": "male"}). Leave empty {} if none stated.
- "symptoms": list of symptoms/complaints as short normalized phrases.
- "history": list of past medical history items, normalized to full \
clinical terms (e.g. expand "HTN" to "hypertension", "DM" to "diabetes \
mellitus", "MI" to "myocardial infarction", "CAD" to "coronary artery \
disease").
- "labs": any lab values mentioned, as a dict of {test_name: value}, \
e.g. {"hemoglobin": "12.1"}. Use lowercase, human-readable test names.
- "imaging_text_findings": any imaging findings described in the text \
itself (not an actual image) e.g. mentions of "mild atrophy on prior CT".
- If a field has nothing to extract, return it as an empty dict/list — \
never omit a key.
- Output valid JSON only. Do not wrap it in markdown fences."""

CORRECTION_MESSAGE = (
    "Your previous response was not valid JSON matching the required "
    "schema. Return valid JSON only — a single JSON object with keys "
    "demographics, symptoms, history, labs, imaging_text_findings. No "
    "prose, no markdown fences, no explanation."
)


def _get_client() -> genai.Client:
    return genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


def _build_user_content(clinical_text: str | None, medical_report: str | None) -> str:
    parts = []
    if clinical_text:
        parts.append(f"Clinical text:\n{clinical_text}")
    if medical_report:
        parts.append(f"Medical report:\n{medical_report}")
    return "\n\n".join(parts)


def _user_turn(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def _model_turn(text: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part.from_text(text=text)])


def _extract_text(response) -> str:
    return response.text


def _parse(raw: str) -> ClinicalFindings:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
    data = json.loads(cleaned)
    return ClinicalFindings(**data)


async def extract_clinical_findings(
    clinical_text: str | None, medical_report: str | None
) -> ClinicalFindings:
    if not clinical_text and not medical_report:
        return ClinicalFindings()

    client = _get_client()
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        max_output_tokens=1024,
    )
    contents = [_user_turn(_build_user_content(clinical_text, medical_report))]

    response = await client.aio.models.generate_content(
        model=MODEL,
        contents=contents,
        config=config,
    )
    raw = _extract_text(response)

    try:
        return _parse(raw)
    except (json.JSONDecodeError, ValueError) as first_error:
        contents.append(_model_turn(raw))
        contents.append(_user_turn(CORRECTION_MESSAGE))

        retry_response = await client.aio.models.generate_content(
            model=MODEL,
            contents=contents,
            config=config,
        )
        retry_raw = _extract_text(retry_response)

        try:
            return _parse(retry_raw)
        except (json.JSONDecodeError, ValueError) as second_error:
            raise ValueError(
                "clinical_agent: failed to obtain valid ClinicalFindings JSON "
                f"from Gemini after one retry. First error: {first_error!r}; "
                f"retry error: {second_error!r}; raw retry response: {retry_raw!r}"
            ) from second_error
