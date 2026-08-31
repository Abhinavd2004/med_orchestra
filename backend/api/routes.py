"""API routes.

POST /diagnose is multipart/form-data (not JSON) so an optional image
file can be uploaded alongside the case's text fields in one request.
Form fields are declared explicitly rather than as a single Pydantic
model — see api/schemas.py's docstring for why.
"""

import json
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import ValidationError

from backend.agents.imaging_agent import SUPPORTED_EXTENSIONS
from backend.api.schemas import ReviewRequest, ReviewResponse
from backend.models.schemas import CaseInput, FinalReport, Patient
from backend.services import storage
from backend.services.logging import log_event
from backend.services.orchestrator import run_case

router = APIRouter()

UPLOAD_DIR = Path("data/images/uploads")


@router.post("/diagnose", response_model=FinalReport)
async def diagnose(
    patient_age: int = Form(...),
    patient_sex: str = Form(...),
    case_id: str | None = Form(None),
    clinical_text: str | None = Form(None),
    medical_report: str | None = Form(None),
    labs: str | None = Form(None),
    history: str | None = Form(None),
    image: UploadFile | None = File(None),
) -> FinalReport:
    resolved_case_id = case_id or f"case_{uuid.uuid4().hex[:12]}"

    try:
        labs_dict = json.loads(labs) if labs else {}
    except json.JSONDecodeError:
        raise HTTPException(status_code=422, detail="labs must be a JSON object string, e.g. '{\"hemoglobin\": \"12.1\"}'")

    try:
        history_list = json.loads(history) if history else []
    except json.JSONDecodeError:
        raise HTTPException(status_code=422, detail='history must be a JSON array string, e.g. \'["hypertension"]\'')

    image_path: str | None = None
    if image is not None and image.filename:
        suffix = Path(image.filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=422,
                detail=f"Unsupported image type {suffix!r}; supported types: {sorted(SUPPORTED_EXTENSIONS)}",
            )
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        image_path = str(UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}")
        Path(image_path).write_bytes(await image.read())

    try:
        case = CaseInput(
            case_id=resolved_case_id,
            patient=Patient(age=patient_age, sex=patient_sex),
            clinical_text=clinical_text,
            medical_report=medical_report,
            image_path=image_path,
            labs=labs_dict,
            history=history_list,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=json.loads(exc.json()))

    storage.save_case(case)

    # Synchronous for this first version: the client waits for the full
    # pipeline (Gemini + Qdrant + PubMed/MedlinePlus calls — potentially
    # several seconds) in one request/response cycle, and this returns
    # the FinalReport directly rather than {"status": "processing"}.
    # Async polling (submit -> 202 Accepted -> poll GET
    # /diagnose/{case_id} for pending/completed) is a documented
    # fast-follow once this end-to-end path is proven working.
    try:
        report = await run_case(case)
    except Exception as exc:
        log_event(
            agent_name="api",
            iteration=0,
            status="failure",
            case_id=resolved_case_id,
            confidence=None,
            latency_ms=None,
            error=f"{type(exc).__name__}: {exc}",
        )
        raise HTTPException(status_code=500, detail="Internal server error while processing the case")

    storage.save_report(resolved_case_id, report)
    return report


@router.get("/diagnose/{case_id}", response_model=FinalReport)
async def get_diagnosis(case_id: str) -> FinalReport:
    report = storage.get_report(case_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"No report found for case_id {case_id!r}")
    return report


@router.post("/review/{case_id}", response_model=ReviewResponse)
async def submit_review(case_id: str, review: ReviewRequest) -> ReviewResponse:
    if storage.get_report(case_id) is None:
        raise HTTPException(status_code=404, detail=f"No report found for case_id {case_id!r}")

    saved = storage.save_review(case_id, review.model_dump())

    return ReviewResponse(
        id=saved["id"],
        case_id=case_id,
        decision=saved["decision"],
        annotation=saved["annotation"],
        reviewer=saved["reviewer"],
        status="recorded",
        timestamp=saved["timestamp"],
    )


@router.get("/review/{case_id}", response_model=list[ReviewResponse])
async def get_case_reviews(case_id: str) -> list[ReviewResponse]:
    reviews = storage.get_reviews(case_id)
    if not reviews:
        raise HTTPException(status_code=404, detail=f"No reviews found for case_id {case_id!r}")

    return [
        ReviewResponse(
            id=r["id"],
            case_id=r["case_id"],
            decision=r["decision"],
            annotation=r["annotation"],
            reviewer=r["reviewer"],
            status="recorded",
            timestamp=r["timestamp"],
        )
        for r in reviews
    ]
