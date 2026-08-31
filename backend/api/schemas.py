"""API-layer request/response schemas.

Request/response bodies that map directly onto the shared schemas in
backend/models/schemas.py (CaseInput, FinalReport) are used as-is and
NOT redefined here. This file only adds API-specific shapes that have
no equivalent there: the review endpoint's request/response bodies.

POST /diagnose's multipart form fields are NOT modeled here as a single
Pydantic class — they're declared directly as Form(...)/File(...)
route parameters in routes.py, since that combination (form fields +
file upload validated together as one Pydantic model) isn't reliably
supported by the installed FastAPI/Starlette version (verified: FastAPI
0.141.1's Annotated[Model, Form()] pattern did not behave as documented
when combined with a UploadFile parameter — explicit per-field Form()
is the version-portable approach used instead).
"""

from typing import Literal

from pydantic import BaseModel


class ReviewRequest(BaseModel):
    decision: Literal["accept", "override", "annotate"]
    annotation: str | None = None
    reviewer: str


class ReviewResponse(BaseModel):
    id: int
    case_id: str
    decision: str
    annotation: str | None = None
    reviewer: str
    status: str
    timestamp: str
