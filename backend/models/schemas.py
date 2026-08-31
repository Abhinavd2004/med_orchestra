"""Shared Pydantic schemas for MedOrchestrate.

Every agent and service imports its data shapes from here rather than
redefining them locally, so the JSON contracts between pipeline stages
stay consistent.
"""

from pydantic import BaseModel


class Patient(BaseModel):
    age: int
    sex: str


class CaseInput(BaseModel):
    case_id: str
    patient: Patient
    clinical_text: str | None = None
    medical_report: str | None = None
    image_path: str | None = None
    labs: dict = {}
    history: list[str] = []


class ClinicalFindings(BaseModel):
    demographics: dict = {}
    symptoms: list[str] = []
    history: list[str] = []
    labs: dict = {}
    imaging_text_findings: list[str] = []


class ImagingFindings(BaseModel):
    modality: str
    findings: list[str] = []
    confidence: float


class EvidenceItem(BaseModel):
    text: str
    source: str
    score: float


class RAGEvidence(BaseModel):
    evidence: list[EvidenceItem] = []


class LiveSource(BaseModel):
    title: str
    source: str
    url: str
    summary: str
    evidence_level: str


class LiveEvidence(BaseModel):
    sources: list[LiveSource] = []


class FusionResult(BaseModel):
    diagnoses: list[dict] = []
    overall_confidence: float
    conflicts: list[str] = []


class FinalReport(BaseModel):
    case_id: str
    patient: dict = {}
    diagnoses: list[dict] = []
    confidence: float
    evidence: list[dict] = []
    review_required: bool
    conflicts: list[str] = []
    imaging: dict | None = None
    optimizer_iterations: int = 0
    optimizer_iteration_log: list[dict] = []
    live_evidence_available: bool = True
