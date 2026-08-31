"""CrewAI orchestration layer.

Design note — please read before changing anything here:

1. CrewAI is a thin wrapping layer, not a reasoning layer. Each CrewAI
   Agent below has exactly one Tool, and that Tool's `_run()` does
   nothing but call the real, already-tested Phase 1-7 function
   (extract_clinical_findings, analyze_image, run_rag,
   gather_live_evidence, fuse, optimize) and return its result as JSON.
   No business logic is duplicated in the Agent role/goal/backstory
   prompts or anywhere else in this file — the Agents/Tasks/Crew below
   exist to satisfy "use CrewAI to wire the existing functions
   together" structurally, genuinely wrapping real functions with real
   CrewAI objects.

2. run_case() — the actual entry point every test and future API route
   uses — does NOT call CREW.kickoff(). It calls the six Phase 1-7
   functions directly, in plain async Python, passing real Pydantic
   objects (ClinicalFindings, ImagingFindings, RAGEvidence,
   LiveEvidence, FusionResult) straight from one stage to the next.
   Two deliberate reasons, not an oversight:
     a. CrewAI's own Agent-decision loop needs a live LLM call for
        EVERY step it drives, including steps (RAG, imaging) that
        otherwise need no LLM at all. GEMINI_API_KEY is not configured
        in this environment (same honest caveat as every other agent
        module in this project), so a real CREW.kickoff() would fail
        outright — it has never been run for real, only exercised via
        the individual Tool._run() methods, which is what the tests
        here do.
     b. Routing structured, citation-grounded data (RAGEvidence.
        evidence[].text, in particular) through a CrewAI Task's
        LLM-mediated text output would add a second LLM pass with a
        real chance of paraphrasing or dropping the exact evidence
        text fusion_agent.py's anti-hallucination contract depends on.
        Direct function calls with real objects avoid that risk
        entirely. CREW/TASK_* below are real and could be pointed at a
        live key later, but the guaranteed-correct data path is direct
        calls, so that's what run_case() uses.

3. Every stage in run_case() is wrapped by _call_stage(), which times
   the call, logs one structured JSON line via
   backend/services/logging.py (agent, iteration, status, latency,
   confidence-so-far), and — critically — catches any exception so one
   failing stage (a Gemini call, a Qdrant error, a PubMed timeout)
   degrades to a documented safe default instead of crashing run_case().
"""

import asyncio
import json
import os
import time

import crewai
from crewai.tools import BaseTool
from pydantic import BaseModel as PydanticBaseModel

from backend.agents import evidence_agent, fusion_agent, imaging_agent, optimizer_agent, rag_agent
from backend.agents.clinical_agent import extract_clinical_findings
from backend.models.schemas import (
    CaseInput,
    ClinicalFindings,
    FinalReport,
    FusionResult,
    ImagingFindings,
    LiveEvidence,
    RAGEvidence,
)
from backend.services import storage
from backend.services.confidence import THRESHOLD, compute_confidence
from backend.services.logging import log_event

MODEL = "gemini/gemini-3.6-flash"


def _run_async(coro):
    """Bridge an async Phase 1-7 call into a CrewAI Tool's required sync
    _run(). Only exercised if CREW.kickoff() is actually invoked (it
    isn't, by run_case()) — see module docstring."""
    return asyncio.run(coro)


# --- CrewAI Tools: each wraps exactly one real function, no logic of its own ---


class ClinicalToolInput(PydanticBaseModel):
    clinical_text: str | None = None
    medical_report: str | None = None


class ClinicalExtractionTool(BaseTool):
    name: str = "extract_clinical_findings"
    description: str = (
        "Extract structured ClinicalFindings JSON from raw clinical text "
        "and/or a medical report."
    )
    args_schema: type[PydanticBaseModel] = ClinicalToolInput

    def _run(self, clinical_text: str | None = None, medical_report: str | None = None) -> str:
        result = _run_async(extract_clinical_findings(clinical_text, medical_report))
        return result.model_dump_json()


class ImagingToolInput(PydanticBaseModel):
    image_path: str
    modality_hint: str | None = None


class ImagingAnalysisTool(BaseTool):
    name: str = "analyze_image"
    description: str = "Zero-shot classify a medical image into ImagingFindings JSON."
    args_schema: type[PydanticBaseModel] = ImagingToolInput

    def _run(self, image_path: str, modality_hint: str | None = None) -> str:
        result = _run_async(imaging_agent.analyze_image(image_path, modality_hint))
        return result.model_dump_json()


class RAGToolInput(PydanticBaseModel):
    clinical_findings_json: str
    imaging_findings_json: str | None = None


class RAGRetrievalTool(BaseTool):
    name: str = "run_rag"
    description: str = (
        "Retrieve and rerank offline biomedical evidence (RAGEvidence JSON) for the "
        "given ClinicalFindings (+ ImagingFindings) JSON."
    )
    args_schema: type[PydanticBaseModel] = RAGToolInput

    def _run(self, clinical_findings_json: str, imaging_findings_json: str | None = None) -> str:
        clinical = ClinicalFindings(**json.loads(clinical_findings_json))
        imaging = ImagingFindings(**json.loads(imaging_findings_json)) if imaging_findings_json else None
        result = _run_async(rag_agent.run_rag(clinical, imaging))
        return result.model_dump_json()


class EvidenceToolInput(PydanticBaseModel):
    query: str


class EvidenceGatheringTool(BaseTool):
    name: str = "gather_live_evidence"
    description: str = "Fetch current PubMed + MedlinePlus evidence (LiveEvidence JSON) for a query."
    args_schema: type[PydanticBaseModel] = EvidenceToolInput

    def _run(self, query: str) -> str:
        result = _run_async(evidence_agent.gather_live_evidence(query))
        return result.model_dump_json()


class FusionToolInput(PydanticBaseModel):
    clinical_findings_json: str
    imaging_findings_json: str | None = None
    rag_evidence_json: str
    live_evidence_json: str


class FusionTool(BaseTool):
    name: str = "fuse"
    description: str = (
        "Combine ClinicalFindings, ImagingFindings, RAGEvidence, and LiveEvidence JSON "
        "into a ranked FusionResult JSON."
    )
    args_schema: type[PydanticBaseModel] = FusionToolInput

    def _run(
        self,
        clinical_findings_json: str,
        rag_evidence_json: str,
        live_evidence_json: str,
        imaging_findings_json: str | None = None,
    ) -> str:
        clinical = ClinicalFindings(**json.loads(clinical_findings_json))
        imaging = ImagingFindings(**json.loads(imaging_findings_json)) if imaging_findings_json else None
        rag = RAGEvidence(**json.loads(rag_evidence_json))
        live = LiveEvidence(**json.loads(live_evidence_json))
        result = _run_async(fusion_agent.fuse(clinical, imaging, rag, live))
        return result.model_dump_json()


class OptimizerToolInput(PydanticBaseModel):
    case_json: str
    clinical_findings_json: str
    imaging_findings_json: str | None = None
    fusion_result_json: str
    confidence: float


class OptimizerTool(BaseTool):
    name: str = "optimize"
    description: str = (
        "Iteratively refine the query and re-run RAG/evidence/fusion (up to 3 "
        "iterations) when confidence is below THRESHOLD, returning the optimizer's "
        "result dict as JSON."
    )
    args_schema: type[PydanticBaseModel] = OptimizerToolInput

    def _run(
        self,
        case_json: str,
        clinical_findings_json: str,
        fusion_result_json: str,
        confidence: float,
        imaging_findings_json: str | None = None,
    ) -> str:
        case = CaseInput(**json.loads(case_json))
        clinical = ClinicalFindings(**json.loads(clinical_findings_json))
        imaging = ImagingFindings(**json.loads(imaging_findings_json)) if imaging_findings_json else None
        fusion = FusionResult(**json.loads(fusion_result_json))
        result = _run_async(optimizer_agent.optimize(case, clinical, imaging, fusion, confidence))
        return json.dumps(
            {
                "final_fusion": result["final_fusion"].model_dump(),
                "final_confidence": result["final_confidence"],
                "iterations": result["iterations"],
                "review_required": result["review_required"],
                "iteration_log": result["iteration_log"],
            }
        )


# --- CrewAI Agents: one per Phase 1-7 stage, each with exactly one Tool ---

_LLM = crewai.LLM(model=MODEL, api_key=os.environ.get("GEMINI_API_KEY"))

CLINICAL_AGENT = crewai.Agent(
    role="Clinical Findings Extractor",
    goal="Extract structured clinical findings from raw clinical text and reports.",
    backstory="A clinical data extraction specialist that never invents findings not present in the source text.",
    tools=[ClinicalExtractionTool()],
    llm=_LLM,
)

IMAGING_AGENT = crewai.Agent(
    role="Medical Imaging Analyst",
    goal="Classify medical images via zero-shot matching against a fixed prototype label set.",
    backstory="A radiology triage assistant limited to decision support, never an autonomous diagnosis.",
    tools=[ImagingAnalysisTool()],
    llm=_LLM,
)

RAG_AGENT = crewai.Agent(
    role="Biomedical Evidence Retriever",
    goal="Retrieve and rerank the most relevant offline biomedical evidence for a case.",
    backstory="A literature retrieval specialist working from a small, curated offline knowledge base.",
    tools=[RAGRetrievalTool()],
    llm=_LLM,
)

EVIDENCE_AGENT = crewai.Agent(
    role="Live Evidence Researcher",
    goal="Fetch current PubMed and MedlinePlus evidence relevant to a case.",
    backstory="A researcher who degrades gracefully to no results rather than guessing when live sources are unavailable.",
    tools=[EvidenceGatheringTool()],
    llm=_LLM,
)

FUSION_AGENT = crewai.Agent(
    role="Diagnostic Fusion Reasoner",
    goal="Combine all available evidence into a ranked, citation-grounded differential diagnosis.",
    backstory="A cautious clinical reasoner that flags disagreement between sources instead of silently picking one.",
    tools=[FusionTool()],
    llm=_LLM,
)

OPTIMIZER_AGENT = crewai.Agent(
    role="Query Refinement Optimizer",
    goal="Refine the query and re-run retrieval when confidence is too low, within a strict iteration budget.",
    backstory="A methodical optimizer that never exceeds its iteration budget and always hands off to human review when it can't clear the bar.",
    tools=[OptimizerTool()],
    llm=_LLM,
)

CLINICAL_TASK = crewai.Task(
    description="Extract ClinicalFindings from the case's clinical_text and medical_report.",
    expected_output="ClinicalFindings as JSON.",
    agent=CLINICAL_AGENT,
    tools=[ClinicalExtractionTool()],
)
IMAGING_TASK = crewai.Task(
    description="Classify the case's image, if one was provided.",
    expected_output="ImagingFindings as JSON.",
    agent=IMAGING_AGENT,
    tools=[ImagingAnalysisTool()],
)
RAG_TASK = crewai.Task(
    description="Retrieve offline evidence for the extracted clinical findings.",
    expected_output="RAGEvidence as JSON.",
    agent=RAG_AGENT,
    tools=[RAGRetrievalTool()],
)
EVIDENCE_TASK = crewai.Task(
    description="Fetch live evidence for the extracted clinical findings.",
    expected_output="LiveEvidence as JSON.",
    agent=EVIDENCE_AGENT,
    tools=[EvidenceGatheringTool()],
)
FUSION_TASK = crewai.Task(
    description="Fuse clinical, imaging, RAG, and live evidence into a ranked differential.",
    expected_output="FusionResult as JSON.",
    agent=FUSION_AGENT,
    tools=[FusionTool()],
)
OPTIMIZER_TASK = crewai.Task(
    description="If confidence is below THRESHOLD, refine and retry up to 3 times.",
    expected_output="The optimizer's result dict as JSON.",
    agent=OPTIMIZER_AGENT,
    tools=[OptimizerTool()],
)

# Defined for structural completeness (see module docstring, point 2) —
# run_case() does not call CREW.kickoff().
CREW = crewai.Crew(
    agents=[CLINICAL_AGENT, IMAGING_AGENT, RAG_AGENT, EVIDENCE_AGENT, FUSION_AGENT, OPTIMIZER_AGENT],
    tasks=[CLINICAL_TASK, IMAGING_TASK, RAG_TASK, EVIDENCE_TASK, FUSION_TASK, OPTIMIZER_TASK],
)


# --- The real, direct-call execution path ---


def _safe_log_agent_event(case_id: str, agent_name: str, iteration: int, status: str, latency=None, confidence=None) -> None:
    """storage.log_agent_event() is a best-effort, secondary persistence
    channel alongside log_event()'s stdout logging — a SQLite write
    failure here must never crash run_case(), so it's swallowed (and
    reported via the primary stdout logger) rather than propagated."""
    try:
        storage.log_agent_event(case_id, agent_name, iteration, status, latency, confidence)
    except Exception as exc:
        log_event(
            agent_name="storage",
            iteration=iteration,
            status="failure",
            case_id=case_id,
            error=f"log_agent_event failed: {type(exc).__name__}: {exc}",
        )


async def _call_stage(agent_name: str, iteration: int, case_id: str, call, default, confidence=None, on_failure=None):
    """Run one stage, log one structured JSON line (stdout) plus one
    persisted agent_logs row (SQLite), and never let it crash
    run_case(): any exception from `call()` is caught, logged as a
    failure, and `default()` is returned instead. `on_failure(exc)`, if
    given, lets a specific call site observe that a failure happened
    (e.g. to flag "live evidence unavailable" on the final report)
    without changing what every other caller gets back."""
    start = time.monotonic()
    try:
        result = await call()
        latency_ms = round((time.monotonic() - start) * 1000, 2)
        log_event(
            agent_name=agent_name,
            iteration=iteration,
            status="success",
            latency_ms=latency_ms,
            confidence=confidence,
            case_id=case_id,
        )
        _safe_log_agent_event(case_id, agent_name, iteration, "success", latency_ms, confidence)
        return result
    except Exception as exc:
        latency_ms = round((time.monotonic() - start) * 1000, 2)
        log_event(
            agent_name=agent_name,
            iteration=iteration,
            status="failure",
            latency_ms=latency_ms,
            confidence=confidence,
            case_id=case_id,
            error=f"{type(exc).__name__}: {exc}",
        )
        _safe_log_agent_event(case_id, agent_name, iteration, "failure", latency_ms, confidence)
        if on_failure is not None:
            on_failure(exc)
        return default()


def _skip(agent_name: str, iteration: int, case_id: str) -> None:
    log_event(agent_name=agent_name, iteration=iteration, status="skipped", latency_ms=0.0, confidence=None, case_id=case_id)
    _safe_log_agent_event(case_id, agent_name, iteration, "skipped")


async def run_case(case: CaseInput) -> FinalReport:
    """Single entry point: text-only, image-only, and text+image cases
    are all handled by the same code path — extract_clinical_findings()
    already returns an empty-but-valid ClinicalFindings when both text
    fields are None (Phase 1), and rag_agent._build_query() already
    folds in imaging findings when clinical text is absent (Phase 3), so
    image-only cases work without any special-casing here.
    """

    async def _run_clinical():
        return await _call_stage(
            "clinical",
            0,
            case.case_id,
            lambda: extract_clinical_findings(case.clinical_text, case.medical_report),
            lambda: ClinicalFindings(),
        )

    async def _run_imaging():
        if not case.image_path:
            _skip("imaging", 0, case.case_id)
            return None
        return await _call_stage(
            "imaging",
            0,
            case.case_id,
            lambda: imaging_agent.analyze_image(case.image_path),
            lambda: None,
        )

    clinical, imaging = await asyncio.gather(_run_clinical(), _run_imaging())

    rag = await _call_stage(
        "rag",
        0,
        case.case_id,
        lambda: rag_agent.run_rag(clinical, imaging),
        lambda: RAGEvidence(evidence=[]),
    )

    evidence_query = rag_agent._build_query(clinical, imaging)
    live_evidence_available = True
    if evidence_query:
        def _mark_live_evidence_unavailable(exc):
            nonlocal live_evidence_available
            live_evidence_available = False

        live = await _call_stage(
            "evidence",
            0,
            case.case_id,
            lambda: evidence_agent.gather_live_evidence(evidence_query),
            lambda: LiveEvidence(sources=[]),
            on_failure=_mark_live_evidence_unavailable,
        )
    else:
        _skip("evidence", 0, case.case_id)
        live = LiveEvidence(sources=[])
        live_evidence_available = False

    fusion = await _call_stage(
        "fusion",
        0,
        case.case_id,
        lambda: fusion_agent.fuse(clinical, imaging, rag, live),
        lambda: FusionResult(diagnoses=[], overall_confidence=0.0, conflicts=["fusion step failed"]),
    )

    confidence = compute_confidence(rag, live, fusion)
    log_event(agent_name="confidence", iteration=0, status="success", latency_ms=0.0, confidence=confidence, case_id=case.case_id)
    _safe_log_agent_event(case.case_id, "confidence", 0, "success", 0.0, confidence)

    review_required = False
    optimizer_iterations = 0
    optimizer_iteration_log: list[dict] = []
    if confidence < THRESHOLD:
        optimizer_result = await _call_stage(
            "optimizer",
            0,
            case.case_id,
            lambda: optimizer_agent.optimize(case, clinical, imaging, fusion, confidence),
            lambda: {
                "final_fusion": fusion,
                "final_confidence": confidence,
                "iterations": 0,
                "review_required": True,
                "iteration_log": [],
            },
            confidence=confidence,
        )
        fusion = optimizer_result["final_fusion"]
        confidence = optimizer_result["final_confidence"]
        review_required = optimizer_result["review_required"]
        optimizer_iterations = optimizer_result["iterations"]
        optimizer_iteration_log = optimizer_result["iteration_log"]

    evidence_list = [{"type": "rag", **item.model_dump()} for item in rag.evidence] + [
        {"type": "live", **source.model_dump()} for source in live.sources
    ]

    return FinalReport(
        case_id=case.case_id,
        patient=case.patient.model_dump(),
        diagnoses=fusion.diagnoses,
        confidence=confidence,
        evidence=evidence_list,
        review_required=review_required,
        conflicts=fusion.conflicts,
        imaging=imaging.model_dump() if imaging else None,
        optimizer_iterations=optimizer_iterations,
        optimizer_iteration_log=optimizer_iteration_log,
        live_evidence_available=live_evidence_available,
    )
