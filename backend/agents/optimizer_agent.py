"""Optimizer agent.

When Phase 5's fusion result comes back below THRESHOLD, this agent
drives up to 3 refinement iterations — refine the query with Gemini,
re-run RAG + live evidence + fusion, recompute confidence — before
handing off to human-in-the-loop (HITL) review. This is the pipeline's
main defense against a single bad first-pass query (too narrow, too
broad, or built from noisy extraction) silently producing a low-
confidence report with no attempt to recover.

Control-flow contract (deliberately over-defensive, since this is a
core reliability path, not just a feature):
  - The THRESHOLD check runs BEFORE the loop even starts (right at the
    top of optimize()), so a case that already cleared the bar in
    Phase 5 costs zero extra iterations, network calls, or Gemini
    tokens.
  - The loop is a `for` over a fixed `range(1, MAX_ITERATIONS + 1)` —
    not a manually incremented counter — so there is structurally no
    code path that can run a 4th iteration, even under repeated
    exceptions.
  - Each iteration is wrapped in its own try/except. One iteration
    failing (a bad Gemini response, a network error in RAG/live
    evidence, anything) is logged as a failed iteration and the loop
    moves on — it never crashes the whole optimizer or the case.
  - The best (highest-confidence) FusionResult seen across the initial
    Phase 5 pass AND every iteration (successful ones only, obviously)
    is what gets returned — not whatever the last iteration happened to
    produce, which could easily be worse than an earlier attempt.

Query refinement strategy: rather than mechanically retrying the same
query, a Gemini call (see _refine_query()) looks at what's currently
missing or conflicting — fusion.conflicts, how much/how strong the
retrieved evidence was — and explicitly picks one of three strategies
(expand / narrow / paraphrase) plus a new query string. Which strategy
was picked is recorded in iteration_log so this is inspectable and
debuggable, not a black box.
"""

import json
import os

from google import genai
from google.genai import types

from backend.agents import evidence_agent, fusion_agent, rag_agent
from backend.models.schemas import (
    CaseInput,
    ClinicalFindings,
    FusionResult,
    ImagingFindings,
    LiveEvidence,
    RAGEvidence,
)
from backend.services.confidence import THRESHOLD, compute_confidence

MODEL = "gemini-3.6-flash"
MAX_ITERATIONS = 3

VALID_STRATEGIES = {"expand", "narrow", "paraphrase"}

REFINEMENT_SYSTEM_PROMPT = """You are refining a clinical evidence-retrieval \
query that did not find strong enough supporting evidence. Given the \
current query, the clinical findings, any conflicts flagged between \
evidence sources, and a summary of how much/how strong the retrieved \
evidence was, choose EXACTLY ONE refinement strategy and produce a new \
query string.

Strategies:
- "expand": add clinically related terms (synonyms, related conditions,
  broader category terms) — use this if the query may be too narrow or
  specific to match available evidence.
- "narrow": drop rare, ambiguous, or overly specific terms, focusing on
  the most clinically salient terms — use this if the query may be too
  broad or noisy.
- "paraphrase": rephrase using different clinical terminology for the
  same concepts (e.g. synonyms a knowledge base or literature search
  might index differently), without meaningfully expanding or narrowing
  scope.

Return ONLY a single JSON object — no prose, no markdown code fences,
no explanation — matching this exact shape:

{"strategy": "expand" | "narrow" | "paraphrase", "query": "<new query string>"}

The new query should be a short, natural clinical search phrase (like
"headache dizziness hypertension"), not a full sentence."""


def _get_client() -> genai.Client:
    return genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


def _describe_evidence(rag: RAGEvidence | None, live: LiveEvidence | None) -> str:
    if rag is None and live is None:
        return (
            "(not available for this call — infer evidence quality from "
            "the confidence score and any conflicts above)"
        )
    rag_desc = f"{len(rag.evidence)} RAG passage(s)"
    if rag.evidence:
        rag_desc += f", top score {max(item.score for item in rag.evidence):.2f}"
    else:
        rag_desc += " (none found)"
    live_desc = f"{len(live.sources)} live source(s)" if live.sources else "0 live sources (none found)"
    return f"{rag_desc}; {live_desc}"


async def _refine_query(
    current_query: str,
    clinical: ClinicalFindings,
    fusion: FusionResult,
    rag: RAGEvidence | None,
    live: LiveEvidence | None,
) -> tuple[str, str]:
    """Ask Gemini to pick a refinement strategy and produce a new query.
    Returns (strategy, new_query). Raises on any parsing/validation
    failure — callers (optimize()'s per-iteration try/except) are
    responsible for treating that as one failed iteration, not crashing.
    """
    user_content = f"""Current query: {current_query!r}

Clinical findings:
Symptoms: {', '.join(clinical.symptoms) if clinical.symptoms else '(none)'}
History: {', '.join(clinical.history) if clinical.history else '(none)'}

Conflicts flagged between evidence sources: {fusion.conflicts if fusion.conflicts else '(none)'}

Evidence found so far: {_describe_evidence(rag, live)}

Choose a refinement strategy and produce a new query."""

    client = _get_client()
    config = types.GenerateContentConfig(
        system_instruction=REFINEMENT_SYSTEM_PROMPT, max_output_tokens=256
    )
    contents = [types.Content(role="user", parts=[types.Part.from_text(text=user_content)])]
    response = await client.aio.models.generate_content(model=MODEL, contents=contents, config=config)

    raw = response.text.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
    data = json.loads(raw)

    strategy = data["strategy"]
    new_query = data["query"]
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"optimizer_agent: invalid strategy {strategy!r} from Gemini")
    if not isinstance(new_query, str) or not new_query.strip():
        raise ValueError("optimizer_agent: empty or invalid query from Gemini")

    return strategy, new_query.strip()


async def optimize(
    case: CaseInput,
    clinical: ClinicalFindings,
    imaging: ImagingFindings | None,
    initial_fusion: FusionResult,
    initial_confidence: float,
) -> dict:
    """case is accepted per this agent's interface contract (e.g. for a
    future orchestrator to correlate iteration_log entries back to a
    case_id) — this implementation doesn't need any of its fields
    directly, since clinical/imaging already carry everything needed to
    build and refine queries.
    """
    # Step 1, run before the loop even starts: never spend an iteration
    # (or a Gemini call) when Phase 5's fusion already cleared the bar.
    if initial_confidence >= THRESHOLD:
        return {
            "final_fusion": initial_fusion,
            "final_confidence": initial_confidence,
            "iterations": 0,
            "review_required": False,
            "iteration_log": [],
        }

    iteration_log: list[dict] = []

    # Best-so-far, seeded with the pre-optimization result so a run
    # where every iteration fails or under-performs still returns
    # something real rather than nothing.
    best_fusion = initial_fusion
    best_confidence = initial_confidence

    current_query = rag_agent._build_query(clinical, imaging)
    current_fusion = initial_fusion
    current_confidence = initial_confidence
    current_rag: RAGEvidence | None = None
    current_live: LiveEvidence | None = None

    completed_iterations = 0

    for iteration_number in range(1, MAX_ITERATIONS + 1):
        completed_iterations = iteration_number
        try:
            strategy, refined_query = await _refine_query(
                current_query, clinical, current_fusion, current_rag, current_live
            )

            rag = await rag_agent.run_rag(clinical, imaging, query_override=refined_query)
            live = await evidence_agent.gather_live_evidence(refined_query)
            fusion = await fusion_agent.fuse(clinical, imaging, rag, live)
            new_confidence = compute_confidence(rag, live, fusion)

            iteration_log.append(
                {
                    "iteration": iteration_number,
                    "strategy": strategy,
                    "query": refined_query,
                    "confidence": new_confidence,
                }
            )

            current_query, current_rag, current_live = refined_query, rag, live
            current_fusion, current_confidence = fusion, new_confidence

            if new_confidence > best_confidence:
                best_confidence, best_fusion = new_confidence, fusion

            if new_confidence >= THRESHOLD:
                return {
                    "final_fusion": fusion,
                    "final_confidence": new_confidence,
                    "iterations": iteration_number,
                    "review_required": False,
                    "iteration_log": iteration_log,
                }
        except Exception as exc:
            iteration_log.append(
                {
                    "iteration": iteration_number,
                    "strategy": None,
                    "query": current_query,
                    "confidence": current_confidence,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

    return {
        "final_fusion": best_fusion,
        "final_confidence": best_confidence,
        "iterations": completed_iterations,
        "review_required": True,
        "iteration_log": iteration_log,
    }
