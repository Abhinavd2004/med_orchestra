"""Evaluation harness for MedOrchestrate.

NOT a pytest test file (no test_* functions — pytest's default
collection pattern won't pick this up). Run it directly:

    python -m backend.tests.run_evaluation
    python -m backend.tests.run_evaluation --output results.csv
    python -m backend.tests.run_evaluation --ablation   # optional/stretch, see below

Runs every synthetic case in data/test_cases/*.json through the REAL
orchestrator.run_case() — Gemini/Qdrant/PubMed/MedlinePlus/BiomedCLIP
are NOT mocked here, unlike the test suite. This deliberately exercises
whatever the current .env is actually configured with, so the numbers
reflect real behavior (degraded or not) rather than a scripted
demonstration.

Metric definitions (documented here since several are judgment calls
the brief left open):

  - rag_retrieval_success: a SIMPLE KEYWORD-OVERLAP HEURISTIC, not a
    clinician-graded relevance judgment. A case counts as a RAG
    "success" if at least one retrieved passage shares at least one
    whole-word token (4+ letters, to skip trivial words like "and") in
    common with the case's own clinical_text/medical_report + history.
    This is a coarse proxy for "retrieval found topically-related
    material," not proof of clinical correctness. A human-scored flag
    stored alongside each case would be more accurate but doesn't
    exist yet — documented as a known limitation, not hidden.
  - evidence_coverage: % of cases whose FinalReport.evidence list is
    non-empty (at least one RAG or live citation reached the report).
  - error_rate: % of cases where calling run_case() itself raised an
    uncaught exception — a genuine harness-level failure, distinct
    from an internal stage degrading gracefully (which shows up in
    confidence/hitl_rate instead, not here). Expected to be at or near
    0% by design: backend/services/orchestrator.py's entire point is
    to turn internal stage failures into a valid (if low-confidence)
    FinalReport rather than raising, so a nonzero error_rate here is a
    real regression, not a normal outcome.
  - optimizer_activation_rate / hitl_rate: computed directly from
    FinalReport.optimizer_iterations > 0 and .review_required.
  - iterations: average/max of optimizer_iterations across ALL cases
    (including the ones where it never ran, i.e. contributes 0) — so
    "average iterations" answers "how many optimizer iterations does a
    case cost on average," not "how many iterations does it take once
    activated" (reported separately as average_iterations_when_activated).

Ablation comparison (OPTIONAL / STRETCH — pass --ablation): compares
mean confidence at four points along the pipeline, for the same cases:
  1. llm_only      — fusion from clinical findings alone (RAG and live
                      evidence both forced empty)
  2. rag_only       — + real offline RAG evidence
  3. rag_plus_live  — + real live PubMed/MedlinePlus evidence (this
                      stage already includes fusion, since fusion is
                      this architecture's only evidence-combination
                      mechanism — there's no simpler baseline
                      elsewhere in the codebase to compare fusion
                      against in isolation)
  4. full_system    — the complete run_case() pipeline, including the
                      optimizer when confidence is initially low
This is one reasonable interpretation of the build guide's ablation
ladder, not a literal reproduction of an unseen original — noted here
so the call made is visible, not silently assumed. It also re-runs
clinical extraction, RAG, and live evidence for every case (on top of
the main evaluation loop), so it is meaningfully slower — that's why
it's opt-in.
"""

import argparse
import asyncio
import csv
import json
import re
import time
from pathlib import Path

from backend.agents import evidence_agent, fusion_agent, imaging_agent, rag_agent
from backend.agents.clinical_agent import extract_clinical_findings
from backend.models.schemas import CaseInput, LiveEvidence, RAGEvidence
from backend.services import orchestrator
from backend.services.confidence import compute_confidence
from backend.services.orchestrator import run_case

TEST_CASES_DIR = Path("data/test_cases")

_WORD_RE = re.compile(r"[a-zA-Z]{4,}")


# --- Rate-limit retry/backoff, scoped to this script only ---------------
#
# backend/services/orchestrator.py itself is untouched: run_case() still
# never raises, by design. The problem this solves is different -- a
# transient per-MINUTE 429 currently gets caught by orchestrator.py's own
# _call_stage and immediately degraded to a fallback, with no chance to
# just wait a few seconds and succeed. For a one-shot API request that's
# the right call (a user shouldn't wait 30s for a retry); for a batch
# evaluation run, it wastes a real answer for no reason. So this script
# wraps the three Gemini-calling entry points orchestrator.py uses
# (reassigning the shared module attributes for this process's lifetime,
# the same technique the test suite uses for monkeypatching) with a
# retry-with-backoff layer that sits BELOW orchestrator's degrade logic --
# a retried call either succeeds and orchestrator never sees a failure at
# all, or it exhausts its retries and orchestrator degrades it exactly as
# before.
#
# The free tier enforces two separate quotas (see the real error
# payloads this project has hit): requests-per-MINUTE (worth retrying --
# it clears in well under a minute) and requests-per-DAY (NOT worth
# retrying -- clearing it means waiting until the next day, which isn't
# practical mid-run). Only the per-minute case is retried; a per-day
# quota error is let through immediately, with a one-time warning, so
# the rest of the run doesn't silently pretend to keep trying.

_RATE_LIMIT_MAX_RETRIES = 3
_RATE_LIMIT_DEFAULT_DELAY_SECONDS = 30.0
_DAILY_QUOTA_ID = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
_RETRY_DELAY_RE = re.compile(r"retry in ([\d.]+)s")

_daily_quota_warned = False


def _is_rate_limit_error(exc: Exception) -> bool:
    text = str(exc)
    return "RESOURCE_EXHAUSTED" in text or "429" in text


def _is_daily_quota_error(exc: Exception) -> bool:
    return _DAILY_QUOTA_ID in str(exc)


def _parse_retry_delay_seconds(exc: Exception) -> float:
    match = _RETRY_DELAY_RE.search(str(exc))
    return float(match.group(1)) + 1.0 if match else _RATE_LIMIT_DEFAULT_DELAY_SECONDS


def with_rate_limit_retry(fn):
    """Wrap a Gemini-calling async function with retry-with-backoff for
    per-minute rate limits. Any other exception (including a per-day
    quota error) is re-raised immediately, unchanged -- only the
    per-minute case is worth waiting out."""

    async def wrapped(*args, **kwargs):
        global _daily_quota_warned
        last_exc: Exception | None = None
        for attempt in range(_RATE_LIMIT_MAX_RETRIES + 1):
            try:
                return await fn(*args, **kwargs)
            except Exception as exc:
                if not _is_rate_limit_error(exc):
                    raise
                if _is_daily_quota_error(exc):
                    if not _daily_quota_warned:
                        _daily_quota_warned = True
                        print(
                            "    [daily quota exhausted] remaining calls will fail immediately "
                            "until it resets -- not retrying (would need to wait until tomorrow).",
                            flush=True,
                        )
                    raise
                last_exc = exc
                if attempt == _RATE_LIMIT_MAX_RETRIES:
                    break
                delay = _parse_retry_delay_seconds(exc)
                print(
                    f"    [rate-limited] retrying in {delay:.0f}s "
                    f"(attempt {attempt + 1}/{_RATE_LIMIT_MAX_RETRIES})...",
                    flush=True,
                )
                await asyncio.sleep(delay)
        raise last_exc

    return wrapped


def install_rate_limit_retries() -> None:
    """Wrap orchestrator.py's three Gemini-calling entry points for the
    lifetime of this process. Safe to call more than once (each call
    re-wraps whatever is currently installed) but main() only calls it
    once, at startup.

    Also rebinds this module's own top-level `extract_clinical_findings`
    name (used directly by run_ablation()) to the same wrapped function --
    it was imported as a bare name, a separate binding from
    orchestrator.extract_clinical_findings, so wrapping one alone would
    silently leave the ablation path unretried. fusion_agent and
    optimizer_agent don't need this: run_ablation() calls them as
    `fusion_agent.fuse(...)` / `orchestrator.optimizer_agent...`, i.e. via
    the shared module object's own attribute, which wrapping here already
    covers.
    """
    global extract_clinical_findings
    orchestrator.extract_clinical_findings = with_rate_limit_retry(orchestrator.extract_clinical_findings)
    extract_clinical_findings = orchestrator.extract_clinical_findings
    orchestrator.fusion_agent.fuse = with_rate_limit_retry(orchestrator.fusion_agent.fuse)
    orchestrator.optimizer_agent._refine_query = with_rate_limit_retry(orchestrator.optimizer_agent._refine_query)


def _load_cases() -> list[CaseInput]:
    cases = []
    for path in sorted(TEST_CASES_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        cases.append(CaseInput(**data))
    return cases


def _words(text: str | None) -> set[str]:
    return set(w.lower() for w in _WORD_RE.findall(text or ""))


def _rag_retrieval_looks_relevant(case: CaseInput, report_evidence: list[dict]) -> bool:
    """Keyword-overlap heuristic — see module docstring."""
    case_terms = _words(case.clinical_text) | _words(case.medical_report)
    for item in case.history:
        case_terms |= _words(item)
    if not case_terms:
        return False

    for item in report_evidence:
        if item.get("type") != "rag":
            continue
        if case_terms & _words(item.get("text")):
            return True
    return False


async def _run_one(case: CaseInput) -> dict:
    start = time.monotonic()
    try:
        report = await run_case(case)
        latency = time.monotonic() - start
        return {
            "case_id": case.case_id,
            "error": None,
            "confidence": report.confidence,
            "review_required": report.review_required,
            "optimizer_iterations": report.optimizer_iterations,
            "evidence_count": len(report.evidence),
            "live_evidence_available": report.live_evidence_available,
            "rag_retrieval_success": _rag_retrieval_looks_relevant(case, report.evidence),
            "latency_seconds": round(latency, 3),
        }
    except Exception as exc:
        latency = time.monotonic() - start
        return {
            "case_id": case.case_id,
            "error": f"{type(exc).__name__}: {exc}",
            "confidence": None,
            "review_required": None,
            "optimizer_iterations": None,
            "evidence_count": None,
            "live_evidence_available": None,
            "rag_retrieval_success": False,
            "latency_seconds": round(latency, 3),
        }


async def run_evaluation(cases: list[CaseInput]) -> list[dict]:
    results = []
    for case in cases:
        result = await _run_one(case)
        results.append(result)
        status = "ERROR" if result["error"] else "ok"
        print(f"  [{status}] {case.case_id}", flush=True)
    return results


def _pct(count: int, total: int) -> float:
    return round(100 * count / total, 1) if total else 0.0


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def summarize(results: list[dict]) -> dict:
    total = len(results)
    ok = [r for r in results if r["error"] is None]

    confidences = [r["confidence"] for r in ok]
    iterations_all = [r["optimizer_iterations"] for r in ok]
    iterations_activated = [n for n in iterations_all if n > 0]
    latencies = [r["latency_seconds"] for r in results]

    return {
        "cases_tested": total,
        "error_rate_pct": _pct(total - len(ok), total),
        "rag_retrieval_success_pct": _pct(sum(1 for r in ok if r["rag_retrieval_success"]), len(ok)),
        "average_confidence": _mean(confidences),
        "optimizer_activation_rate_pct": _pct(sum(1 for n in iterations_all if n > 0), len(ok)),
        "hitl_rate_pct": _pct(sum(1 for r in ok if r["review_required"]), len(ok)),
        "average_latency_seconds": _mean(latencies),
        "average_optimizer_iterations": _mean(iterations_all),
        "max_optimizer_iterations": max(iterations_all) if iterations_all else 0,
        "average_iterations_when_activated": _mean(iterations_activated),
        "evidence_coverage_pct": _pct(sum(1 for r in ok if r["evidence_count"]), len(ok)),
    }


def print_table(summary: dict) -> None:
    print()
    print("=== MedOrchestrate Evaluation Summary ===")
    width = max(len(k) for k in summary) + 2
    for key, value in summary.items():
        print(f"  {key:<{width}} {value}")
    print()


_RESULT_COLUMNS = [
    "case_id",
    "error",
    "confidence",
    "review_required",
    "optimizer_iterations",
    "evidence_count",
    "live_evidence_available",
    "rag_retrieval_success",
    "latency_seconds",
]


def write_csv(results: list[dict], summary: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in summary.items():
            writer.writerow([key, value])
        writer.writerow([])
        writer.writerow(_RESULT_COLUMNS)
        for r in results:
            writer.writerow([r[col] for col in _RESULT_COLUMNS])


# --- Ablation comparison: OPTIONAL / STRETCH, see module docstring -----


async def _fusion_confidence(clinical, imaging, rag, live) -> float:
    fusion = await fusion_agent.fuse(clinical, imaging, rag, live)
    return compute_confidence(rag, live, fusion)


async def run_ablation(cases: list[CaseInput]) -> dict:
    stages = {"llm_only": [], "rag_only": [], "rag_plus_live": [], "full_system": []}
    empty_rag, empty_live = RAGEvidence(evidence=[]), LiveEvidence(sources=[])

    for case in cases:
        try:
            clinical = await extract_clinical_findings(case.clinical_text, case.medical_report)
            imaging = await imaging_agent.analyze_image(case.image_path) if case.image_path else None

            stages["llm_only"].append(await _fusion_confidence(clinical, imaging, empty_rag, empty_live))

            rag = await rag_agent.run_rag(clinical, imaging)
            stages["rag_only"].append(await _fusion_confidence(clinical, imaging, rag, empty_live))

            query = rag_agent._build_query(clinical, imaging)
            live = await evidence_agent.gather_live_evidence(query) if query else empty_live
            stages["rag_plus_live"].append(await _fusion_confidence(clinical, imaging, rag, live))

            full_report = await run_case(case)
            stages["full_system"].append(full_report.confidence)
            print(f"  [ablation ok] {case.case_id}", flush=True)
        except Exception as exc:
            print(f"  [ablation ERROR] {case.case_id}: {exc}", flush=True)

    return {stage: _mean(values) for stage, values in stages.items()}


def print_ablation_table(ablation: dict) -> None:
    print()
    print("=== Ablation comparison (mean confidence per stage) — OPTIONAL/STRETCH ===")
    for stage, value in ablation.items():
        print(f"  {stage:<16} {value}")
    print()


async def main() -> None:
    parser = argparse.ArgumentParser(description="MedOrchestrate evaluation harness")
    parser.add_argument("--output", type=Path, default=None, help="Write results + summary to this CSV path")
    parser.add_argument("--ablation", action="store_true", help="Also run the optional ablation comparison (slower)")
    parser.add_argument(
        "--no-retry",
        action="store_true",
        help="Disable rate-limit retry/backoff and let 429s degrade immediately (old behavior)",
    )
    args = parser.parse_args()

    if not args.no_retry:
        install_rate_limit_retries()

    cases = _load_cases()
    print(f"Loaded {len(cases)} synthetic test cases from {TEST_CASES_DIR}/\n")

    results = await run_evaluation(cases)
    summary = summarize(results)
    print_table(summary)

    if args.output:
        write_csv(results, summary, args.output)
        print(f"Wrote results to {args.output}")

    if args.ablation:
        ablation = await run_ablation(cases)
        print_ablation_table(ablation)


if __name__ == "__main__":
    asyncio.run(main())
