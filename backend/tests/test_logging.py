"""Tests for backend.services.logging.

redact_sensitive() must strip anything not on the explicit allowlist
(clinical_text, patient identifiers, free-text notes, API keys, etc.),
keeping only known-safe fields. log_event() applies this automatically
to every record before writing it and before forwarding to Langfuse
(a fake module is injected here so no real network call or real
`langfuse` behavior is exercised), and must never raise even when
Langfuse itself is broken.
"""

import json
import sys
import types

from backend.services import logging as med_logging


def test_redact_sensitive_strips_clinical_text_and_patient_fields():
    dirty = {
        "case_id": "CASE001",
        "agent_name": "clinical",
        "status": "success",
        "clinical_text": "45yo male with headache and dizziness",
        "medical_report": "MRI shows...",
        "patient_name": "John Doe",
        "mrn": "123456789",
        "reviewer": "Dr. Smith",
        "annotation": "Free text note about the patient",
        "api_key": "sk-super-secret-key",
        "history": ["hypertension"],
        "labs": {"hemoglobin": "12.1"},
    }

    clean = med_logging.redact_sensitive(dirty)

    assert clean == {"case_id": "CASE001", "agent_name": "clinical", "status": "success"}
    for sensitive_key in (
        "clinical_text",
        "medical_report",
        "patient_name",
        "mrn",
        "reviewer",
        "annotation",
        "api_key",
        "history",
        "labs",
    ):
        assert sensitive_key not in clean


def test_redact_sensitive_keeps_all_allowed_fields():
    safe = {
        "timestamp": 123.0,
        "case_id": "CASE001",
        "agent_name": "fusion",
        "iteration": 1,
        "status": "failure",
        "latency_ms": 42.0,
        "confidence": 0.5,
        "error": "ValueError: something broke",
    }

    assert med_logging.redact_sensitive(safe) == safe


def test_log_event_writes_redacted_json_line(caplog):
    # log_event()'s own StreamHandler was bound to sys.stdout at import
    # time (before pytest's capsys ever swaps sys.stdout in), so capsys
    # can't see it -- caplog attaches its own handler and does.
    with caplog.at_level("INFO", logger="medorchestrate"):
        med_logging.log_event(
            case_id="CASE001",
            agent_name="clinical",
            iteration=0,
            status="success",
            latency_ms=12.3,
            confidence=None,
            clinical_text="this must never appear in logs",
            patient_name="Jane Doe",
        )

    assert "this must never appear in logs" not in caplog.text
    assert "Jane Doe" not in caplog.text

    record = json.loads(caplog.records[-1].message)
    assert record["case_id"] == "CASE001"
    assert record["agent_name"] == "clinical"
    assert "clinical_text" not in record
    assert "patient_name" not in record


def test_log_event_appends_to_rotating_log_file():
    med_logging.log_event(case_id="FILE-TEST-CASE", agent_name="rag", iteration=0, status="success")

    log_file = med_logging.LOG_DIR / "medorchestrate.log"
    assert log_file.exists()

    lines = [entry for entry in log_file.read_text(encoding="utf-8").strip().splitlines() if entry]
    last_record = json.loads(lines[-1])
    assert last_record["case_id"] == "FILE-TEST-CASE"
    assert last_record["agent_name"] == "rag"


def test_langfuse_disabled_by_default_never_attempts_client_creation(monkeypatch):
    monkeypatch.setattr(med_logging, "LANGFUSE_ENABLED", False)
    monkeypatch.setattr(med_logging, "_langfuse_client", None)
    monkeypatch.setattr(med_logging, "_langfuse_init_failed", False)

    assert med_logging._get_langfuse_client() is None
    # Must not raise even though Langfuse is "disabled":
    med_logging.log_event(case_id="X", agent_name="rag", iteration=0, status="success")


def test_langfuse_enabled_but_broken_client_does_not_crash_log_event(monkeypatch):
    monkeypatch.setattr(med_logging, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(med_logging, "_langfuse_client", None)
    monkeypatch.setattr(med_logging, "_langfuse_init_failed", False)

    class _BoomLangfuse:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("no credentials configured")

    fake_module = types.ModuleType("langfuse")
    fake_module.Langfuse = _BoomLangfuse
    monkeypatch.setitem(sys.modules, "langfuse", fake_module)

    assert med_logging._get_langfuse_client() is None
    med_logging.log_event(case_id="X", agent_name="rag", iteration=0, status="success")


def test_langfuse_enabled_and_working_forwards_only_the_redacted_record(monkeypatch):
    monkeypatch.setattr(med_logging, "LANGFUSE_ENABLED", True)
    monkeypatch.setattr(med_logging, "_langfuse_client", None)
    monkeypatch.setattr(med_logging, "_langfuse_init_failed", False)

    calls = []

    class _FakeClient:
        def create_event(self, **kwargs):
            calls.append(kwargs)

    fake_module = types.ModuleType("langfuse")
    fake_module.Langfuse = lambda *args, **kwargs: _FakeClient()
    monkeypatch.setitem(sys.modules, "langfuse", fake_module)

    med_logging.log_event(
        case_id="CASE-LF",
        agent_name="fusion",
        iteration=0,
        status="success",
        clinical_text="must not leak to Langfuse either",
    )

    assert len(calls) == 1
    assert calls[0]["metadata"]["case_id"] == "CASE-LF"
    assert "clinical_text" not in calls[0]["metadata"]
