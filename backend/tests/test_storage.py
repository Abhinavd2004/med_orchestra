"""Tests for backend.services.storage.

Storage isolation (a fresh temp SQLite file per test) comes from the
autouse fixture in conftest.py — every test here runs against a real,
temporary SQLite database, never the dev DB.
"""

import sqlite3

from backend.models.schemas import CaseInput, FinalReport, Patient
from backend.services import storage


def _case(case_id="CASE-STORAGE-1") -> CaseInput:
    return CaseInput(
        case_id=case_id,
        patient=Patient(age=45, sex="male"),
        clinical_text="headache and dizziness",
        history=["hypertension"],
    )


def _report(case_id="CASE-STORAGE-1") -> FinalReport:
    return FinalReport(
        case_id=case_id,
        diagnoses=[{"name": "Tension headache"}],
        confidence=0.72,
        evidence=[{"type": "rag", "text": "x", "source": "synthetic", "score": 0.9}],
        review_required=False,
        optimizer_iterations=2,
    )


def test_save_and_get_case_round_trip():
    case = _case()
    storage.save_case(case)

    fetched = storage.get_case(case.case_id)

    assert fetched == case


def test_get_case_returns_none_when_not_found():
    assert storage.get_case("does-not-exist") is None


def test_save_case_sets_status_processing():
    case = _case()
    storage.save_case(case)

    with sqlite3.connect(storage.DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT status FROM cases WHERE case_id = ?", (case.case_id,)).fetchone()

    assert row["status"] == "processing"


def test_save_and_get_report_round_trip():
    report = _report()
    storage.save_report(report.case_id, report)

    fetched = storage.get_report(report.case_id)

    assert fetched == report


def test_get_report_returns_none_when_not_found():
    assert storage.get_report("does-not-exist") is None


def test_save_report_flips_case_status_to_completed():
    case = _case()
    storage.save_case(case)
    storage.save_report(case.case_id, _report(case.case_id))

    with sqlite3.connect(storage.DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT status FROM cases WHERE case_id = ?", (case.case_id,)).fetchone()

    assert row["status"] == "completed"


def test_save_and_get_review_round_trip():
    saved = storage.save_review(
        "CASE-STORAGE-2", {"decision": "accept", "annotation": None, "reviewer": "Dr. A"}
    )

    fetched = storage.get_reviews("CASE-STORAGE-2")

    assert len(fetched) == 1
    assert fetched[0] == saved


def test_multiple_reviews_persist_in_order():
    storage.save_review("CASE-STORAGE-3", {"decision": "accept", "reviewer": "Dr. A"})
    storage.save_review(
        "CASE-STORAGE-3", {"decision": "annotate", "annotation": "note", "reviewer": "Dr. B"}
    )

    reviews = storage.get_reviews("CASE-STORAGE-3")

    assert [r["reviewer"] for r in reviews] == ["Dr. A", "Dr. B"]


def test_get_reviews_returns_empty_list_when_none_exist():
    assert storage.get_reviews("does-not-exist") == []


def test_log_agent_event_and_get_agent_logs_round_trip():
    storage.log_agent_event("CASE-STORAGE-4", "clinical", 0, "success", latency=123.4, confidence=None)
    storage.log_agent_event("CASE-STORAGE-4", "fusion", 0, "success", latency=45.6, confidence=0.8)

    logs = storage.get_agent_logs("CASE-STORAGE-4")

    assert len(logs) == 2
    assert logs[0]["agent_name"] == "clinical"
    assert logs[0]["latency"] == 123.4
    assert logs[0]["confidence"] is None
    assert logs[1]["agent_name"] == "fusion"
    assert logs[1]["confidence"] == 0.8


def test_get_agent_logs_returns_empty_list_when_none_exist():
    assert storage.get_agent_logs("does-not-exist") == []


def test_tables_created_with_expected_columns():
    # Touch the DB so _init_db() runs, then introspect the real schema.
    storage.save_case(_case("CASE-STORAGE-5"))

    with sqlite3.connect(storage.DB_PATH) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"cases", "reports", "reviews", "agent_logs"} <= tables

        columns = {
            table: [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
            for table in ("cases", "reports", "reviews", "agent_logs")
        }

    assert columns["cases"] == ["case_id", "created_at", "input_json", "status"]
    assert columns["reports"] == ["case_id", "report_json", "confidence", "iteration_count"]
    assert columns["reviews"] == ["id", "case_id", "decision", "annotation", "reviewer", "timestamp"]
    assert columns["agent_logs"] == [
        "id",
        "case_id",
        "agent_name",
        "iteration",
        "status",
        "latency",
        "confidence",
    ]
