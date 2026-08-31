"""Tests for the HITL review flow.

POST /review/{case_id} persists to real SQLite via
backend/services/storage.py, and GET /review/{case_id} reads it back —
a genuine round trip through an actual (temp, per-test) SQLite file,
not mocked. Storage isolation (temp DB path, cleared in-memory dicts)
comes from the autouse fixture in conftest.py.
"""

from fastapi.testclient import TestClient

from backend.main import app
from backend.models.schemas import FinalReport
from backend.services import storage

client = TestClient(app)


def _seed_report(case_id: str) -> None:
    storage.save_report(
        case_id,
        FinalReport(case_id=case_id, diagnoses=[{"name": "Migraine"}], confidence=0.4, review_required=True),
    )


def test_submit_review_then_get_it_back_round_trips():
    _seed_report("CASE-REVIEW-1")

    post_resp = client.post(
        "/review/CASE-REVIEW-1",
        json={
            "decision": "override",
            "annotation": "Override diagnosis: Tension headache.",
            "reviewer": "Dr. Smith",
        },
    )
    assert post_resp.status_code == 200
    posted = post_resp.json()
    assert posted["case_id"] == "CASE-REVIEW-1"
    assert posted["decision"] == "override"
    assert posted["annotation"] == "Override diagnosis: Tension headache."
    assert posted["reviewer"] == "Dr. Smith"
    assert posted["status"] == "recorded"
    assert posted["id"] is not None
    assert posted["timestamp"]

    get_resp = client.get("/review/CASE-REVIEW-1")
    assert get_resp.status_code == 200
    reviews = get_resp.json()

    assert len(reviews) == 1
    assert reviews[0] == posted


def test_multiple_reviews_for_the_same_case_all_persist_in_order():
    _seed_report("CASE-REVIEW-2")

    client.post("/review/CASE-REVIEW-2", json={"decision": "accept", "reviewer": "Dr. A"})
    client.post(
        "/review/CASE-REVIEW-2",
        json={"decision": "annotate", "annotation": "Looks consistent with history.", "reviewer": "Dr. B"},
    )

    reviews = client.get("/review/CASE-REVIEW-2").json()

    assert len(reviews) == 2
    assert [r["reviewer"] for r in reviews] == ["Dr. A", "Dr. B"]
    assert reviews[0]["annotation"] is None
    assert reviews[1]["annotation"] == "Looks consistent with history."


def test_get_reviews_for_case_with_no_reviews_returns_404():
    _seed_report("CASE-REVIEW-3")

    resp = client.get("/review/CASE-REVIEW-3")

    assert resp.status_code == 404


def test_storage_save_and_get_review_round_trip_directly():
    """Exercises services/storage.py's SQLite persistence directly,
    independent of the API layer."""
    saved = storage.save_review(
        "CASE-DIRECT-1", {"decision": "accept", "annotation": None, "reviewer": "Dr. Direct"}
    )

    assert saved["case_id"] == "CASE-DIRECT-1"
    assert saved["decision"] == "accept"
    assert saved["annotation"] is None
    assert saved["reviewer"] == "Dr. Direct"
    assert saved["id"] is not None
    assert saved["timestamp"]

    fetched = storage.get_reviews("CASE-DIRECT-1")

    assert len(fetched) == 1
    assert fetched[0] == saved
