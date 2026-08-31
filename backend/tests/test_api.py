"""Tests for backend.api.routes via FastAPI's TestClient.

orchestrator.run_case is mocked here so these tests exercise only the
API layer (routing, form parsing, validation, storage wiring) — the
orchestrator's own pipeline logic already has its dedicated suite in
test_orchestrator.py. Storage isolation (a fresh temp SQLite file per
test, in-memory dicts cleared) is handled by the autouse fixture in
conftest.py.
"""

from fastapi.testclient import TestClient

from backend.api import routes
from backend.main import app
from backend.models.schemas import FinalReport
from backend.services import storage

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_diagnose_text_only_then_retrievable(monkeypatch):
    async def fake_run_case(case):
        return FinalReport(
            case_id=case.case_id,
            diagnoses=[{"name": "test diagnosis"}],
            confidence=0.8,
            evidence=[],
            review_required=False,
        )

    monkeypatch.setattr(routes, "run_case", fake_run_case)

    resp = client.post(
        "/diagnose",
        data={
            "patient_age": "45",
            "patient_sex": "male",
            "clinical_text": "headache and dizziness, history of hypertension",
            "history": '["hypertension"]',
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["diagnoses"] == [{"name": "test diagnosis"}]
    assert body["confidence"] == 0.8
    assert body["review_required"] is False
    assert body["case_id"]

    get_resp = client.get(f"/diagnose/{body['case_id']}")
    assert get_resp.status_code == 200
    assert get_resp.json() == body


def test_diagnose_with_image_upload(monkeypatch):
    async def fake_run_case(case):
        assert case.image_path is not None
        return FinalReport(
            case_id=case.case_id, diagnoses=[], confidence=0.5, evidence=[], review_required=True
        )

    monkeypatch.setattr(routes, "run_case", fake_run_case)

    resp = client.post(
        "/diagnose",
        data={"patient_age": "50", "patient_sex": "female", "clinical_text": "headache"},
        files={"image": ("scan.png", b"fake-image-bytes", "image/png")},
    )

    assert resp.status_code == 200
    assert resp.json()["review_required"] is True


def test_diagnose_missing_required_field_returns_422():
    resp = client.post("/diagnose", data={"patient_age": "45"})  # missing patient_sex

    assert resp.status_code == 422


def test_diagnose_invalid_labs_json_returns_422():
    resp = client.post(
        "/diagnose",
        data={"patient_age": "45", "patient_sex": "male", "labs": "not valid json"},
    )

    assert resp.status_code == 422


def test_get_diagnosis_not_found_returns_404():
    resp = client.get("/diagnose/does-not-exist")
    assert resp.status_code == 404


def test_review_flow(monkeypatch):
    async def fake_run_case(case):
        return FinalReport(
            case_id=case.case_id, diagnoses=[], confidence=0.5, evidence=[], review_required=True
        )

    monkeypatch.setattr(routes, "run_case", fake_run_case)

    diag_resp = client.post(
        "/diagnose", data={"patient_age": "60", "patient_sex": "female", "clinical_text": "chest pain"}
    )
    case_id = diag_resp.json()["case_id"]

    review_resp = client.post(
        f"/review/{case_id}",
        json={"decision": "override", "annotation": "Actually looks like angina.", "reviewer": "Dr. Smith"},
    )

    assert review_resp.status_code == 200
    body = review_resp.json()
    assert body["case_id"] == case_id
    assert body["decision"] == "override"
    assert body["reviewer"] == "Dr. Smith"
    assert body["annotation"] == "Actually looks like angina."
    assert body["status"] == "recorded"
    assert body["timestamp"]
    assert storage.get_reviews(case_id)[0]["annotation"] == "Actually looks like angina."


def test_review_for_unknown_case_returns_404():
    resp = client.post("/review/does-not-exist", json={"decision": "accept", "reviewer": "Dr. Smith"})
    assert resp.status_code == 404


def test_review_invalid_decision_returns_422():
    resp = client.post(
        "/review/whatever", json={"decision": "not-a-real-decision", "reviewer": "Dr. Smith"}
    )
    assert resp.status_code == 422
