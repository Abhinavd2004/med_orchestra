"""Storage layer — full SQLite persistence.

Implementation choice: Python's stdlib sqlite3, not SQLAlchemy. The
schema is four small, flat tables with no relationships complex enough
to benefit from an ORM's query builder or migration tooling, and
sqlite3 needs no new dependency (SQLAlchemy isn't in requirements.txt).
This continues the same choice and connection pattern Phase 11 already
shipped for the `reviews` table — this phase just extends it to
`cases`, `reports`, and the new `agent_logs` table, and replaces the
Phase 9 in-memory dict stubs for cases/reports.

Tables auto-create on first real use via CREATE TABLE IF NOT EXISTS
(see _init_db(), called from _get_connection()) — no migration
framework, per the brief. This is "on startup" in effect (the first
real call happens as soon as the app receives a request) rather than
literally at process import time — deliberately, so merely importing
this module (which many test files do transitively via backend.main)
never creates or touches a database file as a side effect.

DATABASE_URL (.env) is parsed for the file path — defaults to
"sqlite:///./medorchestrate.db" matching .env.example. Tests
monkeypatch module-level DB_PATH to a temp file (see conftest.py's
autouse fixture) so the suite never reads or writes the real dev DB.

Foreign keys (case_id in reports/reviews/agent_logs) are declared in
the schema for documentation, but SQLite's FK enforcement is left off
(no `PRAGMA foreign_keys = ON`) — deliberately, so e.g. logging an
agent event or a review is never blocked on row-ordering/insert-order
details in tests or future callers. This can be tightened later if a
real referential-integrity bug shows up.
"""

import os
import sqlite3
from datetime import datetime, timezone

from backend.models.schemas import CaseInput, FinalReport

_SQLITE_PREFIX = "sqlite:///"
_DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./medorchestrate.db")
DB_PATH = _DATABASE_URL[len(_SQLITE_PREFIX):] if _DATABASE_URL.startswith(_SQLITE_PREFIX) else "medorchestrate.db"


def _init_db(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cases (
            case_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            input_json TEXT NOT NULL,
            status TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reports (
            case_id TEXT PRIMARY KEY REFERENCES cases(case_id),
            report_json TEXT NOT NULL,
            confidence REAL NOT NULL,
            iteration_count INTEGER NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id TEXT NOT NULL REFERENCES cases(case_id),
            decision TEXT NOT NULL,
            annotation TEXT,
            reviewer TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id TEXT NOT NULL REFERENCES cases(case_id),
            agent_name TEXT NOT NULL,
            iteration INTEGER NOT NULL,
            status TEXT NOT NULL,
            latency REAL,
            confidence REAL
        )
        """
    )


def _get_connection() -> sqlite3.Connection:
    # DB_PATH is read fresh (as a module attribute, not a captured
    # local) on every call, on purpose: tests monkeypatch
    # storage.DB_PATH to point at a temp file per test.
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    _init_db(conn)
    return conn


def save_case(case: CaseInput) -> None:
    """Persist a case as "processing" — save_report() below flips its
    status to "completed" once a report exists."""
    with _get_connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO cases (case_id, created_at, input_json, status) "
            "VALUES (?, ?, ?, ?)",
            (case.case_id, datetime.now(timezone.utc).isoformat(), case.model_dump_json(), "processing"),
        )


def get_case(case_id: str) -> CaseInput | None:
    with _get_connection() as conn:
        row = conn.execute("SELECT input_json FROM cases WHERE case_id = ?", (case_id,)).fetchone()
    return CaseInput.model_validate_json(row["input_json"]) if row else None


def save_report(case_id: str, report: FinalReport) -> None:
    with _get_connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO reports (case_id, report_json, confidence, iteration_count) "
            "VALUES (?, ?, ?, ?)",
            (case_id, report.model_dump_json(), report.confidence, report.optimizer_iterations),
        )
        conn.execute("UPDATE cases SET status = ? WHERE case_id = ?", ("completed", case_id))


def get_report(case_id: str) -> FinalReport | None:
    with _get_connection() as conn:
        row = conn.execute("SELECT report_json FROM reports WHERE case_id = ?", (case_id,)).fetchone()
    return FinalReport.model_validate_json(row["report_json"]) if row else None


def save_review(case_id: str, review: dict) -> dict:
    """Persist one review row. `review` must have "decision" and
    "reviewer" keys; "annotation" is optional. Returns the full
    persisted row (including its generated id and timestamp)."""
    timestamp = datetime.now(timezone.utc).isoformat()
    with _get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO reviews (case_id, decision, annotation, reviewer, timestamp) "
            "VALUES (?, ?, ?, ?, ?)",
            (case_id, review["decision"], review.get("annotation"), review["reviewer"], timestamp),
        )
        review_id = cursor.lastrowid

    return {
        "id": review_id,
        "case_id": case_id,
        "decision": review["decision"],
        "annotation": review.get("annotation"),
        "reviewer": review["reviewer"],
        "timestamp": timestamp,
    }


def get_reviews(case_id: str) -> list[dict]:
    """All persisted reviews for a case, oldest first."""
    with _get_connection() as conn:
        rows = conn.execute(
            "SELECT id, case_id, decision, annotation, reviewer, timestamp "
            "FROM reviews WHERE case_id = ? ORDER BY timestamp",
            (case_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def log_agent_event(
    case_id: str,
    agent_name: str,
    iteration: int,
    status: str,
    latency: float | None = None,
    confidence: float | None = None,
) -> None:
    """Persist one agent-call record. This is the durable, queryable
    counterpart to backend/services/logging.py's stdout JSON-lines
    log_event() — that one is for human/ops-facing live logs, this one
    is for "show me everything that happened for case X" after the
    fact. backend/services/orchestrator.py calls both for every stage."""
    with _get_connection() as conn:
        conn.execute(
            "INSERT INTO agent_logs (case_id, agent_name, iteration, status, latency, confidence) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (case_id, agent_name, iteration, status, latency, confidence),
        )


def get_agent_logs(case_id: str) -> list[dict]:
    """All persisted agent-call records for a case, oldest first."""
    with _get_connection() as conn:
        rows = conn.execute(
            "SELECT id, case_id, agent_name, iteration, status, latency, confidence "
            "FROM agent_logs WHERE case_id = ? ORDER BY id",
            (case_id,),
        ).fetchall()
    return [dict(row) for row in rows]
