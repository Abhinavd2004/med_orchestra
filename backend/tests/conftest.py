"""Shared pytest fixtures for the backend test suite.

Redirects backend.services.storage's SQLite file to a fresh temp path
for every test (autouse, applies repo-wide under backend/tests/), so
the suite never reads or writes the real medorchestrate.db and no
cases/reports/reviews/agent_logs leak between tests. All four tables
live in one file at storage.DB_PATH, so redirecting that one path is
enough to isolate all of them together.
"""

import pytest

from backend.services import storage


@pytest.fixture(autouse=True)
def _isolate_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", str(tmp_path / "test_medorchestrate.db"))
    yield
