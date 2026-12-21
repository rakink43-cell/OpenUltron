"""Fixtures for AI-employee service and router tests.

Artifacts are written under ``<HOME>/documents`` and ``<HOME>/pictures``, so
every test gets a temporary home directory; the default service singleton is
reset around each test so no SQLite connection or worker thread leaks.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ultron.employees.employee_service import EmployeeService, reset_service
from ultron.employees.employee_store import EmployeeStore


@pytest.fixture(autouse=True)
def _reset_employee_service():
    reset_service()
    yield
    reset_service()


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    return home


@pytest.fixture
def store(tmp_path):
    s = EmployeeStore(db_path=str(tmp_path / "employees.db"))
    yield s
    s.close()


@pytest.fixture
def service(store, fake_home):  # noqa: ARG001 - fake_home redirects artifact writes
    svc = EmployeeService(store=store, approval_timeout_seconds=2.0)
    yield svc
    svc.close()


def wait_for_execution(
    service: EmployeeService, execution_id: str, *, timeout: float = 5.0
):
    """Poll until an execution reaches a final status; return its snapshot."""
    import time

    final = {"completed", "failed", "timed_out", "cancelled"}
    deadline = time.monotonic() + timeout
    while True:
        record = service.get_execution(execution_id)
        if record["status"] in final:
            return record
        if time.monotonic() >= deadline:
            raise AssertionError(f"execution did not finish: {record}")
        time.sleep(0.01)


def wait_for_approval(
    service: EmployeeService, execution_id: str, *, timeout: float = 5.0
):
    """Poll until the execution pauses for approval; return its snapshot."""
    import time

    deadline = time.monotonic() + timeout
    while True:
        record = service.get_execution(execution_id)
        if record["status"] == "awaiting_approval":
            return record
        if record["status"] in {"completed", "failed", "timed_out", "cancelled"}:
            raise AssertionError(f"execution ended without approval prompt: {record}")
        if time.monotonic() >= deadline:
            raise AssertionError(f"execution never asked for approval: {record}")
        time.sleep(0.01)
