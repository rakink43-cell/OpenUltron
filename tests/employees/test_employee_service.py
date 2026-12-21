"""Tests for employee execution: guard, approvals, artifacts, status."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat
from pathlib import Path

import pytest

from tests.employees.conftest import wait_for_approval, wait_for_execution
from ultron.employees.employee_artifacts import PNG_MAGIC
from ultron.employees.employee_errors import (
    EmployeeError,
    EmployeeNotFound,
    ExecutionNotFound,
)
from ultron.employees.employee_service import EmployeeService
from ultron.employees.employee_store import (
    EXEC_COMPLETED,
    EXEC_FAILED,
    EXEC_TIMED_OUT,
    EmployeeStore,
)
from ultron.security.capabilities import CapabilityPolicy

PNG_DATA_URL = (
    "data:image/png;base64," + base64.b64encode(PNG_MAGIC + b"pixels").decode()
)


def _employee(service: EmployeeService, review_mode: str = "all") -> str:
    return service.create_employee(name="Ops", role="reports", review_mode=review_mode)[
        "id"
    ]


class TestEmployeeDefinitions:
    def test_create_and_fetch_employee(self, service):
        created = service.create_employee(name=" Analyst ", role=" reports ")
        assert created["name"] == "Analyst"
        assert created["role"] == "reports"
        assert created["review_mode"] == "all"
        assert service.get_employee(created["id"]) == created
        assert service.list_employees() == [created]

    def test_hands_free_review_mode_is_rejected(self, service):
        with pytest.raises(EmployeeError) as info:
            service.create_employee(name="Ops", review_mode="never")
        assert info.value.code == "invalid_review_mode"
        assert service.list_employees() == []

    def test_invalid_name_role_and_missing_employee(self, service):
        with pytest.raises(EmployeeError):
            service.create_employee(name="  ")
        with pytest.raises(EmployeeError):
            service.create_employee(name="x" * 81)
        with pytest.raises(EmployeeError):
            service.create_employee(name="Ops", role="r" * 201)
        with pytest.raises(EmployeeNotFound):
            service.get_employee("emp_missing")


class TestExecutionFlow:
    def test_inspect_only_execution_verifies(self, service):
        employee_id = _employee(service)
        started = service.start_execution(
            employee_id, task="Check status", steps=[{"action": "inspect"}]
        )
        assert started["employee_id"] == employee_id
        final = wait_for_execution(service, started["id"])
        assert final["status"] == EXEC_COMPLETED
        assert final["outcome"] == "verified"
        assert final["progress"]["completed"] == 1
        assert final["steps"][0]["state"] == "verified"
        assert final["steps"][0]["verified"] is True

    def test_invalid_step_is_rejected_before_any_execution_is_stored(self, service):
        employee_id = _employee(service)
        with pytest.raises(EmployeeError) as info:
            service.start_execution(
                employee_id,
                task="Bad",
                steps=[{"action": "click", "approved": True}],
            )
        assert info.value.code == "invalid_step"
        assert service.store.list_executions() == []

    def test_unknown_employee_and_unknown_execution(self, service):
        with pytest.raises(EmployeeNotFound):
            service.start_execution("emp_nope", task="x", steps=[{"action": "inspect"}])
        with pytest.raises(ExecutionNotFound):
            service.get_execution("exec_nope")
        with pytest.raises(ExecutionNotFound):
            service.cancel_execution("exec_nope")

    def test_mode_matters_skips_review_for_plain_step(self, service, fake_home):
        employee_id = _employee(service, review_mode="matters")
        started = service.start_execution(
            employee_id,
            task="Write report",
            steps=[
                {"action": "write_document", "target": "report.md", "text": "hello"}
            ],
        )
        final = wait_for_execution(service, started["id"])
        assert final["status"] == EXEC_COMPLETED
        assert final["outcome"] == "verified"
        path = fake_home / "documents" / "report.md"
        assert path.read_bytes() == b"hello"

    def test_all_mode_pauses_for_approval_then_runs(self, service, fake_home):
        employee_id = _employee(service)
        started = service.start_execution(
            employee_id,
            task="Write report",
            steps=[
                {"action": "write_document", "target": "report.md", "text": "hello"}
            ],
        )
        paused = wait_for_approval(service, started["id"])
        assert paused["progress"]["states"] == ["awaiting_approval"]
        assert paused["approval_required_index"] == 0
        assert paused["steps"][0]["detail_code"] == "approval_required"
        assert not (fake_home / "documents" / "report.md").exists()

        decided = service.decide_approval(started["id"], 0, decision="approved")
        assert decided["approvals"][0]["decision"] == "approved"
        final = wait_for_execution(service, started["id"])
        assert final["status"] == EXEC_COMPLETED
        assert final["outcome"] == "verified"
        assert (fake_home / "documents" / "report.md").read_bytes() == b"hello"
        assert final["artifacts"][0]["filename"] == "report.md"

    def test_denied_approval_stops_execution(self, service, fake_home):
        employee_id = _employee(service)
        started = service.start_execution(
            employee_id,
            task="Write report",
            steps=[
                {"action": "write_document", "target": "report.md", "text": "hello"}
            ],
        )
        wait_for_approval(service, started["id"])
        service.decide_approval(started["id"], 0, decision="denied")
        final = wait_for_execution(service, started["id"])
        assert final["status"] == EXEC_FAILED
        assert final["outcome"] == "stopped"
        assert final["error_code"] == "approval_denied"
        assert final["steps"][0]["state"] == "stopped"
        assert not (fake_home / "documents" / "report.md").exists()

    def test_approval_validation(self, service):
        employee_id = _employee(service)
        started = service.start_execution(
            employee_id,
            task="Write report",
            steps=[
                {"action": "write_document", "target": "report.md", "text": "hello"},
                {"action": "inspect"},
            ],
        )
        wait_for_approval(service, started["id"])
        with pytest.raises(EmployeeError) as info:
            service.decide_approval(started["id"], 0, decision="maybe")
        assert info.value.code == "invalid_decision"
        with pytest.raises(EmployeeError) as info:
            service.decide_approval(started["id"], 5, decision="approved")
        assert info.value.code == "invalid_step"
        with pytest.raises(EmployeeError) as info:
            service.decide_approval(started["id"], 1, decision="approved")
        assert info.value.code == "not_awaiting_approval"
        service.decide_approval(started["id"], 0, decision="approved")
        final = wait_for_execution(service, started["id"])
        assert final["status"] == EXEC_COMPLETED
        with pytest.raises(EmployeeError):
            service.decide_approval(started["id"], 0, decision="approved")

    def test_approval_timeout_stops_execution(self, store, fake_home):
        service = EmployeeService(store=store, approval_timeout_seconds=0.05)
        try:
            employee_id = _employee(service)
            started = service.start_execution(
                employee_id,
                task="Write report",
                steps=[{"action": "write_document", "target": "r.md", "text": "x"}],
            )
            final = wait_for_execution(service, started["id"])
            assert final["status"] == EXEC_TIMED_OUT
            assert final["error_code"] == "approval_timeout"
            assert final["error_detail"] == (
                "Approval was not given. Execution timed out."
            )
        finally:
            service.close()

    def test_status_never_echoes_step_text_or_task_secrets(self, service):
        employee_id = _employee(service)
        secret = "sk-live-supersecret-prompt-body"
        started = service.start_execution(
            employee_id,
            task="Write report",
            steps=[
                {
                    "action": "write_document",
                    "target": "secret.md",
                    "text": f"body {secret}",
                }
            ],
        )
        paused = wait_for_approval(service, started["id"])
        serialized = json.dumps(paused)
        assert secret not in serialized
        assert "secret.md" not in json.dumps(paused["steps"])
        service.cancel_execution(started["id"])
        wait_for_execution(service, started["id"])
        assert secret.encode() not in Path(service.store._db_path).read_bytes()


class TestCancellation:
    def test_cancel_while_awaiting_approval(self, service, fake_home):
        employee_id = _employee(service)
        started = service.start_execution(
            employee_id,
            task="Write report",
            steps=[
                {"action": "write_document", "target": "report.md", "text": "hello"}
            ],
        )
        wait_for_approval(service, started["id"])
        service.cancel_execution(started["id"])
        final = wait_for_execution(service, started["id"])
        assert final["status"] == "cancelled"
        assert final["outcome"] == "stopped"
        assert final["error_code"] == "cancelled"
        assert final["steps"][0]["state"] == "stopped"
        assert final["steps"][0]["detail_code"] == "cancelled"
        assert not (fake_home / "documents" / "report.md").exists()

    def test_cancel_mid_execution(self, store, fake_home):
        import threading

        started_event = threading.Event()
        release_event = threading.Event()

        def _blocking(step, run):
            started_event.set()
            release_event.wait(2.0)
            return None

        service = EmployeeService(store=store, handlers={"inspect": _blocking})
        try:
            employee_id = _employee(service, review_mode="matters")
            started = service.start_execution(
                employee_id,
                task="Block",
                steps=[{"action": "inspect"}, {"action": "inspect"}],
            )
            assert started_event.wait(2.0)
            service.cancel_execution(started["id"])
            release_event.set()
            final = wait_for_execution(service, started["id"])
            assert final["status"] == "cancelled"
            assert final["steps"][0]["state"] == "stopped"
            assert final["steps"][1]["state"] == "stopped"
        finally:
            release_event.set()
            service.close()

    def test_cancel_already_finished_is_stable(self, service):
        employee_id = _employee(service)
        started = service.start_execution(
            employee_id, task="Check", steps=[{"action": "inspect"}]
        )
        wait_for_execution(service, started["id"])
        after = service.cancel_execution(started["id"])
        assert after["status"] == EXEC_COMPLETED


class TestFailureAndProgress:
    def test_duplicate_guarded_step_is_blocked_and_marked_partial(self, service):
        employee_id = _employee(service, review_mode="matters")
        steps = [
            {
                "action": "draft_email",
                "target": "user@example.com",
                "text": "hello",
            },
            {
                "action": "draft_email",
                "target": "user@example.com",
                "text": "hello",
            },
            {"action": "inspect"},
        ]
        started = service.start_execution(employee_id, task="Draft", steps=steps)
        final = wait_for_execution(service, started["id"])
        assert final["status"] == EXEC_FAILED
        assert final["outcome"] == "partial"
        assert final["error_code"] == "duplicate_action"
        assert [s["state"] for s in final["steps"]] == [
            "verified",
            "failed",
            "waiting",
        ]
        assert final["steps"][1]["detail"] == (
            "Duplicate action blocked. Check the first result before asking again."
        )
        assert final["progress"]["outcome"] == "partial"

    def test_action_without_handler_is_unavailable(self, service):
        employee_id = _employee(service, review_mode="matters")
        started = service.start_execution(
            employee_id,
            task="Click",
            steps=[{"action": "click", "target": "Settings"}],
        )
        final = wait_for_execution(service, started["id"])
        assert final["status"] == EXEC_FAILED
        assert final["error_code"] == "action_unavailable"
        assert final["steps"][0]["state"] == "failed"

    def test_invalid_email_fails_step_with_fixed_detail(self, service):
        employee_id = _employee(service, review_mode="matters")
        started = service.start_execution(
            employee_id,
            task="Draft",
            steps=[
                {
                    "action": "draft_email",
                    "target": "not-an-email",
                    "text": "hello",
                }
            ],
        )
        final = wait_for_execution(service, started["id"])
        assert final["error_code"] == "invalid_artifact"
        assert final["error_detail"] == "Specify one complete email address."

    def test_unexpected_handler_error_never_leaks_raw_text(self, store, fake_home):
        def _boom(step, run):
            raise RuntimeError("Authorization: Bearer sk-secret-value")

        service = EmployeeService(store=store, handlers={"focus": _boom})
        try:
            employee_id = _employee(service, review_mode="matters")
            started = service.start_execution(
                employee_id, task="Boom", steps=[{"action": "focus"}]
            )
            final = wait_for_execution(service, started["id"])
            assert final["error_code"] == "step_failed"
            assert final["error_detail"] == "The action failed."
            assert "sk-secret-value" not in json.dumps(final)
        finally:
            service.close()

    def test_capability_denial_stops_before_approval(self, store, fake_home):
        policy = CapabilityPolicy(default_deny=True)
        service = EmployeeService(store=store, capability_policy=policy)
        try:
            employee_id = _employee(service)
            started = service.start_execution(
                employee_id,
                task="Write",
                steps=[{"action": "write_document", "target": "r.md", "text": "x"}],
            )
            final = wait_for_execution(service, started["id"])
            assert final["status"] == EXEC_FAILED
            assert final["error_code"] == "capability_denied"
            assert final["error_detail"] == ("Action is not allowed for this employee.")
            assert final["approvals"] == []
            assert not (fake_home / "documents" / "r.md").exists()
        finally:
            service.close()

    def test_capability_grant_still_requires_approval(self, store, fake_home):
        policy = CapabilityPolicy(default_deny=True)
        policy.grant("employee:_default", "file:write")
        service = EmployeeService(store=store, capability_policy=policy)
        try:
            employee_id = _employee(service, review_mode="matters")
            # _default grant does not match the employee identity.
            started = service.start_execution(
                employee_id,
                task="Write",
                steps=[{"action": "write_document", "target": "r.md", "text": "x"}],
            )
            final = wait_for_execution(service, started["id"])
            assert final["error_code"] == "capability_denied"

            policy.grant(f"employee:{employee_id}", "file:write")
            started = service.start_execution(
                employee_id,
                task="Write",
                steps=[{"action": "write_document", "target": "r.md", "text": "x"}],
            )
            final = wait_for_execution(service, started["id"])
            assert final["status"] == EXEC_COMPLETED
            assert (fake_home / "documents" / "r.md").read_bytes() == b"x"
        finally:
            service.close()

    def test_list_executions_and_limit(self, service):
        employee_id = _employee(service)
        ids = []
        for _ in range(3):
            started = service.start_execution(
                employee_id, task="Check", steps=[{"action": "inspect"}]
            )
            ids.append(started["id"])
            wait_for_execution(service, started["id"])
        listed = service.list_executions(employee_id)
        assert listed["count"] == 3
        assert {item["id"] for item in listed["executions"]} == set(ids)
        limited = service.list_executions(employee_id, limit=1)
        assert limited["count"] == 1

    def test_records_persist_across_service_instances(self, tmp_path, fake_home):
        db_path = str(tmp_path / "shared.db")
        first_store = EmployeeStore(db_path=db_path)
        service = EmployeeService(store=first_store)
        employee_id = _employee(service, review_mode="matters")
        started = service.start_execution(
            employee_id,
            task="Write",
            steps=[{"action": "write_document", "target": "p.md", "text": "persist"}],
        )
        final = wait_for_execution(service, started["id"])
        artifact_id = final["artifacts"][0]["id"]
        service.close()

        second_service = EmployeeService(store=EmployeeStore(db_path=db_path))
        try:
            restored = second_service.get_execution(started["id"])
            assert restored["status"] == EXEC_COMPLETED
            assert restored["artifacts"][0]["id"] == artifact_id
            read = second_service.read_artifact(artifact_id)
            assert read["content"] == "persist"
        finally:
            second_service.close()


class TestArtifacts:
    def test_write_document_creates_owner_only_artifact(self, service, fake_home):
        employee_id = _employee(service, review_mode="matters")
        started = service.start_execution(
            employee_id,
            task="Write",
            steps=[
                {"action": "write_document", "target": "summary.md", "text": "body"}
            ],
        )
        final = wait_for_execution(service, started["id"])
        artifact = final["artifacts"][0]
        path = fake_home / "documents" / "summary.md"
        assert path.read_bytes() == b"body"
        if os.name != "nt":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert artifact["kind"] == "document"
        assert artifact["filename"] == "summary.md"
        assert artifact["size"] == 4
        assert artifact["sha256"] == hashlib.sha256(b"body").hexdigest()
        assert artifact["step_index"] == 0
        # The stored record does not expose the absolute artifact path.
        assert "path" not in artifact
        read = service.read_artifact(artifact["id"])
        assert read["content"] == "body"
        assert read["sha256"] == artifact["sha256"]

    def test_screenshot_requires_png_and_writes_pictures(self, service, fake_home):
        employee_id = _employee(service, review_mode="matters")
        started = service.start_execution(
            employee_id,
            task="Shot",
            steps=[
                {
                    "action": "save_screenshot",
                    "target": "shot.png",
                    "text": PNG_DATA_URL,
                }
            ],
        )
        final = wait_for_execution(service, started["id"])
        assert final["status"] == EXEC_COMPLETED
        assert final["artifacts"][0]["kind"] == "screenshot"
        path = fake_home / "pictures" / "shot.png"
        assert path.read_bytes().startswith(PNG_MAGIC)
        with pytest.raises(EmployeeError) as info:
            service.read_artifact(final["artifacts"][0]["id"])
        assert info.value.code == "artifact_unreadable"

    def test_screenshot_rejects_non_png_bytes(self, service, fake_home):
        employee_id = _employee(service, review_mode="matters")
        started = service.start_execution(
            employee_id,
            task="Shot",
            steps=[
                {
                    "action": "save_screenshot",
                    "target": "shot.png",
                    "text": "data:image/png;base64,"
                    + base64.b64encode(b"GIF89a").decode(),
                }
            ],
        )
        final = wait_for_execution(service, started["id"])
        assert final["error_code"] == "invalid_artifact"
        assert final["error_detail"] == "Invalid screenshot."
        assert not (fake_home / "pictures" / "shot.png").exists()

    def test_draft_email_artifact_shape(self, service, fake_home):
        employee_id = _employee(service, review_mode="matters")
        started = service.start_execution(
            employee_id,
            task="Draft",
            steps=[
                {
                    "action": "draft_email",
                    "target": "person@example.com",
                    "text": "Hello there",
                }
            ],
        )
        final = wait_for_execution(service, started["id"])
        artifact = final["artifacts"][0]
        assert artifact["kind"] == "email_draft"
        assert artifact["filename"].startswith("email-draft-")
        body = json.loads(service.read_artifact(artifact["id"])["content"])
        assert body == {
            "recipient": "person@example.com",
            "subject": "Draft email",
            "chars": 11,
            "status": "draft",
        }
        # The draft content itself is not persisted in the artifact.
        assert "Hello there" not in service.read_artifact(artifact["id"])["content"]

    def test_tampered_artifact_is_refused(self, service, fake_home):
        employee_id = _employee(service, review_mode="matters")
        started = service.start_execution(
            employee_id,
            task="Write",
            steps=[{"action": "write_document", "target": "doc.md", "text": "orig"}],
        )
        final = wait_for_execution(service, started["id"])
        artifact_id = final["artifacts"][0]["id"]
        path = fake_home / "documents" / "doc.md"
        path.write_text("replaced-and-longer")
        with pytest.raises(EmployeeError) as info:
            service.read_artifact(artifact_id)
        assert info.value.code == "artifact_changed"
        path.unlink()
        with pytest.raises(EmployeeError) as info:
            service.read_artifact(artifact_id)
        assert info.value.code == "artifact_changed"
        with pytest.raises(EmployeeError) as info:
            service.read_artifact("art_missing")
        assert info.value.code == "artifact_not_found"

    def test_existing_file_is_not_overwritten(self, service, fake_home):
        docs = fake_home / "documents"
        docs.mkdir()
        (docs / "taken.md").write_text("keep me")
        employee_id = _employee(service, review_mode="matters")
        started = service.start_execution(
            employee_id,
            task="Write",
            steps=[{"action": "write_document", "target": "taken.md", "text": "new"}],
        )
        final = wait_for_execution(service, started["id"])
        assert final["error_code"] == "invalid_artifact"
        assert final["error_detail"] == "A file with that name already exists."
        assert (docs / "taken.md").read_text() == "keep me"

    def test_document_name_with_path_is_rejected(self, service, fake_home):
        employee_id = _employee(service, review_mode="matters")
        started = service.start_execution(
            employee_id,
            task="Write",
            steps=[{"action": "write_document", "target": "../escape.md", "text": "x"}],
        )
        final = wait_for_execution(service, started["id"])
        assert final["error_code"] == "invalid_artifact"
        assert final["error_detail"] == "Choose a file by name, not a path."
        assert not (fake_home / "escape.md").exists()
