"""HTTP tests for the /v1/employees router."""

from __future__ import annotations

import base64
import json

import pytest

pytest.importorskip("fastapi", reason="openjarvis[server] not installed")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from tests.employees.conftest import wait_for_approval  # noqa: E402
from ultron.employees.employee_artifacts import PNG_MAGIC  # noqa: E402
from ultron.employees.employee_router import router  # noqa: E402
from ultron.server.api_routes import include_all_routes  # noqa: E402

PNG_DATA_URL = (
    "data:image/png;base64," + base64.b64encode(PNG_MAGIC + b"pixels").decode()
)


@pytest.fixture
def client(service, fake_home):  # noqa: ARG001 - fake_home isolates artifacts
    app = FastAPI()
    app.state.employee_service = service
    app.include_router(router)
    return TestClient(app)


def _create_employee(client: TestClient, review_mode: str = "all") -> str:
    response = client.post(
        "/v1/employees",
        json={"name": "Ops", "role": "reports", "review_mode": review_mode},
    )
    assert response.status_code == 201
    return response.json()["id"]


@pytest.mark.parametrize(
    "method,template",
    [
        ("GET", "/v1/employees"),
        ("POST", "/v1/employees"),
        ("GET", "/v1/employees/{employee_id}"),
        ("GET", "/v1/employees/{employee_id}/executions"),
        ("POST", "/v1/employees/{employee_id}/executions"),
        ("GET", "/v1/employees/executions/{execution_id}"),
        ("POST", "/v1/employees/executions/{execution_id}/cancel"),
        ("POST", "/v1/employees/executions/{execution_id}/approvals/{idx}"),
        ("GET", "/v1/employees/artifacts/{artifact_id}"),
        ("GET", "/v1/employees/artifacts/{artifact_id}/download"),
    ],
)
def test_router_is_mounted_by_include_all_routes(method, template):
    app = FastAPI()
    include_all_routes(app)
    methods = set()
    for route in app.routes:
        if getattr(route, "path", "") == template:
            methods.update(getattr(route, "methods", ()) or ())
    assert method in methods, template


class TestEmployeeRoutes:
    def test_create_list_and_get(self, client):
        employee_id = _create_employee(client)
        listed = client.get("/v1/employees")
        assert listed.status_code == 200
        assert listed.json()["count"] == 1
        assert listed.json()["employees"][0]["id"] == employee_id
        fetched = client.get(f"/v1/employees/{employee_id}")
        assert fetched.status_code == 200
        assert fetched.json()["name"] == "Ops"

    def test_create_rejects_hands_free_mode_and_extra_fields(self, client):
        response = client.post(
            "/v1/employees", json={"name": "Ops", "review_mode": "never"}
        )
        assert response.status_code == 400
        assert response.json()["detail"] == {
            "code": "invalid_review_mode",
            "message": "Hands-free mode is not allowed. Choose all, matters or clicks.",
        }
        response = client.post("/v1/employees", json={"name": "Ops", "approved": True})
        assert response.status_code == 422
        assert client.get("/v1/employees").json()["count"] == 0

    def test_missing_employee_is_404(self, client):
        response = client.get("/v1/employees/emp_missing")
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "employee_not_found"
        missing = client.get("/v1/employees/emp_missing/executions")
        assert missing.status_code == 404
        assert client.get("/v1/employees/executions/exec_missing").status_code == 404


class TestExecutionRoutes:
    def test_start_and_fetch_execution(self, client):
        employee_id = _create_employee(client, review_mode="matters")
        response = client.post(
            f"/v1/employees/{employee_id}/executions",
            json={
                "task": "Write report",
                "steps": [
                    {"action": "write_document", "target": "r.md", "text": "body"}
                ],
            },
        )
        assert response.status_code == 201
        execution_id = response.json()["id"]
        fetched = client.get(f"/v1/employees/executions/{execution_id}")
        assert fetched.status_code == 200
        assert fetched.json()["employee_id"] == employee_id
        listed = client.get(f"/v1/employees/{employee_id}/executions")
        assert listed.status_code == 200
        assert listed.json()["count"] == 1

    def test_step_body_rejects_extra_fields_and_lists(self, client):
        employee_id = _create_employee(client)
        body = {"task": "x", "steps": [{"action": "inspect"}], "approved": True}
        response = client.post(f"/v1/employees/{employee_id}/executions", json=body)
        assert response.status_code == 422
        bad_step = {
            "task": "x",
            "steps": [{"action": "click", "approved": True}],
        }
        response = client.post(f"/v1/employees/{employee_id}/executions", json=bad_step)
        assert response.status_code == 400
        assert response.json()["detail"] == {
            "code": "invalid_step",
            "message": "Step contains unsupported fields.",
        }
        too_many = {"task": "x", "steps": [{"action": "inspect"}] * 9}
        assert (
            client.post(
                f"/v1/employees/{employee_id}/executions", json=too_many
            ).status_code
            == 422
        )

    def test_approval_flow_through_http(self, client, service, fake_home):
        employee_id = _create_employee(client)
        execution_id = client.post(
            f"/v1/employees/{employee_id}/executions",
            json={
                "task": "Write report",
                "steps": [
                    {"action": "write_document", "target": "report.md", "text": "hello"}
                ],
            },
        ).json()["id"]
        wait_for_approval(service, execution_id)

        body = {"decision": "approved"}
        extra = {"decision": "approved", "approved": True}
        assert (
            client.post(
                f"/v1/employees/executions/{execution_id}/approvals/0", json=extra
            ).status_code
            == 422
        )
        decision = client.post(
            f"/v1/employees/executions/{execution_id}/approvals/0", json=body
        )
        assert decision.status_code == 200
        assert decision.json()["approvals"][0]["decision"] == "approved"
        again = client.post(
            f"/v1/employees/executions/{execution_id}/approvals/0", json=body
        )
        assert again.status_code == 409
        assert (fake_home / "documents" / "report.md").read_bytes() == b"hello"
        import time

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snapshot = client.get(f"/v1/employees/executions/{execution_id}").json()
            if snapshot["status"] == "completed":
                break
            time.sleep(0.01)
        assert snapshot["status"] == "completed"
        assert snapshot["outcome"] == "verified"

    def test_cancel_route(self, client, service):
        employee_id = _create_employee(client)
        execution_id = client.post(
            f"/v1/employees/{employee_id}/executions",
            json={
                "task": "Write report",
                "steps": [{"action": "write_document", "target": "r.md", "text": "x"}],
            },
        ).json()["id"]
        wait_for_approval(service, execution_id)
        cancelled = client.post(f"/v1/employees/executions/{execution_id}/cancel")
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"
        assert (
            client.post("/v1/employees/executions/exec_missing/cancel").status_code
            == 404
        )

    def test_invalid_approval_body_and_decision(self, client, service):
        employee_id = _create_employee(client)
        execution_id = client.post(
            f"/v1/employees/{employee_id}/executions",
            json={
                "task": "Write report",
                "steps": [{"action": "write_document", "target": "r.md", "text": "x"}],
            },
        ).json()["id"]
        wait_for_approval(service, execution_id)
        bad = client.post(
            f"/v1/employees/executions/{execution_id}/approvals/0",
            json={"decision": "maybe"},
        )
        assert bad.status_code == 422
        wrong_index = client.post(
            f"/v1/employees/executions/{execution_id}/approvals/3",
            json={"decision": "approved"},
        )
        assert wrong_index.status_code == 400
        assert wrong_index.json()["detail"]["code"] == "invalid_step"


class TestArtifactRoutes:
    def _run_write(self, client, service):
        employee_id = _create_employee(client, review_mode="matters")
        execution_id = client.post(
            f"/v1/employees/{employee_id}/executions",
            json={
                "task": "Write",
                "steps": [
                    {"action": "write_document", "target": "out.md", "text": "payload"}
                ],
            },
        ).json()["id"]
        import time

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snapshot = service.get_execution(execution_id)
            if snapshot["status"] == "completed":
                return snapshot
            time.sleep(0.01)
        raise AssertionError("execution did not complete")

    def test_read_and_download_artifact(self, client, service):
        snapshot = self._run_write(client, service)
        artifact_id = snapshot["artifacts"][0]["id"]
        read = client.get(f"/v1/employees/artifacts/{artifact_id}")
        assert read.status_code == 200
        assert read.json()["content"] == "payload"
        download = client.get(f"/v1/employees/artifacts/{artifact_id}/download")
        assert download.status_code == 200
        assert download.content == b"payload"
        assert download.headers["x-content-type-options"] == "nosniff"

    def test_unreadable_and_missing_artifacts(self, client, service, fake_home):
        employee_id = _create_employee(client, review_mode="matters")
        execution_id = client.post(
            f"/v1/employees/{employee_id}/executions",
            json={
                "task": "Shot",
                "steps": [
                    {
                        "action": "save_screenshot",
                        "target": "shot.png",
                        "text": PNG_DATA_URL,
                    }
                ],
            },
        ).json()["id"]
        import time

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snapshot = service.get_execution(execution_id)
            if snapshot["status"] == "completed":
                break
            time.sleep(0.01)
        artifact_id = snapshot["artifacts"][0]["id"]
        unreadable = client.get(f"/v1/employees/artifacts/{artifact_id}")
        assert unreadable.status_code == 415
        missing = client.get("/v1/employees/artifacts/art_missing")
        assert missing.status_code == 404
        assert missing.json()["detail"]["code"] == "artifact_not_found"

    def test_status_payload_has_no_absolute_paths(self, client, service, fake_home):
        snapshot = self._run_write(client, service)
        serialized = json.dumps(snapshot)
        assert str(fake_home) not in serialized
        assert "payload" not in serialized
