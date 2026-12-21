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
        ("GET", "/v1/employees/roles"),
        ("POST", "/v1/employees/seed"),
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


class TestRoleProfileRoutes:
    def test_roles_lists_the_ten_builtin_profiles(self, client):
        response = client.get("/v1/employees/roles")
        assert response.status_code == 200
        body = response.json()
        assert body["count"] == 10
        assert len(body["roles"]) == 10
        profiles = {role["profile"] for role in body["roles"]}
        assert len(profiles) == 10
        assert {"profile", "name", "role", "review_mode"} == set(body["roles"][0])
        assert all(role["review_mode"] == "all" for role in body["roles"])

    def test_seed_creates_ten_profiles_once(self, client):
        first = client.post("/v1/employees/seed")
        assert first.status_code == 201
        assert first.json()["created_count"] == 10
        assert first.json()["count"] == 10
        assert all(item["profile"] for item in first.json()["created"])
        second = client.post("/v1/employees/seed")
        assert second.status_code == 201
        assert second.json()["created_count"] == 0
        assert second.json()["created"] == []
        assert second.json()["count"] == 10
        listed = client.get("/v1/employees").json()
        assert listed["count"] == 10

    def test_create_accepts_known_profile_and_rejects_unknown(self, client):
        created = client.post(
            "/v1/employees",
            json={
                "name": "Research Analyst",
                "role": "research",
                "profile": "research_analyst",
            },
        )
        assert created.status_code == 201
        assert created.json()["profile"] == "research_analyst"
        bad = client.post(
            "/v1/employees",
            json={"name": "Nope", "profile": "not_a_profile"},
        )
        assert bad.status_code == 400
        assert bad.json()["detail"] == {
            "code": "invalid_profile",
            "message": "Unknown employee profile.",
        }

    def test_profile_is_optional_and_defaults_empty(self, client):
        created = client.post("/v1/employees", json={"name": "Plain"})
        assert created.status_code == 201
        assert created.json()["profile"] == ""


class TestErrorStatusMapping:
    @pytest.mark.parametrize(
        "code,status",
        [
            ("capacity_exceeded", 429),
            ("rate_limited", 429),
            ("engine_unavailable", 503),
            ("ai_task_failed", 502),
            ("capability_denied", 403),
            ("invalid_profile", 400),
            ("approval_required", 409),
            ("timed_out", 400),
        ],
    )
    def test_error_codes_map_to_stable_statuses(self, code, status):
        from ultron.employees.employee_errors import EmployeeError
        from ultron.employees.employee_router import _error_status

        assert _error_status(EmployeeError("x", code=code)) == status

    def test_capacity_exceeded_is_429_over_http(self, service, fake_home):  # noqa: ARG001
        from ultron.employees.employee_service import EmployeeService

        capped = EmployeeService(
            store=service.store,
            approval_timeout_seconds=2.0,
            max_concurrent_executions=1,
        )
        try:
            app = FastAPI()
            app.state.employee_service = capped
            app.include_router(router)
            http = TestClient(app)
            employee_id = _create_employee(http, review_mode="all")
            body = {
                "task": "pauses",
                "steps": [{"action": "write_document", "target": "a.md", "text": "x"}],
            }
            first = http.post(f"/v1/employees/{employee_id}/executions", json=body)
            assert first.status_code == 201
            wait_for_approval(capped, first.json()["id"])
            second = http.post(
                f"/v1/employees/{employee_id}/executions",
                json={"task": "second", "steps": [{"action": "inspect"}]},
            )
            assert second.status_code == 429
            assert second.json()["detail"] == {
                "code": "capacity_exceeded",
                "message": "Too many executions are already running. Try again later.",
            }
        finally:
            capped.close()

    def test_capability_denied_is_403_over_http(self, service, fake_home):  # noqa: ARG001
        from ultron.security.capabilities import CapabilityPolicy

        service.capability_policy = CapabilityPolicy(default_deny=True)
        app = FastAPI()
        app.state.employee_service = service
        app.include_router(router)
        http = TestClient(app)
        employee_id = _create_employee(http, review_mode="matters")
        response = http.post(
            f"/v1/employees/{employee_id}/executions",
            json={
                "task": "denied",
                "steps": [{"action": "write_document", "text": "x"}],
            },
        )
        # The step is accepted; the denial is recorded on the execution.
        assert response.status_code == 201
        import time

        deadline = time.monotonic() + 5.0
        snapshot = response.json()
        while time.monotonic() < deadline:
            snapshot = http.get(
                f"/v1/employees/executions/{response.json()['id']}"
            ).json()
            if snapshot["status"] in {"completed", "failed", "timed_out", "cancelled"}:
                break
            time.sleep(0.01)
        assert snapshot["status"] == "failed"
        assert snapshot["error_code"] == "capability_denied"


class TestLazyServiceWiring:
    def test_service_is_built_once_from_app_state_and_reused(
        self, monkeypatch, tmp_path
    ):
        from unittest.mock import MagicMock

        from ultron.employees import employee_store

        monkeypatch.setattr(employee_store, "get_config_dir", lambda: tmp_path)
        monkeypatch.setattr(
            "pathlib.Path.home", classmethod(lambda cls: tmp_path / "home")
        )
        (tmp_path / "home").mkdir(parents=True, exist_ok=True)
        app = FastAPI()
        app.state.engine = MagicMock()
        app.state.model = "gpt-4o-mini"
        app.state.capability_policy = MagicMock()
        app.state.rate_limiter = MagicMock()
        app.state.audit_logger = MagicMock()
        app.include_router(router)
        http = TestClient(app)
        assert http.get("/v1/employees").status_code == 200
        built = app.state.employee_service
        assert built is not None
        assert built.engine is app.state.engine
        assert built.model == "gpt-4o-mini"
        assert built.capability_policy is app.state.capability_policy
        assert built.rate_limiter is app.state.rate_limiter
        assert built.audit_logger is app.state.audit_logger
        assert http.get("/v1/employees").status_code == 200
        assert app.state.employee_service is built
        built.close()

    def test_taskflore_mode_never_builds_a_service(self, monkeypatch):
        from ultron.employees import employee_router

        monkeypatch.setattr(employee_router, "get_service", lambda: "fallback")
        app = FastAPI()
        app.state.taskflore_mode = True
        app.include_router(router)
        request = type("R", (), {"app": app})()
        assert employee_router._service(request) == "fallback"
        assert getattr(app.state, "employee_service", None) is None


class TestServerAppWiring:
    @staticmethod
    def _config():
        from ultron.core.config import UltronConfig

        cfg = UltronConfig()
        cfg.analytics.enabled = False
        cfg.traces.enabled = False
        cfg.security.enabled = False
        return cfg

    @staticmethod
    def _engine():
        class _MinimalEngine:
            engine_id = "cloud"
            is_cloud = True

            def health(self):
                return True

            def list_models(self):
                return ["test-model"]

        return _MinimalEngine()

    def test_create_app_wires_employee_service_to_real_engine(self):
        from ultron.employees.employee_service import EmployeeService
        from ultron.server.app import create_app

        engine = self._engine()
        app = create_app(engine, "test-model", config=self._config())
        service = app.state.employee_service
        assert isinstance(service, EmployeeService)
        assert service.engine is engine
        assert service.model == "test-model"
        service.close()

    def test_taskflore_mode_has_no_employee_service_and_no_routes(self):
        from ultron.server.app import create_app

        app = create_app(
            self._engine(),
            "gpt-4o-mini",
            config=self._config(),
            engine_name="cloud",
            api_key="t" * 40,
            taskflore_mode=True,
            taskflore_model="gpt-4o-mini",
            taskflore_max_inference_seconds=5.0,
        )
        assert app.state.employee_service is None
        paths = {getattr(route, "path", "") for route in app.routes}
        assert not any(path.startswith("/v1/employees") for path in paths)
