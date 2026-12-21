"""Security tests for the tool-credential and SendBlue credential routes.

``agent_manager_routes.py`` exposes the credential write/delete/status surface
under ``/v1/tools/{tool_name}/credentials`` and three SendBlue helpers that
accept supplied API keys. These tests prove that:

* a policy-denied or default-deny server principal is refused (403) before any
  credential is read from disk, written to disk, or sent upstream;
* the refusal never echoes a secret or exception text and publishes a
  ``CAPABILITY_DENIED`` event for the server principal;
* an allowed principal keeps the full lifecycle working, and status returns
  booleans only;
* bad input (unknown tool, undeclared key, non-string value, malformed body) is
  rejected with fixed sentences rather than ``str(exc)`` / validation echoes;
* SendBlue upstream failures and transport exceptions become fixed 502
  sentences and never include upstream bodies or key material.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from ultron.core.events import EventBus, EventType  # noqa: E402
from ultron.security.capabilities import CapabilityPolicy  # noqa: E402
from ultron.server.agent_manager_routes import (  # noqa: E402
    create_agent_manager_router,
)

SECRET = "sk-live-CREDENTIAL-TEST-0123456789abcdef"


def _app(*, policy: CapabilityPolicy | None, bus: EventBus | None = None) -> FastAPI:
    app = FastAPI()
    app.state.capability_policy = policy
    app.state.bus = bus
    app.state.rate_limiter = None
    for router in create_agent_manager_router(MagicMock()):
        app.include_router(router)
    return app


def _deny_all() -> CapabilityPolicy:
    return CapabilityPolicy(default_deny=True)


def _allow_server_admin() -> CapabilityPolicy:
    policy = CapabilityPolicy(default_deny=True)
    policy.grant("server:api", "system:admin")
    return policy


@pytest.fixture
def cred_home(tmp_path, monkeypatch):
    """Isolate credentials.toml and clear every tool key from the env."""
    home = tmp_path / "openjarvis-home"
    monkeypatch.setenv("OPENJARVIS_HOME", str(home))
    for name in (
        "TAVILY_API_KEY",
        "YOUDOTCOM_API_KEY",
        "SERPLY_API_KEY",
        "FIRECRAWL_API_KEY",
        "OPENWEATHERMAP_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    return home


class TestCredentialRoutesCapabilityGate:
    def test_default_deny_blocks_save_before_touching_disk(self, cred_home):
        app = _app(policy=_deny_all())
        bus = EventBus(record_history=True)
        app.state.bus = bus
        client = TestClient(app)

        resp = client.post(
            "/v1/tools/web_search/credentials",
            json={"TAVILY_API_KEY": SECRET},
        )

        assert resp.status_code == 403
        assert resp.json() == {"detail": "Action is not allowed."}
        assert SECRET not in resp.text
        assert not (cred_home / "credentials.toml").exists()
        assert "TAVILY_API_KEY" not in __import__("os").environ
        denied = [
            event
            for event in bus.history
            if event.event_type == EventType.CAPABILITY_DENIED
        ]
        assert denied[-1].data == {
            "agent_id": "server:api",
            "capability": "system:admin",
            "tool": "tool_credentials_save",
        }
        assert SECRET not in json.dumps([e.data for e in bus.history], default=str)

    def test_default_deny_blocks_status_before_reading_credentials(self, cred_home):
        app = _app(policy=_deny_all())
        client = TestClient(app)

        resp = client.get("/v1/tools/web_search/credentials/status")

        assert resp.status_code == 403
        assert resp.json() == {"detail": "Action is not allowed."}

    def test_default_deny_blocks_delete_before_touching_disk(self, cred_home):
        # Seed a credential as an allowed caller first.
        allowed = TestClient(_app(policy=_allow_server_admin()))
        assert (
            allowed.post(
                "/v1/tools/web_search/credentials",
                json={"TAVILY_API_KEY": "tvly-existing"},
            ).status_code
            == 200
        )
        app = _app(policy=_deny_all())
        client = TestClient(app)

        resp = client.delete("/v1/tools/web_search/credentials/TAVILY_API_KEY")

        assert resp.status_code == 403
        assert (cred_home / "credentials.toml").exists()
        assert allowed.get("/v1/tools/web_search/credentials/status").json()[
            "TAVILY_API_KEY"
        ]

    def test_agent_specific_deny_also_blocks_credential_routes(self, cred_home):
        policy = CapabilityPolicy(default_deny=False)
        policy.deny("server:api", "system:admin")
        client = TestClient(_app(policy=policy))

        resp = client.post(
            "/v1/tools/web_search/credentials",
            json={"TAVILY_API_KEY": SECRET},
        )

        assert resp.status_code == 403
        assert SECRET not in resp.text
        assert not (cred_home / "credentials.toml").exists()

    def test_rate_limit_returns_429_without_mutation(self, cred_home):
        class _DenyLimiter:
            def __init__(self):
                self.keys = []

            def check(self, key):
                self.keys.append(key)
                return False, 1.5

        app = _app(policy=_allow_server_admin())
        limiter = _DenyLimiter()
        app.state.rate_limiter = limiter
        client = TestClient(app)

        resp = client.post(
            "/v1/tools/web_search/credentials",
            json={"TAVILY_API_KEY": SECRET},
        )

        assert resp.status_code == 429
        assert SECRET not in resp.text
        assert limiter.keys == ["server:api:tool_credentials_save"]
        assert not (cred_home / "credentials.toml").exists()

    @pytest.mark.parametrize(
        "path,method,payload",
        [
            (
                "/v1/channels/sendblue/verify",
                "post",
                {"api_key_id": "k", "api_secret_key": SECRET},
            ),
            (
                "/v1/channels/sendblue/register-webhook",
                "post",
                {
                    "api_key_id": "k",
                    "api_secret_key": SECRET,
                    "webhook_url": "https://example.com/webhooks/sendblue",
                },
            ),
            (
                "/v1/channels/sendblue/test",
                "post",
                {
                    "api_key_id": "k",
                    "api_secret_key": SECRET,
                    "from_number": "+15550000000",
                    "to_number": "+15551234567",
                },
            ),
        ],
    )
    def test_default_deny_blocks_sendblue_routes_before_network(
        self, path, method, payload
    ):
        client = TestClient(_app(policy=_deny_all()))
        with patch("httpx.AsyncClient") as mock_client_cls:
            resp = getattr(client, method)(path, json=payload)
        mock_client_cls.assert_not_called()
        assert resp.status_code == 403
        assert resp.json() == {"detail": "Action is not allowed."}
        assert SECRET not in resp.text


class TestCredentialRoutingWithAllowedPrincipal:
    def test_allowed_principal_keeps_full_lifecycle_and_never_sees_values(
        self, cred_home
    ):
        client = TestClient(_app(policy=_allow_server_admin()))

        saved = client.post(
            "/v1/tools/web_search/credentials",
            json={"TAVILY_API_KEY": "tvly-allowed"},
        )
        assert saved.status_code == 200
        assert saved.json() == {"saved": ["TAVILY_API_KEY"]}
        assert "tvly-allowed" not in saved.text

        status = client.get("/v1/tools/web_search/credentials/status")
        assert status.status_code == 200
        assert status.json() == {
            "TAVILY_API_KEY": True,
            "YOUDOTCOM_API_KEY": False,
            "SERPLY_API_KEY": False,
            "FIRECRAWL_API_KEY": False,
        }
        assert all(isinstance(v, bool) for v in status.json().values())
        assert "tvly-allowed" not in status.text

        deleted = client.delete("/v1/tools/web_search/credentials/TAVILY_API_KEY")
        assert deleted.status_code == 200
        assert deleted.json() == {"deleted": "TAVILY_API_KEY"}
        assert (
            client.get("/v1/tools/web_search/credentials/status").json()[
                "TAVILY_API_KEY"
            ]
            is False
        )

    def test_no_policy_configured_keeps_local_mode_working(self, cred_home):
        client = TestClient(_app(policy=None))

        resp = client.post(
            "/v1/tools/web_search/credentials",
            json={"TAVILY_API_KEY": "tvly-local"},
        )

        assert resp.status_code == 200
        assert resp.json() == {"saved": ["TAVILY_API_KEY"]}


class TestCredentialRouteInputValidation:
    def test_unknown_tool_is_404_and_writes_nothing(self, cred_home):
        client = TestClient(_app(policy=_allow_server_admin()))

        resp = client.post(
            "/v1/tools/no_such_tool/credentials",
            json={"TAVILY_API_KEY": SECRET},
        )

        assert resp.status_code == 404
        assert resp.json() == {"detail": "Unknown tool."}
        assert SECRET not in resp.text
        assert not (cred_home / "credentials.toml").exists()

    def test_unknown_credential_key_is_400_and_not_echoed(self, cred_home):
        client = TestClient(_app(policy=_allow_server_admin()))

        resp = client.post(
            "/v1/tools/web_search/credentials",
            json={"NOT_A_DECLARED_KEY": SECRET},
        )

        assert resp.status_code == 400
        assert resp.json() == {"detail": "Unknown credential key."}
        assert SECRET not in resp.text
        assert not (cred_home / "credentials.toml").exists()

    @pytest.mark.parametrize(
        "payload",
        [
            {},
            [],
            "string-body",
            {"TAVILY_API_KEY": 12345},
            {"TAVILY_API_KEY": SECRET, "EXTRA": "x"},
        ],
    )
    def test_malformed_payloads_are_400_without_echo(self, cred_home, payload):
        client = TestClient(_app(policy=_allow_server_admin()))

        resp = client.post(
            "/v1/tools/web_search/credentials",
            content=json.dumps(payload),
            headers={"Content-Type": "application/json"},
        )

        assert resp.status_code == 400
        assert resp.json()["detail"] in {
            "Invalid credential payload.",
            "Unknown credential key.",
            "Invalid credential value.",
        }
        assert SECRET not in resp.text
        assert not (cred_home / "credentials.toml").exists()

    def test_non_json_body_is_400(self, cred_home):
        client = TestClient(_app(policy=_allow_server_admin()))

        resp = client.post(
            "/v1/tools/web_search/credentials",
            content=b"not json",
            headers={"Content-Type": "application/json"},
        )

        assert resp.status_code == 400
        assert resp.json() == {"detail": "Invalid credential payload."}

    def test_empty_value_is_rejected(self, cred_home):
        client = TestClient(_app(policy=_allow_server_admin()))

        resp = client.post(
            "/v1/tools/web_search/credentials",
            json={"TAVILY_API_KEY": "   "},
        )

        assert resp.status_code == 400
        assert resp.json() == {"detail": "Invalid credential value."}
        assert not (cred_home / "credentials.toml").exists()

    def test_unknown_key_on_delete_is_400(self, cred_home):
        client = TestClient(_app(policy=_allow_server_admin()))

        resp = client.delete("/v1/tools/web_search/credentials/UNKNOWN_KEY")

        assert resp.status_code == 400
        assert resp.json() == {"detail": "Unknown credential key."}

    def test_unknown_tool_status_is_404(self, cred_home):
        client = TestClient(_app(policy=_allow_server_admin()))

        resp = client.get("/v1/tools/no_such_tool/credentials/status")

        assert resp.status_code == 404
        assert resp.json() == {"detail": "Unknown tool."}

    def test_storage_failure_returns_fixed_500_without_exception_text(
        self, cred_home, monkeypatch
    ):
        import ultron.core.credentials as credentials_module

        def _explode(*_args, **_kwargs):
            raise RuntimeError(f"disk exploded while writing {SECRET}")

        monkeypatch.setattr(credentials_module, "save_credential", _explode)
        client = TestClient(_app(policy=_allow_server_admin()))

        resp = client.post(
            "/v1/tools/web_search/credentials",
            json={"TAVILY_API_KEY": SECRET},
        )

        assert resp.status_code == 500
        assert resp.json() == {"detail": "Request failed."}
        assert SECRET not in resp.text
        assert "disk exploded" not in resp.text


class TestSendBlueErrorRedaction:
    def test_upstream_error_body_is_not_echoed(self):
        upstream = MagicMock()
        upstream.status_code = 500
        upstream.text = f"upstream said key {SECRET} is invalid"
        client = TestClient(_app(policy=_allow_server_admin()))
        with patch("httpx.AsyncClient") as mock_client_cls:
            instance = mock_client_cls.return_value.__aenter__.return_value
            instance.get = AsyncMock(return_value=upstream)

            resp = client.post(
                "/v1/channels/sendblue/verify",
                json={"api_key_id": "key-id", "api_secret_key": SECRET},
            )

        assert resp.status_code == 502
        assert resp.json() == {"detail": "SendBlue request failed."}
        assert SECRET not in resp.text
        assert "upstream said" not in resp.text

    def test_transport_exception_is_not_echoed(self):
        client = TestClient(_app(policy=_allow_server_admin()))
        with patch("httpx.AsyncClient") as mock_client_cls:
            instance = mock_client_cls.return_value.__aenter__.return_value
            instance.get = AsyncMock(
                side_effect=OSError(f"connect failed with header {SECRET}")
            )

            resp = client.post(
                "/v1/channels/sendblue/verify",
                json={"api_key_id": "key-id", "api_secret_key": SECRET},
            )

        assert resp.status_code == 502
        assert resp.json() == {
            "detail": "Could not reach SendBlue. Check your network and try again."
        }
        assert SECRET not in resp.text
        assert "connect failed" not in resp.text

    def test_successful_verify_returns_numbers_only(self):
        upstream = MagicMock()
        upstream.status_code = 200
        upstream.json.return_value = {
            "secret_account_field": SECRET,
            "lines": ["+15551234567"],
        }
        client = TestClient(_app(policy=_allow_server_admin()))
        with patch("httpx.AsyncClient") as mock_client_cls:
            instance = mock_client_cls.return_value.__aenter__.return_value
            instance.get = AsyncMock(return_value=upstream)

            resp = client.post(
                "/v1/channels/sendblue/verify",
                json={"api_key_id": "key-id", "api_secret_key": SECRET},
            )

        assert resp.status_code == 200
        assert resp.json() == {"valid": True, "numbers": ["+15551234567"]}
        assert SECRET not in resp.text
        assert "raw" not in resp.json()

    @pytest.mark.parametrize(
        "path,payload,expected",
        [
            (
                "/v1/channels/sendblue/register-webhook",
                {"api_key_id": "k", "api_secret_key": "s"},
                "webhook_url is required",
            ),
            (
                "/v1/channels/sendblue/test",
                {"api_key_id": "k", "api_secret_key": "s"},
                "to_number is required",
            ),
            (
                "/v1/channels/sendblue/verify",
                {"api_key_id": "k"},
                "api_key_id and api_secret_key are required",
            ),
        ],
    )
    def test_missing_fields_keep_fixed_400(self, path, payload, expected):
        client = TestClient(_app(policy=_allow_server_admin()))
        resp = client.post(path, json=payload)
        assert resp.status_code == 400
        assert resp.json() == {"detail": expected}

    def test_register_webhook_failure_is_fixed_502(self):
        client = TestClient(_app(policy=_allow_server_admin()))
        with patch("httpx.AsyncClient") as mock_client_cls:
            instance = mock_client_cls.return_value.__aenter__.return_value
            instance.post = AsyncMock(
                side_effect=RuntimeError(f"webhook exploded {SECRET}")
            )
            resp = client.post(
                "/v1/channels/sendblue/register-webhook",
                json={
                    "api_key_id": "k",
                    "api_secret_key": "s",
                    "webhook_url": "https://example.com/hook",
                },
            )

        assert resp.status_code == 502
        assert resp.json() == {
            "detail": "Could not register the SendBlue webhook. Try again."
        }
        assert SECRET not in resp.text
