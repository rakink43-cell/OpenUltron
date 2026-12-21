"""TaskFlore inference-only runtime: end-to-end boundary tests."""

from __future__ import annotations

import asyncio
import logging
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from ultron.core.config import UltronConfig  # noqa: E402
from ultron.engine._base import EngineConnectionError, EngineTimeoutError  # noqa: E402
from ultron.engine.cloud import CloudEngine  # noqa: E402
from ultron.server.app import create_app  # noqa: E402
from ultron.server.taskflore_policy import (  # noqa: E402
    MAX_REQUEST_BYTES,
    MAX_RESPONSE_BYTES,
    resolve_max_inference_seconds,
    resolve_taskflore_provider,
)

API_KEY = "t" * 40
AUTH = {"Authorization": f"Bearer {API_KEY}"}
MODEL = "gpt-4o-mini"


def _runtime_config() -> UltronConfig:
    config = UltronConfig()
    config.analytics.enabled = False
    config.traces.enabled = False
    config.security.enabled = False
    return config


def _app(engine=None, *, max_seconds: float | None = 5.0, model: str = MODEL):
    if engine is None:
        engine = SimpleNamespace(engine_id="cloud")
    return create_app(
        engine,
        model,
        config=_runtime_config(),
        engine_name="cloud",
        api_key=API_KEY,
        taskflore_mode=True,
        taskflore_model=model,
        taskflore_max_inference_seconds=max_seconds,
    )


def _payload(**overrides):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "hello"}],
    }
    body.update(overrides)
    return body


class _EchoEngine:
    engine_id = "cloud"

    def __init__(self, result=None):
        self.calls = []
        self._result = result or {
            "content": "hi",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "finish_reason": "stop",
        }

    def generate(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return dict(self._result)


class TestConfigurationFailures:
    def test_short_api_key_rejected(self):
        with pytest.raises(ValueError, match="32 characters"):
            create_app(
                SimpleNamespace(engine_id="cloud"),
                MODEL,
                config=_runtime_config(),
                engine_name="cloud",
                api_key="short",
                taskflore_mode=True,
                taskflore_model=MODEL,
            )

    @pytest.mark.parametrize(
        "model",
        ["llama3", "qwen3.5:9b", "gpt-oss:20b", "local/model", "gpt-oss"],
    )
    def test_model_without_cloud_provider_rejected(self, model):
        with pytest.raises(ValueError, match="explicit cloud model|recognized cloud"):
            create_app(
                SimpleNamespace(engine_id="cloud"),
                model,
                config=_runtime_config(),
                engine_name="cloud",
                api_key=API_KEY,
                taskflore_mode=True,
                taskflore_model=model,
            )

    def test_empty_model_rejected(self):
        with pytest.raises(ValueError, match="explicit cloud model|recognized cloud"):
            create_app(
                SimpleNamespace(engine_id="cloud"),
                "",
                config=_runtime_config(),
                engine_name="cloud",
                api_key=API_KEY,
                taskflore_mode=True,
                taskflore_model="",
            )

    def test_model_mismatch_rejected(self):
        with pytest.raises(ValueError, match="explicit cloud model"):
            create_app(
                SimpleNamespace(engine_id="cloud"),
                MODEL,
                config=_runtime_config(),
                engine_name="cloud",
                api_key=API_KEY,
                taskflore_mode=True,
                taskflore_model="gpt-4o",
            )

    def test_invalid_deadline_rejected(self):
        for value in (0, -1, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="positive"):
                create_app(
                    SimpleNamespace(engine_id="cloud"),
                    MODEL,
                    config=_runtime_config(),
                    engine_name="cloud",
                    api_key=API_KEY,
                    taskflore_mode=True,
                    taskflore_model=MODEL,
                    taskflore_max_inference_seconds=value,
                )

    def test_deadline_env_parsing(self, monkeypatch):
        monkeypatch.delenv("TASKFLORE_MAX_INFERENCE_SECONDS", raising=False)
        assert resolve_max_inference_seconds() == 60.0
        monkeypatch.setenv("TASKFLORE_MAX_INFERENCE_SECONDS", "12.5")
        assert resolve_max_inference_seconds() == 12.5
        monkeypatch.setenv("TASKFLORE_MAX_INFERENCE_SECONDS", "nope")
        with pytest.raises(ValueError, match="positive number"):
            resolve_max_inference_seconds()

    @pytest.mark.parametrize(
        "model,provider",
        [
            ("gpt-4o-mini", "openai"),
            ("claude-sonnet-4-6", "anthropic"),
            ("gemini-2.5-flash", "google"),
            ("openrouter/auto", "openrouter"),
            ("atlascloud/openai/gpt-4.1-mini", "atlascloud"),
            ("codex/gpt-4o", "codex"),
            ("MiniMax-M3", "minimax"),
            ("deepseek-v4-flash", "deepseek"),
            ("llama3", None),
            # These prefixes are case-sensitive in CloudEngine's dispatch.
            ("OPENROUTER/auto", None),
            ("ATLASCLOUD/openai/gpt-4.1-mini", None),
            ("CODEX/gpt-4o", None),
        ],
    )
    def test_provider_resolution(self, model, provider):
        assert resolve_taskflore_provider(model) == provider


class TestInferenceOnlySurface:
    def test_only_inference_routes_are_registered(self):
        app = _app(_EchoEngine())
        paths = {route.path for route in app.routes if hasattr(route, "path")}
        assert paths == {"/v1/chat/completions", "/v1/models", "/health"}
        assert not any(
            type(route).__name__ == "APIWebSocketRoute" for route in app.routes
        )

    @pytest.mark.parametrize(
        "path",
        [
            "/docs",
            "/redoc",
            "/openapi.json",
            "/docs/oauth2-redirect",
            "/metrics",
            "/dashboard",
            "/v1/agents/events",
            "/v1/cloud/reload",
            "/v1/info",
            "/v1/channels",
            "/v1/security/scan",
            "/api/agents",
            "/v1/models/pull",
            "/v1/employees",
            "/v1/employees/roles",
            "/v1/tools/web_search/credentials",
        ],
    )
    def test_non_inference_routes_unreachable(self, path):
        client = TestClient(_app(_EchoEngine()), raise_server_exceptions=False)
        assert client.get(path, headers=AUTH).status_code == 404
        assert client.post(path, headers=AUTH).status_code == 404

    @pytest.mark.parametrize(
        "path", ["/docs", "/openapi.json", "/v1/info", "/api/agents"]
    )
    def test_unknown_routes_are_401_for_unauthenticated_callers(self, path):
        """Auth runs before route matching, so probing cannot map routes."""
        client = TestClient(_app(_EchoEngine()), raise_server_exceptions=False)
        assert client.get(path).status_code == 401

    def test_no_cors_headers_or_preflight_handling(self):
        client = TestClient(_app(_EchoEngine()), raise_server_exceptions=False)
        preflight = client.options(
            "/v1/chat/completions",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        # Unauthenticated preflights are refused like every other request.
        assert preflight.status_code == 401
        assert "access-control-allow-origin" not in preflight.headers
        authenticated_preflight = client.options(
            "/v1/chat/completions",
            headers={
                **AUTH,
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert authenticated_preflight.status_code == 405
        assert "access-control-allow-origin" not in authenticated_preflight.headers
        actual = client.post(
            "/v1/chat/completions",
            json=_payload(),
            headers={**AUTH, "Origin": "https://evil.example"},
        )
        assert actual.status_code == 200
        assert "access-control-allow-origin" not in actual.headers

    def test_security_headers_present_on_every_response(self):
        client = TestClient(_app(_EchoEngine()), raise_server_exceptions=False)
        responses = [
            client.get("/health"),
            client.get("/v1/models"),
            client.post("/v1/chat/completions", json=_payload(), headers=AUTH),
            client.get("/v1/models"),
            client.post(
                "/v1/chat/completions",
                content=b"x" * 1_048_577,
                headers={**AUTH, "Content-Type": "application/json"},
            ),
            client.get("/docs", headers=AUTH),
        ]
        statuses = [response.status_code for response in responses]
        assert statuses == [200, 401, 200, 401, 413, 404]
        assert "access-control-allow-origin" not in responses[2].headers
        for response in responses:
            assert response.headers["cache-control"] == "no-store"
            assert response.headers["x-content-type-options"] == "nosniff"
            assert response.headers["referrer-policy"] == "no-referrer"

    def test_websocket_chat_stream_absent(self):
        client = TestClient(_app(_EchoEngine()))
        with pytest.raises(Exception):
            with client.websocket_connect("/v1/chat/stream", headers=AUTH) as websocket:
                websocket.receive_text()

    def test_trailing_slash_is_not_redirected(self):
        client = TestClient(_app(_EchoEngine()), follow_redirects=False)
        response = client.post("/v1/chat/completions/", json=_payload(), headers=AUTH)
        assert response.status_code == 404


class TestAuthenticationAndResponses:
    def test_health_needs_no_auth_and_leaks_nothing(self):
        client = TestClient(_app(_EchoEngine()))
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    @pytest.mark.parametrize("path", ["/v1/models", "/v1/chat/completions"])
    def test_missing_and_wrong_keys_rejected(self, path):
        client = TestClient(_app(_EchoEngine()))
        method = client.get if path == "/v1/models" else client.post
        kwargs = {} if path == "/v1/models" else {"json": _payload()}
        assert method(path, **kwargs).status_code == 401
        wrong = method(path, headers={"Authorization": "Bearer wrong"}, **kwargs)
        assert wrong.status_code == 401
        basic = method(path, headers={"Authorization": "Basic abc"}, **kwargs)
        assert basic.status_code == 401
        for response in (wrong, basic):
            assert response.json() == {"detail": "Invalid API key"}

    def test_models_lists_only_the_allowlisted_model(self):
        client = TestClient(_app(_EchoEngine()))
        response = client.get("/v1/models", headers=AUTH)
        assert response.status_code == 200
        assert [item["id"] for item in response.json()["data"]] == [MODEL]

    def test_successful_completion_uses_callers_messages_verbatim(self):
        engine = _EchoEngine()
        client = TestClient(_app(engine))
        response = client.post(
            "/v1/chat/completions",
            json=_payload(),
            headers=AUTH,
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["message"]["content"] == "hi"
        messages, kwargs = engine.calls[0]
        assert [m.role.value for m in messages] == ["user"]
        assert messages[0].content == "hello"
        assert kwargs == {"model": MODEL, "temperature": 0.7, "max_tokens": 1024}

    def test_no_identity_or_memory_injection(self):
        engine = _EchoEngine()
        app = _app(engine)
        app.state.memory_service = MagicMock()
        app.state.memory_backend = MagicMock()
        app.state.bus = MagicMock()
        client = TestClient(app)
        response = client.post(
            "/v1/chat/completions",
            json=_payload(),
            headers=AUTH,
        )
        assert response.status_code == 200
        messages, _ = engine.calls[0]
        assert [m.role.value for m in messages] == ["user"]
        app.state.memory_service.submit.assert_not_called()
        app.state.memory_service.list_facts.assert_not_called()
        app.state.bus.publish.assert_not_called()

    @pytest.mark.parametrize(
        "overrides,detail",
        [
            ({"model": "other-model"}, "allowlisted"),
            ({"stream": True}, "Streaming"),
            (
                {
                    "tools": [
                        {
                            "type": "function",
                            "function": {"name": "x", "parameters": {"type": "object"}},
                        }
                    ]
                },
                "Tool calling",
            ),
            ({"messages": []}, "At least one message"),
        ],
    )
    def test_request_shape_violations_rejected(self, overrides, detail):
        client = TestClient(_app(_EchoEngine()))
        response = client.post(
            "/v1/chat/completions", json=_payload(**overrides), headers=AUTH
        )
        assert response.status_code == 400
        assert detail.lower() in response.json()["detail"].lower()

    def test_output_tokens_clamped_to_4096(self):
        engine = _EchoEngine()
        client = TestClient(_app(engine))
        response = client.post(
            "/v1/chat/completions",
            json=_payload(max_tokens=100_000),
            headers=AUTH,
        )
        assert response.status_code == 200
        assert engine.calls[0][1]["max_tokens"] == 4096

    def test_request_body_compression_header_is_irrelevant_for_size_limit(self):
        client = TestClient(_app(_EchoEngine()))
        response = client.post(
            "/v1/chat/completions",
            content=b"x" * 1_048_577,
            headers={**AUTH, "Content-Type": "application/json"},
        )
        assert response.status_code == 413

    def test_chunked_request_body_limit_enforced(self):
        client = TestClient(_app(_EchoEngine()))

        def body():
            for _ in range(20):
                yield b"x" * 100_000

        response = client.post(
            "/v1/chat/completions",
            content=body(),
            headers={**AUTH, "Content-Type": "application/json"},
        )
        assert response.status_code == 413

    def test_oversized_response_rejected_before_send(self):
        engine = _EchoEngine(
            {
                "content": "x" * (MAX_RESPONSE_BYTES + 1),
                "usage": {},
                "finish_reason": "stop",
            }
        )
        client = TestClient(_app(engine))
        response = client.post("/v1/chat/completions", json=_payload(), headers=AUTH)
        assert response.status_code == 502
        assert "size limit" in response.json()["detail"].lower()

    def test_oversized_authenticated_request_consumes_rate_limit_slot(
        self, monkeypatch
    ):
        from ultron.server.app import _TaskFloreRequestGuard

        monkeypatch.setattr(_TaskFloreRequestGuard, "_MAX_REQUESTS_PER_MINUTE", 1)
        client = TestClient(_app(_EchoEngine()))
        oversized = client.post(
            "/v1/chat/completions",
            content=b"x" * (MAX_REQUEST_BYTES + 1),
            headers={**AUTH, "Content-Type": "application/json"},
        )
        assert oversized.status_code == 413

        # Rate limiting runs before body buffering to protect the body reader;
        # the authenticated oversized POST has already consumed its slot.
        limited = client.post("/v1/chat/completions", json=_payload(), headers=AUTH)
        assert limited.status_code == 429
        assert limited.headers["retry-after"] == "60"

    def test_rate_limit_is_per_client(self, monkeypatch):
        from ultron.server.app import _TaskFloreRequestGuard

        monkeypatch.setattr(_TaskFloreRequestGuard, "_MAX_REQUESTS_PER_MINUTE", 2)
        client = TestClient(_app(_EchoEngine()))
        bad = {"model": "nope", "messages": [{"role": "user", "content": "hi"}]}
        assert (
            client.post("/v1/chat/completions", json=bad, headers=AUTH).status_code
            == 400
        )
        assert (
            client.post("/v1/chat/completions", json=bad, headers=AUTH).status_code
            == 400
        )
        limited = client.post("/v1/chat/completions", json=bad, headers=AUTH)
        assert limited.status_code == 429
        assert limited.headers["retry-after"] == "60"
        # Rate limiting is scoped to the inference route only.
        assert client.get("/v1/models", headers=AUTH).status_code == 200


class TestDeadlineAndErrorHygiene:
    def test_slow_engine_returns_504_without_leaking_provider_text(self, caplog):
        """Deadline expires while the engine is still running.

        Uses the in-process ASGI transport so the response time is observable
        (TestClient joins the worker thread on portal shutdown before
        returning, which would mask the deadline).
        """
        import httpx

        class _SlowEngine:
            engine_id = "cloud"

            def generate(self, messages, **kwargs):
                time.sleep(0.6)
                return {"content": "late-secret", "usage": {}, "finish_reason": "stop"}

        app = _app(_SlowEngine(), max_seconds=0.05)

        elapsed_box: list[float] = []
        inflight_count_box: list[int] = []

        async def call():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(
                transport=transport, base_url="http://127.0.0.1"
            ) as client:
                started = time.monotonic()
                result = await client.post(
                    "/v1/chat/completions", json=_payload(), headers=AUTH
                )
                # Measure before loop shutdown, which joins worker threads.
                elapsed_box.append(time.monotonic() - started)
                inflight_count_box.append(len(app.state._taskflore_inflight))
                return result

        with caplog.at_level(logging.WARNING, logger="ultron.server"):
            response = asyncio.run(call())
        elapsed = elapsed_box[0]
        assert response.status_code == 504
        assert response.json() == {"detail": "Inference deadline exceeded"}
        assert elapsed < 0.4
        # The response has returned, but the synchronous worker is still
        # running; its task must remain strongly referenced until it unwinds.
        assert inflight_count_box == [1]
        assert "late-secret" not in response.text
        assert "sk-" not in caplog.text
        assert "late-secret" not in caplog.text
        # The abandoned worker is tracked until it finishes, never leaked.
        time.sleep(0.7)
        assert not app.state._taskflore_inflight

    def test_provider_timeout_maps_to_504(self):
        class _TimeoutEngine:
            engine_id = "cloud"

            def generate(self, messages, **kwargs):
                raise EngineTimeoutError(
                    "Provider call exceeded the inference deadline: secret-detail"
                )

        client = TestClient(_app(_TimeoutEngine()))
        response = client.post("/v1/chat/completions", json=_payload(), headers=AUTH)
        assert response.status_code == 504
        assert "secret-detail" not in response.text

    def test_provider_sdk_timeout_class_maps_to_504(self):
        class _SdkTimeout(Exception):
            pass

        _SdkTimeout.__name__ = "APITimeoutError"

        class _TimeoutEngine:
            engine_id = "cloud"

            def generate(self, messages, **kwargs):
                raise _SdkTimeout("upstream timed out at provider")

        client = TestClient(_app(_TimeoutEngine()))
        response = client.post("/v1/chat/completions", json=_payload(), headers=AUTH)
        assert response.status_code == 504
        assert "provider" not in response.json()["detail"]

    def test_provider_failure_returns_opaque_502(self):
        class _FailingEngine:
            engine_id = "cloud"

            def generate(self, messages, **kwargs):
                raise EngineConnectionError(
                    "Bearer sk-live-secret rejected for prompt: confidential task text"
                )

        client = TestClient(_app(_FailingEngine()))
        response = client.post("/v1/chat/completions", json=_payload(), headers=AUTH)
        assert response.status_code == 502
        assert response.json() == {"detail": "Inference provider request failed"}
        assert "sk-live-secret" not in response.text
        assert "confidential" not in response.text

    def test_missing_deadline_configuration_fails_closed(self):
        app = _app(_EchoEngine())
        app.state.taskflore_max_inference_seconds = None
        client = TestClient(app)
        response = client.post("/v1/chat/completions", json=_payload(), headers=AUTH)
        assert response.status_code == 503

    def test_deadline_propagates_to_real_cloud_engine(self, monkeypatch):
        """Real CloudEngine receives the deadline via context var and maps it."""
        for var in (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "OPENROUTER_API_KEY",
            "ATLASCLOUD_API_KEY",
            "MINIMAX_API_KEY",
            "DEEPSEEK_API_KEY",
            "OPENAI_CODEX_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)

        captured = {}

        class _DeadlineAwareClient:
            """Mimics an SDK client object that observes the active deadline."""

            def __init__(self):
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            def _create(self, **kwargs):
                from ultron.engine.deadline import remaining_seconds

                captured["remaining"] = remaining_seconds()
                raise EngineTimeoutError("deadline hit")

        engine = CloudEngine()
        engine._openai_client = _DeadlineAwareClient()
        client = TestClient(_app(engine, max_seconds=2.0))
        response = client.post("/v1/chat/completions", json=_payload(), headers=AUTH)
        assert response.status_code == 504
        assert 0 < captured["remaining"] <= 2.0


class TestMockedCloudProviderEndToEnd:
    """Real CloudEngine + real provider SDK + in-memory HTTP transport."""

    @staticmethod
    def _openai_client(handler):
        openai = pytest.importorskip("openai")
        httpx = pytest.importorskip("httpx")
        return openai.OpenAI(
            api_key="test-key",
            base_url="http://test/v1",
            http_client=openai.DefaultHttpxClient(
                transport=httpx.MockTransport(handler)
            ),
        )

    @staticmethod
    def _openai_body(content: str) -> dict:
        return {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1,
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
            },
        }

    def test_completion_through_real_cloud_engine(self, monkeypatch):
        httpx = pytest.importorskip("httpx")
        for var in (
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "OPENROUTER_API_KEY",
            "ATLASCLOUD_API_KEY",
            "MINIMAX_API_KEY",
            "DEEPSEEK_API_KEY",
            "OPENAI_CODEX_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)

        captured = {}

        def handler(request):
            captured["url"] = str(request.url)
            captured["timeout"] = request.extensions.get("timeout")
            captured["auth"] = request.headers.get("authorization")
            import json as _json

            sent = _json.loads(request.content)
            captured["model"] = sent["model"]
            captured["messages"] = sent["messages"]
            return httpx.Response(200, json=self._openai_body("provider says hi"))

        client = self._openai_client(handler)
        engine = CloudEngine()
        engine._openai_client = client
        try:
            app = create_app(
                engine,
                MODEL,
                config=_runtime_config(),
                engine_name="cloud",
                api_key=API_KEY,
                taskflore_mode=True,
                taskflore_model=MODEL,
                taskflore_max_inference_seconds=5.0,
            )
            response = TestClient(app).post(
                "/v1/chat/completions", json=_payload(), headers=AUTH
            )
        finally:
            client.close()

        assert response.status_code == 200
        body = response.json()
        assert body["choices"][0]["message"]["content"] == "provider says hi"
        assert body["model"] == MODEL
        assert captured["url"] == "http://test/v1/chat/completions"
        assert captured["model"] == MODEL
        assert captured["messages"] == [{"role": "user", "content": "hello"}]
        assert captured["auth"] == "Bearer test-key"
        # The upstream call carries the remaining deadline budget as timeout.
        assert 0 < captured["timeout"]["read"] <= 5.0

    def test_slow_provider_returns_504_and_sends_bounded_timeout(self):
        httpx = pytest.importorskip("httpx")
        seen = {}

        def handler(request):
            seen["timeout"] = request.extensions.get("timeout")
            time.sleep(0.5)
            return httpx.Response(200, json=self._openai_body("late answer"))

        client = self._openai_client(handler)
        engine = CloudEngine()
        engine._openai_client = client
        app = create_app(
            engine,
            MODEL,
            config=_runtime_config(),
            engine_name="cloud",
            api_key=API_KEY,
            taskflore_mode=True,
            taskflore_model=MODEL,
            taskflore_max_inference_seconds=0.1,
        )
        try:
            response = TestClient(app).post(
                "/v1/chat/completions", json=_payload(), headers=AUTH
            )
        finally:
            time.sleep(0.6)
            client.close()

        assert response.status_code == 504
        assert response.json() == {"detail": "Inference deadline exceeded"}
        assert "late answer" not in response.text
        # Upstream HTTP request was issued with a timeout no larger than the
        # server-side deadline, so the transport closes the connection at the
        # same moment the server stops waiting.
        assert 0 < seen["timeout"]["read"] <= 0.1

    def test_provider_failure_never_reaches_cloud_router_streams(self):
        """No direct cloud_router / local streaming fallback exists in mode."""
        from unittest.mock import patch as _patch

        class _FailingEngine:
            engine_id = "cloud"

            def generate(self, messages, **kwargs):
                raise EngineConnectionError("upstream down")

        app = _app(_FailingEngine())
        import ultron.server.cloud_router as cloud_router_mod

        assert not hasattr(cloud_router_mod, "stream_local")
        with _patch(
            "ultron.server.cloud_router.stream_cloud",
            side_effect=AssertionError("cloud_router used"),
        ):
            response = TestClient(app).post(
                "/v1/chat/completions", json=_payload(), headers=AUTH
            )
        assert response.status_code == 502


class TestDeadlineContextVariable:
    def test_no_deadline_is_a_noop(self):
        from ultron.engine.deadline import (
            bounded_timeout,
            inference_deadline,
            remaining_seconds,
        )

        assert remaining_seconds() is None
        assert bounded_timeout(120.0) == 120.0
        with inference_deadline(None):
            assert remaining_seconds() is None

    def test_deadline_bounds_timeout(self):
        from ultron.engine.deadline import (
            bounded_timeout,
            inference_deadline,
            remaining_seconds,
        )

        with inference_deadline(0.5):
            assert 0 < remaining_seconds() <= 0.5
            assert bounded_timeout(120.0) <= 0.5
            assert bounded_timeout(0.01) == 0.01
        assert remaining_seconds() is None

    def test_non_positive_deadline_rejected(self):
        from ultron.engine.deadline import inference_deadline

        for value in (0, -5, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="positive"):
                with inference_deadline(value):
                    pass

    def test_context_isolation_between_tasks(self):
        from ultron.engine.deadline import inference_deadline, remaining_seconds

        async def bounded():
            with inference_deadline(10.0):
                await asyncio.sleep(0.01)
                return remaining_seconds()

        async def unbounded():
            await asyncio.sleep(0.01)
            return remaining_seconds()

        async def run():
            bounded_result, unbounded_result = await asyncio.gather(
                bounded(), unbounded()
            )
            return bounded_result, unbounded_result

        bounded_result, unbounded_result = asyncio.run(run())
        assert bounded_result is not None and bounded_result > 5.0
        assert unbounded_result is None


class TestProviderErrorContract:
    """HTTP-status contract for real provider SDK failures over MockTransport.

    Each case drives the real ``CloudEngine`` and a real provider SDK client
    over an in-memory transport: the server must return 401/413/429/502/504
    for the corresponding upstream outcome, always with a fixed detail body
    and never any provider text.
    """

    @staticmethod
    def _client(handler):
        openai = pytest.importorskip("openai")
        httpx = pytest.importorskip("httpx")
        return openai.OpenAI(
            api_key="test-key",
            base_url="http://test/v1",
            max_retries=0,
            http_client=openai.DefaultHttpxClient(
                transport=httpx.MockTransport(handler)
            ),
        )

    def _app(self, client):
        engine = CloudEngine()
        engine._openai_client = client
        return create_app(
            engine,
            MODEL,
            config=_runtime_config(),
            engine_name="cloud",
            api_key=API_KEY,
            taskflore_mode=True,
            taskflore_model=MODEL,
            taskflore_max_inference_seconds=5.0,
        )

    def _post(self, client):
        try:
            app = self._app(client)
            return TestClient(app).post(
                "/v1/chat/completions", json=_payload(), headers=AUTH
            )
        finally:
            client.close()

    def test_upstream_401_maps_to_502_with_fixed_detail(self):
        httpx = pytest.importorskip("httpx")

        def handler(request):
            return httpx.Response(
                401,
                json={
                    "error": {
                        "message": "Incorrect API key provided: sk-leak-123",
                        "type": "invalid_request_error",
                    }
                },
            )

        response = self._post(self._client(handler))
        assert response.status_code == 502
        assert response.json() == {"detail": "Inference provider request failed"}
        assert "sk-leak-123" not in response.text
        assert "Incorrect API key" not in response.text

    def test_upstream_413_maps_to_502_with_fixed_detail(self):
        httpx = pytest.importorskip("httpx")

        def handler(request):
            return httpx.Response(
                413,
                json={"error": {"message": "request too large for prompt text"}},
            )

        response = self._post(self._client(handler))
        assert response.status_code == 502
        assert response.json() == {"detail": "Inference provider request failed"}
        assert "request too large" not in response.text

    def test_upstream_429_maps_to_502_with_fixed_detail(self):
        httpx = pytest.importorskip("httpx")

        def handler(request):
            return httpx.Response(
                429,
                headers={"retry-after": "7"},
                json={"error": {"message": "Rate limit reached for org-secret"}},
            )

        response = self._post(self._client(handler))
        assert response.status_code == 502
        assert response.json() == {"detail": "Inference provider request failed"}
        assert "org-secret" not in response.text
        assert "Rate limit" not in response.text

    def test_upstream_500_maps_to_502_with_fixed_detail(self):
        httpx = pytest.importorskip("httpx")

        def handler(request):
            return httpx.Response(
                500, json={"error": {"message": "internal upstream stack trace"}}
            )

        response = self._post(self._client(handler))
        assert response.status_code == 502
        assert response.json() == {"detail": "Inference provider request failed"}
        assert "stack trace" not in response.text

    def test_upstream_timeout_maps_to_504_and_bounded_timeout(self):
        httpx = pytest.importorskip("httpx")
        seen = {}

        def handler(request):
            seen["timeout"] = request.extensions.get("timeout")
            raise httpx.ReadTimeout("timed out reading from provider", request=request)

        response = self._post(self._client(handler))
        assert response.status_code == 504
        assert response.json() == {"detail": "Inference deadline exceeded"}
        assert "timed out reading" not in response.text
        assert 0 < seen["timeout"]["read"] <= 5.0

    def test_upstream_stream_error_chunk_never_echoes_provider_text(self, monkeypatch):
        """The non-TaskFlore stream path uses the same fixed error chunk."""
        import ultron.server.cloud_router as cloud_router_mod

        engine = CloudEngine()

        async def _failing_stream(model, messages, temperature, max_tokens, **kw):
            yield "partial "
            raise ValueError("provider leak sk-secret-123")

        monkeypatch.setattr(cloud_router_mod, "_stream_openai", _failing_stream)
        app = create_app(engine, MODEL, config=_runtime_config())
        response = TestClient(app).post(
            "/v1/chat/completions",
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )
        assert response.status_code == 200
        assert "partial" in response.text
        assert "Error during generation." in response.text
        assert "sk-secret-123" not in response.text
        assert "[DONE]" in response.text
