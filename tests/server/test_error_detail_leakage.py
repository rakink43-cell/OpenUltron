"""Error-detail hygiene: internal exception text must never reach a client.

These tests exercise the non-TaskFlore server surface (reload endpoint,
streaming error chunks, REST error payloads). TaskFlore's own boundary is
covered by ``test_taskflore_runtime.py``.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from ultron.server.app import create_app  # noqa: E402

SECRET = "sk-live-LEAKME-0123456789abcdef"


def _engine():
    engine = MagicMock()
    engine.engine_id = "mock"
    engine.health.return_value = True
    engine.list_models.return_value = ["test-model"]
    return engine


def _config():
    from ultron.core.config import UltronConfig

    cfg = UltronConfig()
    cfg.analytics.enabled = False
    cfg.traces.enabled = False
    return cfg


class TestReloadEndpointHygiene:
    def test_reload_failure_does_not_echo_exception_text(self, monkeypatch):
        """A CloudEngine construction failure returns a fixed sentence."""
        import ultron.engine.cloud as cloud_mod

        class _ExplodingEngine:
            def __init__(self):
                raise RuntimeError(
                    f"boom {SECRET} at https://api.example/?key={SECRET}"
                )

        monkeypatch.setattr(cloud_mod, "CloudEngine", _ExplodingEngine)
        app = create_app(_engine(), "test-model", config=_config())
        response = TestClient(app).post("/v1/cloud/reload", json={"keys": {}})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "error"
        assert body["message"] == (
            "Cloud engine could not start. Check API keys and logs."
        )
        assert SECRET not in response.text


class TestStreamingChunkHygiene:
    def test_direct_stream_error_chunk_is_fixed_text(self):
        engine = _engine()

        async def failing_stream(messages, *, model, **kw):
            yield "partial"
            raise RuntimeError(f"provider said {SECRET}")

        engine.stream = failing_stream
        app = create_app(engine, "test-model", config=_config())
        resp = TestClient(app).post(
            "/v1/chat/completions",
            json={
                "model": "bad-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )
        assert resp.status_code == 200
        assert "partial" in resp.text
        assert "Error during generation." in resp.text
        assert SECRET not in resp.text
        assert "[DONE]" in resp.text


class TestRestErrorPayloadHygiene:
    def test_memory_store_failure_does_not_echo_exception(self, monkeypatch):
        """A backend failure returns the fixed sentence, not exception text."""
        import ultron.server.api_routes as api_routes

        class _BrokenBackend:
            def store(self, *_args, **_kwargs):
                raise RuntimeError(
                    f"exploded with {SECRET} and /home/someone/.ssh/id_rsa"
                )

        app = create_app(_engine(), "test-model", config=_config())
        monkeypatch.setattr(
            api_routes, "_get_memory_backend", lambda _request: _BrokenBackend()
        )
        response = TestClient(app).post("/v1/memory/store", json={"content": "hello"})
        assert response.status_code == 500
        assert response.json()["detail"] == "Request failed."
        assert SECRET not in response.text
        assert "id_rsa" not in response.text

    def test_trace_listing_failure_does_not_echo_exception(self):
        app = create_app(_engine(), "test-model", config=_config())

        class _BrokenTraceStore:
            def list_traces(self, **_kwargs):
                raise RuntimeError(f"exploded with {SECRET}")

        app.state.trace_store = _BrokenTraceStore()
        response = TestClient(app).get("/v1/traces")
        assert response.status_code == 200
        assert SECRET not in response.text
        assert response.json() == {"traces": [], "error": "Request failed."}
