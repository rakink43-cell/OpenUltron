"""Cloud engine inference deadline propagation and timeout classification."""

from __future__ import annotations

import json
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ultron.core.types import Message, Role
from ultron.engine._base import EngineTimeoutError
from ultron.engine.cloud import CloudEngine
from ultron.engine.deadline import inference_deadline, remaining_seconds


def _engine(**clients: object) -> CloudEngine:
    engine = CloudEngine.__new__(CloudEngine)
    engine._openai_client = clients.get("openai")
    engine._anthropic_client = clients.get("anthropic")
    engine._google_client = clients.get("google")
    engine._openrouter_client = clients.get("openrouter")
    engine._atlascloud_client = clients.get("atlascloud")
    engine._minimax_client = clients.get("minimax")
    engine._deepseek_client = clients.get("deepseek")
    engine._codex_client = clients.get("codex")
    engine._thought_sigs = {}
    return engine


def _messages() -> list[Message]:
    return [Message(role=Role.USER, content="hi")]


def _openai_response() -> SimpleNamespace:
    usage = SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2)
    choice = SimpleNamespace(
        message=SimpleNamespace(content="hello", tool_calls=None),
        finish_reason="stop",
    )
    return SimpleNamespace(choices=[choice], usage=usage, model="gpt-4o-mini")


class TestDeadlineClientOptions:
    def test_sdk_client_gets_remaining_timeout_and_no_retries(self):
        """A deadline-bounded copy carries the budget and disables retries."""
        openai = pytest.importorskip("openai")
        import httpx

        seen = {}

        def handler(request):
            seen["timeout"] = request.extensions["timeout"]["read"]
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "hello"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1,
                        "completion_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            )

        client = openai.OpenAI(
            api_key="test-key",
            base_url="http://test/v1",
            http_client=openai.DefaultHttpxClient(
                transport=httpx.MockTransport(handler)
            ),
        )
        try:
            engine = _engine(openai=client)
            with inference_deadline(4.0):
                result = engine.generate(_messages(), model="gpt-4o-mini")
            assert result["content"] == "hello"
            assert 0 < seen["timeout"] <= 4.0
        finally:
            client.close()

    def test_outer_retry_wrapper_is_bypassed_under_deadline(self):
        openai = pytest.importorskip("openai")
        import httpx

        calls = []

        def handler(request):
            calls.append(request)
            raise httpx.ConnectError("simulated offline provider", request=request)

        client = openai.OpenAI(
            api_key="test-key",
            base_url="http://test/v1",
            max_retries=0,
            http_client=openai.DefaultHttpxClient(
                transport=httpx.MockTransport(handler)
            ),
        )
        try:
            with inference_deadline(2.0):
                with pytest.raises(openai.APIConnectionError):
                    client.chat.completions.create(
                        model="gpt-4o-mini",
                        messages=[{"role": "user", "content": "hi"}],
                    )
            assert len(calls) == 1
        finally:
            client.close()

    def test_anthropic_deadline_bounded_copy_disables_retries(self):
        anthropic = pytest.importorskip("anthropic")

        client = anthropic.Anthropic(api_key="test-key", base_url="http://test")
        try:
            from ultron.engine.cloud import _deadline_client

            with inference_deadline(3.0):
                bounded = _deadline_client(client)
            assert bounded is not client
            assert bounded.max_retries == 0
            assert 0 < bounded.timeout <= 3.0
            # The original client is not mutated.
            assert client.max_retries != 0
        finally:
            client.close()

    def test_sdk_client_deadline_failure_fails_closed(self):
        class _BrokenOpenAIClient:
            __module__ = "openai._client"

            def with_options(self, **_kwargs):
                raise RuntimeError("cannot configure timeout")

        from ultron.engine.cloud import _deadline_client

        with inference_deadline(1.0):
            with pytest.raises(
                EngineTimeoutError, match="apply the inference deadline"
            ):
                _deadline_client(_BrokenOpenAIClient())

    def test_non_sdk_clients_are_returned_unchanged(self):
        from ultron.engine.cloud import _deadline_client

        fake = MagicMock()
        with inference_deadline(1.0):
            assert _deadline_client(fake) is fake
        assert _deadline_client(None) is None

    def test_no_deadline_leaves_client_unchanged(self):
        from ultron.engine.cloud import _deadline_client

        openai = pytest.importorskip("openai")
        client = openai.OpenAI(api_key="test-key", base_url="http://test/v1")
        try:
            assert _deadline_client(client) is client
        finally:
            client.close()

    def test_codex_generate_passes_bounded_timeout(self, monkeypatch):
        captured = {}

        def fake_post(url, **kwargs):
            captured["timeout"] = kwargs["timeout"]
            response = MagicMock()
            response.json.return_value = {
                "output_text": "ok",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
            return response

        monkeypatch.setattr("ultron.engine.cloud.httpx.post", fake_post)
        engine = _engine(codex={"token": "t", "url": "https://example.test/responses"})
        with inference_deadline(2.0):
            result = engine.generate(_messages(), model="codex/gpt-4o")
        assert result["content"] == "ok"
        assert 0 < captured["timeout"] <= 2.0

    def test_codex_generate_without_deadline_keeps_default_timeout(self, monkeypatch):
        captured = {}

        def fake_post(url, **kwargs):
            captured["timeout"] = kwargs["timeout"]
            response = MagicMock()
            response.json.return_value = {"output_text": "ok", "usage": {}}
            return response

        monkeypatch.setattr("ultron.engine.cloud.httpx.post", fake_post)
        engine = _engine(codex={"token": "t", "url": "https://example.test/responses"})
        engine.generate(_messages(), model="codex/gpt-4o")
        assert captured["timeout"] == 120.0


class TestGoogleHttpOptions:
    def test_google_config_receives_bounded_http_options(self, monkeypatch):
        from ultron.engine.cloud import _google_deadline_options

        captured = {}

        class _Config:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class _HttpOptions:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
                captured["options"] = self

        class _RetryOptions:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        types_module = ModuleType("google.genai.types")
        types_module.GenerateContentConfig = _Config
        types_module.HttpOptions = _HttpOptions
        types_module.HttpRetryOptions = _RetryOptions
        genai = ModuleType("google.genai")
        genai.types = types_module
        google = ModuleType("google")
        google.genai = genai
        monkeypatch.setitem(sys.modules, "google", google)
        monkeypatch.setitem(sys.modules, "google.genai", genai)
        monkeypatch.setitem(sys.modules, "google.genai.types", types_module)

        client = MagicMock()
        client.models.generate_content.return_value = SimpleNamespace(
            text="hello",
            candidates=[],
            usage_metadata=SimpleNamespace(
                prompt_token_count=1, candidates_token_count=1
            ),
        )
        engine = _engine(google=client)
        with inference_deadline(2.0):
            engine.generate(_messages(), model="gemini-2.5-flash")

        config = client.models.generate_content.call_args.kwargs["config"]
        options = config.http_options
        assert 0 < options.timeout <= 2000
        assert options.retry_options.attempts == 1

        with inference_deadline(0.5):
            bounded = _google_deadline_options(types_module)
        assert bounded.timeout <= 500
        # Without an active deadline no HttpOptions override is applied.
        assert _google_deadline_options(types_module) is None

    def test_google_deadline_option_failure_fails_closed(self):
        from ultron.engine.cloud import _google_deadline_options

        class _BrokenTypes:
            class HttpRetryOptions:
                def __init__(self, **_kwargs):
                    pass

            class HttpOptions:
                def __init__(self, **_kwargs):
                    raise RuntimeError("cannot configure timeout")

        with inference_deadline(1.0):
            with pytest.raises(EngineTimeoutError, match="Google client"):
                _google_deadline_options(_BrokenTypes())


class TestTimeoutClassification:
    def test_timeout_exception_becomes_engine_timeout_error(self):
        class _FakeTimeout(Exception):
            pass

        _FakeTimeout.__name__ = "APITimeoutError"

        client = MagicMock()
        client.chat.completions.create.side_effect = _FakeTimeout("timed out")
        engine = _engine(openai=client)
        with inference_deadline(1.0):
            with pytest.raises(EngineTimeoutError):
                engine.generate(_messages(), model="gpt-4o-mini")

    def test_timeout_without_deadline_is_not_reclassified(self):
        class _FakeTimeout(Exception):
            pass

        _FakeTimeout.__name__ = "APITimeoutError"

        client = MagicMock()
        client.chat.completions.create.side_effect = _FakeTimeout("timed out")
        engine = _engine(openai=client)
        with pytest.raises(_FakeTimeout):
            engine.generate(_messages(), model="gpt-4o-mini")

    def test_regular_provider_error_is_not_reclassified(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = RuntimeError("boom")
        engine = _engine(openai=client)
        with inference_deadline(1.0):
            with pytest.raises(RuntimeError):
                engine.generate(_messages(), model="gpt-4o-mini")

    def test_remaining_budget_shrinks_during_call(self):
        seen = []

        def slow_create(**_kwargs):
            seen.append(remaining_seconds())
            time.sleep(0.05)
            seen.append(remaining_seconds())
            return _openai_response()

        client = MagicMock()
        client.chat.completions.create.side_effect = slow_create
        engine = _engine(openai=client)
        with inference_deadline(0.5):
            engine.generate(_messages(), model="gpt-4o-mini")
        assert seen[1] is not None and seen[1] < seen[0]


class TestAsyncStreamDeadline:
    @pytest.mark.asyncio
    async def test_anthropic_stream_uses_bounded_client(self):
        anthropic = pytest.importorskip("anthropic")
        import httpx2

        seen = {}

        def handler(request):
            seen["timeout"] = request.extensions["timeout"]["read"]
            body = json.loads(request.content)
            assert body["stream"] is True
            events = [
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-4-6",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 1, "output_tokens": 0},
                    },
                },
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "hi"},
                },
                {"type": "content_block_stop", "index": 0},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 1},
                },
                {"type": "message_stop"},
            ]
            content = "".join(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
                for event in events
            )
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=content,
            )

        client = anthropic.Anthropic(
            api_key="test-key",
            base_url="http://test",
            http_client=anthropic.DefaultHttpxClient(
                transport=httpx2.MockTransport(handler)
            ),
        )
        try:
            engine = _engine(anthropic=client)
            with inference_deadline(5.0):
                chunks = [
                    chunk
                    async for chunk in engine._stream_anthropic(
                        _messages(),
                        model="claude-sonnet-4-6",
                        temperature=0.1,
                        max_tokens=16,
                    )
                ]
            assert "".join(chunks) == "hi"
            assert 0 < seen["timeout"] <= 5.0
        finally:
            client.close()
