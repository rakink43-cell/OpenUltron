"""Tests for ultron.connectors.embeddings (OpenAI-compatible embedder)."""

from __future__ import annotations

import numpy as np
import pytest
import requests

from ultron.connectors import embeddings


class _Resp:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self._payload = payload
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")

    def json(self) -> dict:
        return self._payload


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        embeddings.EMBED_BASE_URL_ENV,
        embeddings.EMBED_MODEL_ENV,
        embeddings.EMBED_API_KEY_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(embeddings, "_configured_engine_base_url", lambda: "")


def test_default_embedder_returns_instance_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        embeddings.OpenAICompatEmbedder, "is_available", lambda self: True
    )
    emb = embeddings.default_embedder()
    assert isinstance(emb, embeddings.OpenAICompatEmbedder)
    assert emb.model_version == f"openai-compat:{embeddings.DEFAULT_EMBED_MODEL}"


def test_default_embedder_returns_none_when_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        embeddings.OpenAICompatEmbedder, "is_available", lambda self: False
    )
    assert embeddings.default_embedder() is None


def test_embedder_base_url_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit base_url > ULTRON_EMBED_BASE_URL env > built-in default."""
    _clear_env(monkeypatch)
    assert (
        embeddings.OpenAICompatEmbedder().base_url == embeddings.DEFAULT_EMBED_BASE_URL
    )

    monkeypatch.setenv(embeddings.EMBED_BASE_URL_ENV, "http://127.0.0.1:9000/v1/")
    assert embeddings.OpenAICompatEmbedder().base_url == "http://127.0.0.1:9000/v1"

    explicit = embeddings.OpenAICompatEmbedder(
        base_url="http://gpu-box:8000", model="embed-x"
    )
    assert explicit.base_url == "http://gpu-box:8000/v1"
    assert explicit.model_version == "openai-compat:embed-x"


def test_embedder_uses_configured_engine_host(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setattr(
        embeddings, "_configured_engine_base_url", lambda: "http://engine:8080"
    )
    assert embeddings.OpenAICompatEmbedder().base_url == "http://engine:8080/v1"


def test_is_available_checks_model_listing(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    emb = embeddings.OpenAICompatEmbedder(model="my-embed")
    monkeypatch.setattr(
        embeddings.requests,
        "get",
        lambda *a, **kw: _Resp({"data": [{"id": "my-embed"}]}),
    )
    assert emb.is_available() is True

    monkeypatch.setattr(
        embeddings.requests,
        "get",
        lambda *a, **kw: _Resp({"data": [{"id": "other"}]}),
    )
    assert emb.is_available() is False

    def _refuse(*a, **kw):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(embeddings.requests, "get", _refuse)
    assert emb.is_available() is False


def test_embed_returns_float32_bytes_and_tracks_dim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    emb = embeddings.OpenAICompatEmbedder(model="my-embed")
    captured = {}

    def _post(url, **kwargs):
        captured["url"] = url
        captured["json"] = kwargs["json"]
        return _Resp({"data": [{"embedding": [0.5, 0.25, -0.125]}]})

    monkeypatch.setattr(embeddings.requests, "post", _post)
    blob = emb.embed("hello world")
    assert blob is not None
    vec = np.frombuffer(blob, dtype=np.float32)
    assert np.allclose(vec, np.array([0.5, 0.25, -0.125], dtype=np.float32))
    assert emb.dim == 3
    assert captured["url"].endswith("/embeddings")
    assert captured["json"] == {"model": "my-embed", "input": "hello world"}
    assert np.array_equal(embeddings.decode_embedding(blob), vec)


def test_embed_returns_none_on_failure_and_blank_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_env(monkeypatch)
    emb = embeddings.OpenAICompatEmbedder(model="my-embed")
    assert emb.embed("   ") is None

    def _boom(*a, **kw):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(embeddings.requests, "post", _boom)
    assert emb.embed("hello") is None

    monkeypatch.setattr(
        embeddings.requests, "post", lambda *a, **kw: _Resp({"data": []})
    )
    assert emb.embed("hello") is None


def test_embed_rejects_dimension_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_env(monkeypatch)
    emb = embeddings.OpenAICompatEmbedder(model="my-embed")
    responses = iter(
        [
            _Resp({"data": [{"embedding": [1.0, 0.0]}]}),
            _Resp({"data": [{"embedding": [1.0, 0.0, 0.0]}]}),
        ]
    )
    monkeypatch.setattr(embeddings.requests, "post", lambda *a, **kw: next(responses))
    assert emb.embed("first") is not None
    assert emb.embed("second") is None


def test_decode_embedding_none_for_empty() -> None:
    assert embeddings.decode_embedding(None) is None
    assert embeddings.decode_embedding(b"") is None
