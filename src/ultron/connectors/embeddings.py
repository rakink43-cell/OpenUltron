"""Dense embedding clients for the IngestionPipeline.

A thin HTTP wrapper around the OpenAI-compatible ``/v1/embeddings`` endpoint
exposed by the local inference engines OpenUltron supports (vLLM, SGLang,
llama.cpp, LM Studio, MLX) or any hosted OpenAI-compatible provider. Embeddings
are serialised as float32 ``bytes`` for storage in the ``embedding`` BLOB
column of ``knowledge_chunks``.

The client degrades gracefully when the endpoint is unreachable: ``embed``
returns ``None`` and ``is_available()`` reports ``False`` instead of raising,
so ingestion never fails because a sidecar service is down.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, List, Optional

import requests

# numpy is imported lazily inside the functions that use it (not at module
# load). The CLI imports this module eagerly via the deep-research command
# chain, so a module-level `import numpy` makes a broken/slow numpy on Windows
# crash every `ultron` command — including `ultron serve` (#404, #309).
if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


DEFAULT_EMBED_BASE_URL = "http://localhost:8000/v1"
DEFAULT_EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"
EMBED_BASE_URL_ENV = "ULTRON_EMBED_BASE_URL"
EMBED_MODEL_ENV = "ULTRON_EMBED_MODEL"
EMBED_API_KEY_ENV = "ULTRON_EMBED_API_KEY"


class OpenAICompatEmbedder:
    """Embed text through an OpenAI-compatible ``/embeddings`` endpoint.

    Parameters
    ----------
    model:
        Embedding model ID served by the endpoint. Defaults to
        ``ULTRON_EMBED_MODEL`` and then ``nomic-ai/nomic-embed-text-v1.5``.
    base_url:
        Base URL including the API version prefix (e.g.
        ``http://localhost:8000/v1``). Defaults to ``ULTRON_EMBED_BASE_URL``
        and then the configured default engine's host (plus ``/v1``).
    api_key:
        Optional bearer token. Defaults to ``ULTRON_EMBED_API_KEY``.
    timeout:
        Per-request timeout in seconds.
    """

    def __init__(
        self,
        *,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self._model = (
            model or os.environ.get(EMBED_MODEL_ENV) or DEFAULT_EMBED_MODEL
        ).strip()
        resolved_base = base_url or os.environ.get(EMBED_BASE_URL_ENV) or ""
        if not resolved_base:
            resolved_base = _configured_engine_base_url() or DEFAULT_EMBED_BASE_URL
        resolved_base = resolved_base.rstrip("/")
        if not resolved_base.endswith("/v1"):
            resolved_base = f"{resolved_base}/v1"
        self._base_url = resolved_base
        self._api_key = api_key or os.environ.get(EMBED_API_KEY_ENV, "")
        self._timeout = timeout
        self._dim: Optional[int] = None

    # ------------------------------------------------------------------
    # Identity / capability checks
    # ------------------------------------------------------------------

    @property
    def base_url(self) -> str:
        """Resolved OpenAI-compatible base URL (includes ``/v1``)."""
        return self._base_url

    @property
    def model_version(self) -> str:
        """Stable identifier persisted alongside each embedding row."""
        return f"openai-compat:{self._model}"

    @property
    def dim(self) -> Optional[int]:
        """Embedding dimensionality, learned after the first successful call."""
        return self._dim

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def is_available(self) -> bool:
        """Return True iff the endpoint answers and lists the model."""
        try:
            resp = requests.get(
                f"{self._base_url}/models",
                headers=self._headers(),
                timeout=2.0,
            )
            resp.raise_for_status()
        except requests.RequestException:
            return False

        try:
            ids = {m.get("id", "") for m in resp.json().get("data", [])}
        except (ValueError, AttributeError):
            return False
        return self._model in ids

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    def embed(self, text: str) -> Optional[bytes]:
        """Embed a single string. Returns float32 bytes or ``None`` on failure."""
        if not text or not text.strip():
            return None
        try:
            resp = requests.post(
                f"{self._base_url}/embeddings",
                headers=self._headers(),
                json={"model": self._model, "input": text},
                timeout=self._timeout,
            )
            resp.raise_for_status()
            payload = resp.json()
        except requests.RequestException as exc:
            logger.warning("OpenAICompatEmbedder.embed: request failed (%s)", exc)
            return None
        except ValueError as exc:
            logger.warning("OpenAICompatEmbedder.embed: bad JSON (%s)", exc)
            return None

        vec = _first_embedding(payload)
        if not vec:
            logger.warning(
                "OpenAICompatEmbedder.embed: empty embedding for %d chars", len(text)
            )
            return None

        import numpy as np

        arr = np.asarray(vec, dtype=np.float32)
        if self._dim is None:
            self._dim = int(arr.shape[0])
        elif arr.shape[0] != self._dim:
            logger.warning(
                "OpenAICompatEmbedder.embed: dim drift (expected %d, got %d)",
                self._dim,
                arr.shape[0],
            )
            return None
        return arr.tobytes()

    def embed_batch(self, texts: List[str]) -> List[Optional[bytes]]:
        """Embed a list of strings sequentially."""
        return [self.embed(t) for t in texts]


def _first_embedding(payload: object) -> Optional[list[float]]:
    """Extract the first vector from an OpenAI-compatible embeddings response."""
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if isinstance(data, list) and data:
        first = data[0]
        if isinstance(first, dict):
            vec = first.get("embedding")
            if isinstance(vec, list):
                return vec
    # Some servers answer with a bare ``{"embedding": [...]}`` shape.
    vec = payload.get("embedding")
    return vec if isinstance(vec, list) else None


def _configured_engine_base_url() -> str:
    """Best-effort host of the configured default engine, for the embedder."""
    try:
        from ultron.core.config import load_config

        config = load_config()
        engine_key = config.engine.default
        host = getattr(getattr(config.engine, engine_key, None), "host", "")
        if host:
            return str(host)
    except Exception as exc:  # noqa: BLE001
        logger.debug("embedder: could not read configured engine host (%s)", exc)
    return ""


def default_embedder() -> Optional[OpenAICompatEmbedder]:
    """Return an embedder if the configured endpoint and model are up.

    Ingestion call sites use this so chunks get embedded whenever an embedder
    is actually reachable, and fall back to lexical-only rows (``None``)
    otherwise. Query-side hybrid search does the same probe, so the two ends
    stay in step: if this returns ``None`` at ingest, ``_vector_recall`` finds
    no rows to score either way.
    """
    embedder = OpenAICompatEmbedder()
    return embedder if embedder.is_available() else None


# ---------------------------------------------------------------------------
# Deserialisation helper (used by verification + future retrieval code)
# ---------------------------------------------------------------------------


def decode_embedding(blob: Optional[bytes], *, dtype=None) -> Optional[np.ndarray]:
    """Reconstruct a 1-D vector from a BLOB written by an embedder.

    Returns ``None`` when the input is missing or zero-length so callers can
    treat absent embeddings uniformly. ``dtype`` defaults to ``np.float32``
    (resolved lazily; passing ``np.float32`` as a default arg would import
    numpy at module load).
    """
    if not blob:
        return None
    import numpy as np

    return np.frombuffer(blob, dtype=dtype if dtype is not None else np.float32)


__all__ = [
    "DEFAULT_EMBED_BASE_URL",
    "DEFAULT_EMBED_MODEL",
    "EMBED_API_KEY_ENV",
    "EMBED_BASE_URL_ENV",
    "EMBED_MODEL_ENV",
    "OpenAICompatEmbedder",
    "decode_embedding",
    "default_embedder",
]
