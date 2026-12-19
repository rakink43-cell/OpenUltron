"""Constants and environment validation for TaskFlore inference-only mode."""

from __future__ import annotations

import math
import os

MAX_REQUEST_BYTES = 1_048_576
MAX_RESPONSE_BYTES = 1_048_576
MAX_OUTPUT_TOKENS = 4096
MIN_API_KEY_CHARS = 32
DEFAULT_MAX_INFERENCE_SECONDS = 60.0
MAX_INFERENCE_SECONDS_ENV = "TASKFLORE_MAX_INFERENCE_SECONDS"


def parse_max_inference_seconds(raw: str | None) -> float:
    """Parse ``TASKFLORE_MAX_INFERENCE_SECONDS``; empty means the default."""
    if raw is None or not raw.strip():
        return DEFAULT_MAX_INFERENCE_SECONDS
    try:
        value = float(raw.strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "TASKFLORE_MAX_INFERENCE_SECONDS must be a positive number"
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("TASKFLORE_MAX_INFERENCE_SECONDS must be a positive number")
    return value


def resolve_max_inference_seconds(explicit: float | None = None) -> float:
    """Resolve the TaskFlore inference deadline from an argument or the env."""
    if explicit is None:
        return parse_max_inference_seconds(os.environ.get(MAX_INFERENCE_SECONDS_ENV))
    try:
        value = float(explicit)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "TaskFlore inference deadline must be a positive number"
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError("TaskFlore inference deadline must be a positive number")
    return value


def resolve_taskflore_provider(model: str) -> str | None:
    """Return the cloud provider implied by *model*, or ``None`` if unsupported.

    Mirrors the routing predicates in :mod:`ultron.engine.cloud` so TaskFlore
    can reject a model that would not reach a single configured cloud provider
    before the server ever starts.
    """
    # These three provider prefixes are case-sensitive in CloudEngine's
    # dispatch predicates. Do not lowercase them here: doing so could accept
    # an allowlisted model that CloudEngine would route to a different SDK.
    if model.startswith("openrouter/"):
        return "openrouter"
    if model.startswith("atlascloud/"):
        return "atlascloud"
    if model.startswith("codex/"):
        return "codex"

    lowered = model.lower()
    # Bare gpt-oss names are local Ollama tags despite the "gpt-" prefix.
    if lowered == "gpt-oss" or lowered.startswith(("gpt-oss:", "gpt-oss-")):
        return None
    if "claude" in lowered:
        return "anthropic"
    if "gemini" in lowered:
        return "google"
    if lowered.startswith("minimax"):
        return "minimax"
    if lowered.startswith("deepseek"):
        return "deepseek"
    if lowered.startswith(("gpt-", "chatgpt-", "o1", "o3", "o4")):
        return "openai"
    return None


__all__ = [
    "DEFAULT_MAX_INFERENCE_SECONDS",
    "MAX_INFERENCE_SECONDS_ENV",
    "MAX_OUTPUT_TOKENS",
    "MAX_REQUEST_BYTES",
    "MAX_RESPONSE_BYTES",
    "MIN_API_KEY_CHARS",
    "parse_max_inference_seconds",
    "resolve_max_inference_seconds",
    "resolve_taskflore_provider",
]
