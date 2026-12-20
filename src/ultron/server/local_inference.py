"""Local inference helpers for the voice/brain server modules.

The voice brain (``ultron_brain``), the desktop assistant tools and vision mode
all need one-off completions from the *configured* local engine (vLLM, SGLang,
llama.cpp, MLX, LM Studio, …). They all go through :func:`get_engine` so the
engine host and model come from ``config.toml`` and per-engine semantics stay
in one place.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from ultron.core.types import Message, Role, ToolCall

logger = logging.getLogger(__name__)

# Optional override for the model the local helpers ask the engine for. When
# unset the configured ``[intelligence] default_model`` is used.
LOCAL_MODEL_ENV = "ULTRON_LOCAL_MODEL"


def resolve_local_model(model: str | None = None) -> str:
    """Return the local model id to request (env / explicit / config default)."""
    if model and model.strip():
        return model.strip()
    env = os.environ.get(LOCAL_MODEL_ENV, "").strip()
    if env:
        return env
    try:
        from ultron.core.config import load_config

        return (load_config().intelligence.default_model or "").strip()
    except Exception as exc:  # noqa: BLE001
        logger.debug("local_inference: could not read default model (%s)", exc)
        return ""


def local_engine(model: str | None = None) -> tuple[str, Any, str]:
    """Return ``(engine_key, engine, model)`` for the configured local engine.

    Raises ``RuntimeError`` when no healthy engine can serve the model.
    """
    from ultron.core.config import load_config
    from ultron.engine import get_engine

    config = load_config()
    model_name = resolve_local_model(model)
    selected = get_engine(config, model=model_name or None)
    if selected is None:
        raise RuntimeError(
            "No healthy local inference engine is configured. Start the engine "
            "named in [engine] or run `ultron doctor`."
        )
    key, engine = selected
    return key, engine, model_name


def local_chat(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.7,
) -> dict[str, Any]:
    """One non-streamed completion from the configured local engine.

    Returns the assistant message dict (``content`` + ``tool_calls``).
    """
    key, engine, model_name = local_engine(model)
    result = engine.generate(
        _to_engine_messages(messages),
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    logger.debug(
        "local_inference: engine=%s model=%s tokens=%s",
        key,
        model_name,
        (result.get("usage") or {}).get("completion_tokens", "?"),
    )
    return {
        "role": "assistant",
        "content": result.get("content") or "",
        "tool_calls": result.get("tool_calls"),
    }


def _to_engine_messages(messages: list[dict[str, Any]]) -> list[Message]:
    """Convert plain OpenAI-style message dicts to engine ``Message`` objects."""
    roles = {r.value for r in Role}
    out: list[Message] = []
    for raw in messages:
        role = str(raw.get("role", "user"))
        content = raw.get("content")
        images: list[str] = []
        if isinstance(content, list):
            # Multimodal parts: flatten text, keep image data URLs for vision.
            texts = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    texts.append(str(part.get("text", "")))
                elif part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    if isinstance(url, str) and url.startswith("data:"):
                        images.append(url.split(",", 1)[-1])
            content = "\n".join(t for t in texts if t)
        tool_calls = None
        for tc in raw.get("tool_calls") or []:
            fn = tc.get("function") or {}
            tool_calls = (tool_calls or []) + [
                ToolCall(
                    id=str(tc.get("id", "")),
                    name=str(fn.get("name", "")),
                    arguments=str(fn.get("arguments", "{}")),
                )
            ]
        out.append(
            Message(
                role=Role(role) if role in roles else Role.USER,
                content=content or "",
                name=raw.get("name"),
                tool_calls=tool_calls,
                tool_call_id=raw.get("tool_call_id"),
                images=images or None,
            )
        )
    return out


def local_vision(
    image_b64: str,
    prompt: str,
    *,
    model: str | None = None,
    max_tokens: int = 400,
) -> str:
    """Describe a base64 JPEG with the configured local engine's vision path."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                },
            ],
        }
    ]
    msg = local_chat(messages, model=model, max_tokens=max_tokens, temperature=0.0)
    return (msg.get("content") or "").strip()


__all__ = [
    "LOCAL_MODEL_ENV",
    "local_chat",
    "local_engine",
    "local_vision",
    "resolve_local_model",
]
