"""Engine-executed AI tasks for AI employees.

A built-in employee handler (``write_document``, ``inspect``, …) never talks
to a model. An ``ai_task`` step is the explicit, separate path that runs the
prompt through the real OpenUltron inference engine (the same ``engine``
object the server routes use — never the local ``cloud_router`` HTTP helper)
under the server's security gates:

* **Authority** — the step must have passed ``evaluate_step`` /
  ``enforce_step_policy`` (capability + review) before the handler runs.
* **Rate limit** — the injected ``RateLimiter`` is consulted per employee
  identity; a refusal is a fixed error, never a retry storm.
* **Deadline** — the call is bounded by ``inference_deadline`` (propagated to
  the provider SDK so the upstream HTTP request closes) *and* by a hard wall
  clock on this worker; a breach raises :class:`StepTimedOut` and the
  execution ends with status ``timed_out``.
* **Audit** — the outcome (never the prompt or the model output) is written to
  the injected ``AuditLogger``.
* **No leakage** — failures are fixed sentences from
  :func:`ultron.employees.employee_policy.failure_detail`; raw SDK/provider
  exception text is never returned, persisted or logged with its message.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Callable, Optional

from ultron.core.types import Message, Role
from ultron.employees.employee_errors import EmployeeError, StepTimedOut
from ultron.employees.employee_policy import failure_detail
from ultron.employees.employee_steps import MAX_AI_PROMPT_CHARS

DEFAULT_AI_TASK_TIMEOUT_SECONDS = 60.0
DEFAULT_AI_TASK_MAX_TOKENS = 1024
MAX_AI_TASK_MAX_TOKENS = 4096
MAX_AI_OUTPUT_CHARS = 200_000
_JOIN_POLL_SECONDS = 0.02

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")

_PROVIDER_LABELS = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "google": "Google",
    "openrouter": "OpenRouter",
    "atlascloud": "Atlas Cloud",
    "minimax": "MiniMax",
    "deepseek": "DeepSeek",
    "codex": "Codex",
}


class AiTaskError(EmployeeError):
    """The AI task failed for a reason summarised by a fixed sentence."""

    code = "ai_task_failed"
    detail = "The provider request failed. Check your network and API key."


class AiTaskUnavailable(EmployeeError):
    """No inference engine is wired into the employee service."""

    code = "engine_unavailable"
    detail = "AI execution is not configured."


class AiTaskRateLimited(EmployeeError):
    """The employee's AI task budget is exhausted for now."""

    code = "rate_limited"
    detail = "Rate limit reached. Try again later."


def provider_label(model: str) -> str:
    """Return a safe provider label for *model* (never user input)."""
    lowered = (model or "").lower()
    if lowered.startswith(("openrouter/",)):
        return _PROVIDER_LABELS["openrouter"]
    if lowered.startswith(("atlascloud/",)):
        return _PROVIDER_LABELS["atlascloud"]
    if lowered.startswith(("codex/",)):
        return _PROVIDER_LABELS["codex"]
    if "claude" in lowered:
        return _PROVIDER_LABELS["anthropic"]
    if "gemini" in lowered:
        return _PROVIDER_LABELS["google"]
    if lowered.startswith("minimax"):
        return _PROVIDER_LABELS["minimax"]
    if lowered.startswith("deepseek"):
        return _PROVIDER_LABELS["deepseek"]
    if lowered.startswith(("gpt-", "chatgpt-", "o1", "o3", "o4")):
        return _PROVIDER_LABELS["openai"]
    return "The provider"


def sanitize_label(value: str, *, limit: int = 81) -> str:
    """Collapse control characters and bound a display label."""
    cleaned = _CONTROL_CHARS_RE.sub(" ", value or "").strip()
    return cleaned[:limit]


def build_ai_messages(*, employee_name: str, employee_role: str, prompt: str):
    """Build the message list sent to the engine for one ``ai_task`` step.

    The system sentence is server-authored and fixed; the caller's prompt is
    passed through verbatim as the single user message.
    """
    name = sanitize_label(employee_name, limit=80) or "AI employee"
    role = sanitize_label(employee_role, limit=80) or "general"
    system = (
        f"You are {name}, an AI employee with the role {role}. "
        "Complete the task you are given and reply with the result only."
    )
    return [
        Message(role=Role.SYSTEM, content=system),
        Message(role=Role.USER, content=prompt),
    ]


def _audit(
    audit_logger: Any,
    *,
    employee_id: str,
    outcome: str,
    duration_ms: int,
) -> None:
    """Record a fixed, content-free audit event (best effort)."""
    if audit_logger is None:
        return
    try:
        from ultron.security.types import SecurityEvent, SecurityEventType

        event_type = (
            SecurityEventType.TOOL_BLOCKED
            if outcome in {"denied", "rate_limited", "timed_out", "failed"}
            else SecurityEventType.TOOL_EXECUTED
        )
        audit_logger.log(
            SecurityEvent(
                event_type=event_type,
                timestamp=time.time(),
                content_preview=(
                    f"employee:{employee_id} action=ai_task outcome={outcome}"
                ),
                action_taken=f"{outcome}:{duration_ms}ms",
            )
        )
    except Exception:  # noqa: BLE001 - audit failure must not echo secrets
        return


def execute_ai_task(
    engine: Any,
    *,
    model: str,
    employee_id: str,
    employee_name: str = "",
    employee_role: str = "",
    prompt: str = "",
    max_tokens: int = DEFAULT_AI_TASK_MAX_TOKENS,
    temperature: float = 0.7,
    timeout_seconds: float = DEFAULT_AI_TASK_TIMEOUT_SECONDS,
    rate_limiter: Any = None,
    audit_logger: Any = None,
    cancel_wait: Optional[Callable[[float], bool]] = None,
) -> str:
    """Run one prompt through the real inference engine and return the text.

    Raises :class:`AiTaskUnavailable`, :class:`AiTaskRateLimited`,
    :class:`StepTimedOut` or :class:`AiTaskError` with fixed detail text.
    """
    started = time.monotonic()
    if engine is None or not callable(getattr(engine, "generate", None)):
        _audit(
            audit_logger,
            employee_id=employee_id,
            outcome="unavailable",
            duration_ms=0,
        )
        raise AiTaskUnavailable()
    if not isinstance(prompt, str) or not prompt.strip():
        raise EmployeeError("AI task prompt is required.", code="invalid_step")
    if len(prompt) > MAX_AI_PROMPT_CHARS:
        raise EmployeeError("AI task prompt is too long.", code="invalid_step")
    messages = build_ai_messages(
        employee_name=employee_name,
        employee_role=employee_role,
        prompt=prompt,
    )
    if rate_limiter is not None:
        try:
            allowed, _retry_after = rate_limiter.check(f"employee:{employee_id}")
        except Exception:  # noqa: BLE001 - fail closed on limiter failure
            allowed = False
        if not allowed:
            _audit(
                audit_logger,
                employee_id=employee_id,
                outcome="rate_limited",
                duration_ms=int((time.monotonic() - started) * 1000),
            )
            raise AiTaskRateLimited()

    from ultron.engine._base import EngineTimeoutError, is_timeout_error
    from ultron.engine.deadline import inference_deadline

    budget_seconds = max(float(timeout_seconds), 0.01)
    bounded_max_tokens = max(1, min(int(max_tokens), MAX_AI_TASK_MAX_TOKENS))
    result_box: dict[str, Any] = {}

    def _call_engine() -> None:
        try:
            with inference_deadline(budget_seconds):
                result_box["result"] = engine.generate(
                    messages,
                    model=model,
                    temperature=temperature,
                    max_tokens=bounded_max_tokens,
                )
        except BaseException as exc:  # noqa: BLE001 - re-raised by type below
            result_box["error"] = exc

    worker = threading.Thread(
        target=_call_engine,
        name=f"employee-ai-{employee_id}",
        daemon=True,
    )
    worker.start()
    deadline = started + budget_seconds
    while worker.is_alive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        wait = min(remaining, _JOIN_POLL_SECONDS)
        if cancel_wait is not None and cancel_wait(wait):
            # The execution was cancelled; do not wait for the provider.
            _audit(
                audit_logger,
                employee_id=employee_id,
                outcome="cancelled",
                duration_ms=int((time.monotonic() - started) * 1000),
            )
            from ultron.employees.employee_errors import ExecutionCancelled

            raise ExecutionCancelled()
        worker.join(timeout=wait)

    elapsed_ms = int((time.monotonic() - started) * 1000)
    if worker.is_alive():
        # Hard wall-clock breach: the provider call is bounded on its own
        # side by inference_deadline; this worker stops waiting and leaves the
        # daemon thread to unwind without blocking the execution.
        _audit(
            audit_logger,
            employee_id=employee_id,
            outcome="timed_out",
            duration_ms=elapsed_ms,
        )
        raise StepTimedOut()

    error = result_box.get("error")
    if error is not None:
        if isinstance(error, (EngineTimeoutError,)) or is_timeout_error(error):
            _audit(
                audit_logger,
                employee_id=employee_id,
                outcome="timed_out",
                duration_ms=elapsed_ms,
            )
            raise StepTimedOut() from None
        label = provider_label(model)
        _audit(
            audit_logger,
            employee_id=employee_id,
            outcome="failed",
            duration_ms=elapsed_ms,
        )
        raise AiTaskError(failure_detail(error, provider=label))

    result = result_box.get("result")
    if not isinstance(result, dict):
        _audit(
            audit_logger,
            employee_id=employee_id,
            outcome="failed",
            duration_ms=elapsed_ms,
        )
        raise AiTaskError("The provider returned an invalid response.")
    content = result.get("content")
    if not isinstance(content, str):
        content = ""
    if len(content) > MAX_AI_OUTPUT_CHARS:
        content = content[:MAX_AI_OUTPUT_CHARS]
    _audit(
        audit_logger,
        employee_id=employee_id,
        outcome="completed",
        duration_ms=elapsed_ms,
    )
    return content


__all__ = [
    "AiTaskError",
    "AiTaskRateLimited",
    "AiTaskUnavailable",
    "DEFAULT_AI_TASK_MAX_TOKENS",
    "DEFAULT_AI_TASK_TIMEOUT_SECONDS",
    "MAX_AI_OUTPUT_CHARS",
    "MAX_AI_PROMPT_CHARS",
    "MAX_AI_TASK_MAX_TOKENS",
    "build_ai_messages",
    "execute_ai_task",
    "provider_label",
    "sanitize_label",
]
