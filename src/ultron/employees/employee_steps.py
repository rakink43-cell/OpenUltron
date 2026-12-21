"""Strict parsing and validation of employee task steps.

Unknown actions, unknown fields (including self-approval flags such as
``approved`` or ``reviewed``) and oversized text are rejected outright, never
coerced. Field names and limits follow the bounded task-plan rules audited in
``docs/jiwa-audit.md`` (``commands.js`` / ``workflows.js``).
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from ultron.employees.employee_errors import EmployeeError
from ultron.employees.employee_guard import StepSpec

MAX_STEPS = 8
MAX_STEP_TEXT = 5000
# An ``ai_task`` prompt is passed verbatim to the inference engine, so it gets
# the larger prompt budget instead of the general step-text cap.
MAX_AI_PROMPT_CHARS = 8000
MAX_TARGET_LENGTH = 120

# The only fields a step may carry. Deliberately excludes any approval flag:
# a model can never mark its own step as reviewed or confirmed.
STEP_FIELDS = frozenset({"action", "target", "text", "effect", "count"})

EFFECTS = frozenset({"none", "pay", "delete", "run", "send", "move", "agree", "record"})

ALLOWED_ACTIONS = frozenset(
    {
        "click",
        "double_click",
        "right_click",
        "type",
        "press",
        "wait",
        "inspect",
        "open",
        "focus",
        "scroll",
        "write_document",
        "save_screenshot",
        "draft_email",
        "ai_task",
        "attach_file",
        "upload",
        "send",
        "delete",
        "record",
        "copy_region",
        "new_tab",
        "close_tab",
        "close_window",
        "minimize_all",
    }
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


class InvalidStep(EmployeeError):
    """A step failed strict validation; the detail is a fixed sentence."""

    code = "invalid_step"
    detail = "Invalid step."


def _reject(detail: str) -> InvalidStep:
    return InvalidStep(detail)


def sanitize_target(raw: Any) -> str:
    """Drop control characters and bound a hint label to 120 characters."""
    if not isinstance(raw, str):
        return ""
    cleaned = _CONTROL_CHARS_RE.sub(" ", raw).strip()
    return cleaned[:MAX_TARGET_LENGTH]


def validate_step(raw: Any, *, index: int = 0) -> StepSpec:
    """Validate one raw step mapping and return a :class:`StepSpec`."""
    if not isinstance(raw, dict):
        raise _reject("Each step must be an object.")
    unknown = set(raw) - STEP_FIELDS
    if unknown:
        raise _reject("Step contains unsupported fields.")
    action = raw.get("action")
    if not isinstance(action, str) or action not in ALLOWED_ACTIONS:
        raise _reject("Unsupported action.")
    text = raw.get("text", "")
    if text is None:
        text = ""
    text_limit = MAX_AI_PROMPT_CHARS if action == "ai_task" else MAX_STEP_TEXT
    if not isinstance(text, str) or len(text) > text_limit:
        raise _reject("Invalid text.")
    if _CONTROL_CHARS_RE.search(text.replace("\n", "").replace("\t", "")):
        raise _reject("Invalid text.")
    target = sanitize_target(raw.get("target", ""))
    effect = raw.get("effect", "none")
    if effect is None:
        effect = "none"
    if not isinstance(effect, str) or effect not in EFFECTS:
        raise _reject("Unsupported effect.")
    count = raw.get("count", 0)
    if count is None:
        count = 0
    if isinstance(count, bool) or not isinstance(count, int):
        raise _reject("Invalid count.")
    if count < 0 or count > 100:
        raise _reject("Invalid count.")
    if index < 0:
        raise _reject("Invalid step index.")
    return StepSpec(
        action=action,
        target=target,
        text=text,
        effect=effect,
        count=count,
    )


def parse_steps(raw_steps: Any) -> list[StepSpec]:
    """Validate an ordered step list: 1–:data:`MAX_STEPS` entries."""
    if not isinstance(raw_steps, (list, tuple)):
        raise _reject("Expected a list of steps.")
    if not raw_steps or len(raw_steps) > MAX_STEPS:
        raise _reject(f"Expected 1-{MAX_STEPS} steps.")
    return [validate_step(step, index=index) for index, step in enumerate(raw_steps)]


def step_to_dict(step: StepSpec) -> dict[str, Any]:
    return {
        "action": step.action,
        "target": step.target,
        "text": step.text,
        "effect": step.effect,
        "count": step.count,
    }


def actions_for(steps: Iterable[StepSpec]) -> list[str]:
    return [step.action for step in steps]


__all__ = [
    "ALLOWED_ACTIONS",
    "MAX_AI_PROMPT_CHARS",
    "EFFECTS",
    "InvalidStep",
    "MAX_STEPS",
    "MAX_STEP_TEXT",
    "MAX_TARGET_LENGTH",
    "STEP_FIELDS",
    "actions_for",
    "parse_steps",
    "sanitize_target",
    "step_to_dict",
    "validate_step",
]
