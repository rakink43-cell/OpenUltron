"""Cancellation, duplicate-attempt and progress guards for employee runs.

These are Python reimplementations of the behaviors audited in
``docs/jiwa-audit.md`` (``evidence.js`` ``Attempts`` / ``Progress``,
``controls/guard.js`` ``wrote`` / stale targets), scoped to server-side
AI-employee execution. No code is copied verbatim.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from ultron.employees.employee_errors import (
    DuplicateActionError,
    ExecutionCancelled,
    StaleTargetError,
    UnverifiedInputError,
)

# Actions whose single execution can have an irreversible side effect. A
# repeat within one task is refused instead of being sent twice.
CLAIMED_ACTIONS = frozenset(
    {
        "type",
        "attach_file",
        "close_tab",
        "close_window",
        "save_screenshot",
        "new_tab",
        "minimize_all",
        "record",
        "upload",
        "send",
        "delete",
        "draft_email",
    }
)

# A click whose target label begins with one of these words is treated as an
# irreversible effect even when the model declared no effect.
RISKY_TARGET_RE = re.compile(
    r"^(?:send|pay|delete|publish|submit|purchase|buy|transfer|confirm|upload)\b",
    re.IGNORECASE,
)

CLAIMED_EFFECTS = frozenset({"send", "pay", "delete", "agree", "run"})

# Remembered typed text expires after five minutes and is only reused for the
# same application + window that received it.
TYPED_TEXT_TTL_SECONDS = 300.0

# Progress states. ``waiting`` and ``running`` are live; the rest are final.
STEP_WAITING = "waiting"
STEP_RUNNING = "running"
STEP_VERIFIED = "verified"
STEP_FAILED = "failed"
STEP_STOPPED = "stopped"
STEP_AWAITING_APPROVAL = "awaiting_approval"

OUTCOME_RUNNING = "running"
OUTCOME_VERIFIED = "verified"
OUTCOME_PARTIAL = "partial"
OUTCOME_STOPPED = "stopped"


@dataclass(frozen=True)
class StepSpec:
    """One ordered action in an employee task.

    ``effect`` is a model-declared hint that can only make the risk
    classification stricter; it can never remove a question.
    """

    action: str
    target: str = ""
    text: str = ""
    effect: str = "none"
    count: int = 0


class Attempts:
    """Per-task duplicate-action claims.

    Once a repeat of an irreversible action is refused, the attempt state
    becomes ``unknown``: the first action's outcome was never verified, so no
    further irreversible input is allowed until the task is inspected and the
    guard reset.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sent: set[str] = set()
        self._unknown = False

    @property
    def unknown(self) -> bool:
        return self._unknown

    def reset(self) -> None:
        with self._lock:
            self._sent.clear()
            self._unknown = False

    @staticmethod
    def _is_claimed(step: StepSpec) -> bool:
        action = step.action
        if action in CLAIMED_ACTIONS:
            return True
        if "click" in action and RISKY_TARGET_RE.match(step.target or ""):
            return True
        return step.effect in CLAIMED_EFFECTS

    @staticmethod
    def _key(step: StepSpec) -> str:
        action = "click" if "click" in step.action else step.action
        payload = json.dumps(
            [
                action,
                step.text or "",
                int(step.count or 0),
                (step.target or "").lower(),
            ],
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def claim(self, step: StepSpec) -> bool:
        """Claim *step*; return ``True`` when it is a guarded action.

        Raises :class:`UnverifiedInputError` when a previous attempt is
        unconfirmed, and :class:`DuplicateActionError` (then marks the state
        unknown) when the exact guarded action was already claimed.
        """
        with self._lock:
            if self._unknown:
                raise UnverifiedInputError()
            if not self._is_claimed(step):
                return False
            key = self._key(step)
            if key in self._sent:
                self._unknown = True
                raise DuplicateActionError()
            self._sent.add(key)
            return True


@dataclass
class _RememberedText:
    app: str
    window: str
    text: str
    at: float


class TypedTextMemory:
    """Remember recently typed text for a confirmation preview.

    Mirrors ``guard.js`` ``wrote``/``written``: memory is dropped when the
    same task types twice (the last words may be only part of the message) or
    when the app/window cannot be identified, and it expires after
    :data:`TYPED_TEXT_TTL_SECONDS`.
    """

    def __init__(self, *, ttl_seconds: float = TYPED_TEXT_TTL_SECONDS) -> None:
        self._ttl = ttl_seconds
        self._remembered: Optional[_RememberedText] = None
        self._typed_before = False
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._remembered = None
            self._typed_before = False

    def wrote(
        self,
        text: str,
        *,
        app: str,
        window: str,
        now: Optional[float] = None,
    ) -> None:
        """Record one typed text for *app*/*window*; a second call clears it."""
        with self._lock:
            again = self._typed_before
            self._typed_before = True
            self._remembered = None
            if not app or not window or again:
                return
            self._remembered = _RememberedText(
                app=app,
                window=window,
                text=text,
                at=time.monotonic() if now is None else now,
            )

    def written(
        self,
        *,
        app: str,
        window: str,
        now: Optional[float] = None,
    ) -> str:
        """Return the remembered text when it still applies, else ``""``."""
        with self._lock:
            remembered = self._remembered
            if remembered is None or not app or remembered.app != app:
                return ""
            if not window or remembered.window != window:
                return ""
            current = time.monotonic() if now is None else now
            if current - remembered.at >= self._ttl:
                return ""
            return remembered.text


@dataclass
class Progress:
    """Per-step progress tracker with ``running|verified|partial|stopped``.

    Mirrors ``evidence.js`` ``Progress``: ``mark`` returns an immutable
    snapshot so a caller can persist or render it without racing later
    updates.
    """

    total: int
    states: list[str] = field(default_factory=list)

    def __init__(self, total: int, start: int = 0) -> None:
        if total < 0:
            raise ValueError("total must be non-negative")
        if start < 0 or start > total:
            raise ValueError("start must be between 0 and total")
        self.total = total
        self.states = [
            STEP_VERIFIED if index < start else STEP_WAITING for index in range(total)
        ]

    def mark(self, index: int, state: str) -> dict[str, Any]:
        """Set step *index* to *state* and return the progress snapshot."""
        if index < 0 or index >= self.total:
            raise IndexError("step index out of range")
        if state not in {
            STEP_WAITING,
            STEP_RUNNING,
            STEP_VERIFIED,
            STEP_FAILED,
            STEP_STOPPED,
            STEP_AWAITING_APPROVAL,
        }:
            raise ValueError(f"unknown step state: {state!r}")
        self.states[index] = state
        return self.snapshot(index=index, marked=state)

    def snapshot(self, *, index: int = -1, marked: str = "") -> dict[str, Any]:
        completed = sum(1 for state in self.states if state == STEP_VERIFIED)
        total = self.total
        running = bool(self.states) and any(
            state == STEP_RUNNING for state in self.states
        )
        if running or marked == STEP_RUNNING:
            outcome = OUTCOME_RUNNING
        elif completed == total and total > 0:
            outcome = OUTCOME_VERIFIED
        elif completed:
            outcome = OUTCOME_PARTIAL
        else:
            # No step has been verified yet: the run is stopped (paused for
            # approval, refused, failed or waiting to start).
            outcome = OUTCOME_STOPPED
        stopped = not running and completed < total
        return {
            "index": index + 1 if index >= 0 else 0,
            "total": total,
            "completed": completed,
            "running": running,
            "stopped": stopped,
            "outcome": outcome,
            "states": list(self.states),
        }


class CancelToken:
    """Cooperative cancellation flag checked between and inside steps."""

    def __init__(self) -> None:
        self._event = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        self._event.set()

    def reset(self) -> None:
        self._event.clear()

    def wait(self, timeout: float) -> bool:
        """Sleep up to *timeout* seconds; return ``True`` if cancelled."""
        return self._event.wait(timeout)

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise ExecutionCancelled()


class StepGuard:
    """Bundle of per-run guards: attempts, typed text, cancellation.

    ``check_target`` implements the stale-target rule: a target that changed
    since it was observed raises :class:`StaleTargetError` so the caller
    re-inspects instead of retrying; a changed *reviewed* target always stops
    the run.
    """

    def __init__(self, *, ttl_seconds: float = TYPED_TEXT_TTL_SECONDS) -> None:
        self.attempts = Attempts()
        self.typed = TypedTextMemory(ttl_seconds=ttl_seconds)
        self.cancel = CancelToken()
        self._lock = threading.Lock()

    def reset(self) -> None:
        self.attempts.reset()
        self.typed.reset()
        self.cancel.reset()

    def require_not_cancelled(self) -> None:
        self.cancel.raise_if_cancelled()

    @staticmethod
    def check_target(
        expected_target: str, current_target: str, *, reviewed: bool = False
    ) -> None:
        """Raise :class:`StaleTargetError` when the target changed."""
        if expected_target != current_target:
            raise StaleTargetError(reviewed=reviewed)

    def run_step(
        self,
        step: StepSpec,
        action: Callable[[StepSpec], Any],
        *,
        before: Optional[Callable[[], None]] = None,
    ) -> Any:
        """Run *action* for *step* after cancellation + attempt gates."""
        self.require_not_cancelled()
        self.attempts.claim(step)
        if before is not None:
            before()
        self.require_not_cancelled()
        result = action(step)
        self.require_not_cancelled()
        return result


__all__ = [
    "Attempts",
    "CLAIMED_ACTIONS",
    "CLAIMED_EFFECTS",
    "CancelToken",
    "OUTCOME_PARTIAL",
    "OUTCOME_RUNNING",
    "OUTCOME_STOPPED",
    "OUTCOME_VERIFIED",
    "Progress",
    "RISKY_TARGET_RE",
    "STEP_AWAITING_APPROVAL",
    "STEP_FAILED",
    "STEP_RUNNING",
    "STEP_STOPPED",
    "STEP_VERIFIED",
    "STEP_WAITING",
    "StepGuard",
    "StepSpec",
    "TYPED_TEXT_TTL_SECONDS",
    "TypedTextMemory",
]
