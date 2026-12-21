"""Fixed error types for AI-employee execution.

Every detail returned to a caller is a fixed sentence defined here or by the
input validators. Raw provider or exception text is never copied into a
detail: it can quote credentials, prompt fragments or upstream responses.
"""

from __future__ import annotations


class EmployeeError(Exception):
    """Base class for employee execution refusals with fixed detail text."""

    code = "employee_error"
    detail = "The action failed."

    def __init__(self, detail: str | None = None, *, code: str | None = None) -> None:
        if detail is not None:
            self.detail = detail
        if code is not None:
            self.code = code
        super().__init__(self.detail)


class EmployeeNotFound(EmployeeError):
    """Requested employee record does not exist."""

    code = "employee_not_found"
    detail = "Employee not found"


class ExecutionNotFound(EmployeeError):
    """Requested execution record does not exist."""

    code = "execution_not_found"
    detail = "Execution not found"


class StepFailed(EmployeeError):
    """The action was attempted and did not complete."""

    code = "step_failed"
    detail = "The action failed."


class StepStopped(EmployeeError):
    """The action was not attempted because a gate refused it."""

    code = "step_stopped"
    detail = "Stopped."


class StaleTargetError(StepStopped):
    """The target changed before the action ran; pause and re-inspect."""

    code = "target_changed"
    detail = "The target changed. Ask again."

    def __init__(self, detail: str | None = None, *, reviewed: bool = False) -> None:
        super().__init__(detail)
        self.reviewed = reviewed


class ExecutionCancelled(StepStopped):
    """The execution's cancellation token was signalled."""

    code = "cancelled"
    detail = "Execution cancelled."


class GuardError(EmployeeError):
    """A duplicate-action or uncertain-attempt guard blocked the step."""

    code = "guard_blocked"
    detail = "The action was blocked."


class UnverifiedInputError(GuardError):
    code = "unverified_input"
    detail = (
        "The previous input is unconfirmed. "
        "Inspect the result without sending more input."
    )


class DuplicateActionError(GuardError):
    code = "duplicate_action"
    detail = "Duplicate action blocked. Check the first result before asking again."


class AttemptLimitError(GuardError):
    code = "attempt_limit"
    detail = "Attempt limit reached for this task."


class CapabilityDenied(StepStopped):
    code = "capability_denied"
    detail = "Action is not allowed for this employee."


class ApprovalRequired(StepStopped):
    code = "approval_required"
    detail = "Paused. Waiting for approval."


class StepTimedOut(EmployeeError):
    """The step exceeded its time budget (approval or inference deadline)."""

    code = "timed_out"
    detail = "The action timed out."


__all__ = [
    "ApprovalRequired",
    "AttemptLimitError",
    "CapabilityDenied",
    "DuplicateActionError",
    "EmployeeError",
    "EmployeeNotFound",
    "ExecutionCancelled",
    "ExecutionNotFound",
    "GuardError",
    "StaleTargetError",
    "StepFailed",
    "StepStopped",
    "StepTimedOut",
    "UnverifiedInputError",
]
