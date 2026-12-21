"""AI-employee execution service: guarded steps, artifacts and status.

An employee execution runs its validated step list on a background worker.
Every step passes the review/capability policy (never hands-free), is claimed
by the duplicate-attempt guard, records progress (``running|verified|partial|
stopped``) in SQLite, and can pause for approval or be cancelled.

Step ``text`` bodies are kept in memory only and are never written to the
database or returned by the status API. Failures are recorded and returned as
fixed sentences, so provider text and credentials cannot leak through status.

Execution lifecycle: ``queued -> assigned -> running -> completed`` (or
``failed`` / ``timed_out`` / ``cancelled``; ``awaiting_approval`` pauses a
running execution). Assignment is an atomic compare-and-set in SQLite, and a
service-wide concurrency cap bounds active executions.

Built-in handlers (``inspect``, ``write_document``, …) are purely local. The
``ai_task`` handler is the separate path that dispatches through the real
inference engine under the deadline/rate-limit/capability/audit gates (see
:mod:`ultron.employees.employee_ai`).
"""

from __future__ import annotations

import hashlib
import logging
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from ultron.employees.employee_ai import (
    DEFAULT_AI_TASK_TIMEOUT_SECONDS,
    execute_ai_task,
)
from ultron.employees.employee_artifacts import (
    ArtifactValidationError,
    decode_png,
    screenshot_filename,
    validate_document_name,
    validate_email,
    verify_identity,
    write_artifact,
)
from ultron.employees.employee_errors import (
    ApprovalRequired,
    CapabilityDenied,
    EmployeeError,
    EmployeeNotFound,
    ExecutionCancelled,
    ExecutionNotFound,
    StepFailed,
    StepStopped,
    StepTimedOut,
)
from ultron.employees.employee_guard import (
    OUTCOME_RUNNING,
    OUTCOME_STOPPED,
    STEP_AWAITING_APPROVAL,
    STEP_FAILED,
    STEP_RUNNING,
    STEP_STOPPED,
    STEP_VERIFIED,
    Progress,
    StepGuard,
    StepSpec,
)
from ultron.employees.employee_policy import (
    DEFAULT_REVIEW_MODE,
    enforce_step_policy,
    evaluate_step,
    validate_review_mode,
)
from ultron.employees.employee_roles import EMPLOYEE_ROLES, role_by_profile
from ultron.employees.employee_steps import MAX_STEPS, parse_steps, step_to_dict
from ultron.employees.employee_store import (
    ACTIVE_STATUSES,
    APPROVAL_APPROVED,
    APPROVAL_DENIED,
    EXEC_AWAITING_APPROVAL,
    EXEC_CANCELLED,
    EXEC_COMPLETED,
    EXEC_FAILED,
    EXEC_RUNNING,
    EXEC_TIMED_OUT,
    EmployeeStore,
    StatusTransitionError,
)

logger = logging.getLogger(__name__)

DEFAULT_APPROVAL_TIMEOUT_SECONDS = 300.0
MAX_TASK_LENGTH = 2000
DEFAULT_MAX_CONCURRENT_EXECUTIONS = 8
MAX_CONCURRENT_EXECUTIONS_LIMIT = 64
_APPROVAL_POLL_SECONDS = 0.02

# Step handlers receive (step, run context) and return an optional artifact
# description dict: {"kind", "filename", "data": bytes, "folder"}.
StepHandler = Callable[[StepSpec, "_Run"], Optional[dict[str, Any]]]


@dataclass
class _Run:
    execution_id: str
    employee_id: str
    review_mode: str
    steps: list[StepSpec]
    employee_name: str = ""
    employee_role: str = ""
    guard: StepGuard = field(default_factory=StepGuard)
    approval_event: threading.Event = field(default_factory=threading.Event)
    approval_decision: Optional[str] = None
    approval_index: Optional[int] = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    thread: Optional[threading.Thread] = None
    finished: bool = False


class EmployeeService:
    """Owns employee definitions, execution workers and artifact reads."""

    def __init__(
        self,
        store: Optional[EmployeeStore] = None,
        *,
        capability_policy: Any = None,
        approval_timeout_seconds: float = DEFAULT_APPROVAL_TIMEOUT_SECONDS,
        handlers: Optional[dict[str, StepHandler]] = None,
        document_folder: str = "documents",
        engine: Any = None,
        model: str = "",
        rate_limiter: Any = None,
        audit_logger: Any = None,
        max_concurrent_executions: int = DEFAULT_MAX_CONCURRENT_EXECUTIONS,
        ai_task_timeout_seconds: float = DEFAULT_AI_TASK_TIMEOUT_SECONDS,
    ) -> None:
        self.store = store if store is not None else EmployeeStore()
        self._owns_store = store is None
        self.capability_policy = capability_policy
        self._approval_timeout = float(approval_timeout_seconds)
        self._document_folder = document_folder
        self.engine = engine
        self.model = model
        self.rate_limiter = rate_limiter
        self.audit_logger = audit_logger
        self._max_concurrent = max(
            1,
            min(
                int(max_concurrent_executions),
                MAX_CONCURRENT_EXECUTIONS_LIMIT,
            ),
        )
        self._ai_task_timeout = max(float(ai_task_timeout_seconds), 0.01)
        self._lock = threading.RLock()
        self._runs: dict[str, _Run] = {}
        # Built-in local handlers. These never call a model provider.
        self._handlers: dict[str, StepHandler] = {
            "inspect": self._handle_inspect,
            "wait": self._handle_wait,
            "write_document": self._handle_write_document,
            "save_screenshot": self._handle_save_screenshot,
            "draft_email": self._handle_draft_email,
            "open": self._handle_open,
            "focus": self._handle_focus,
        }
        if handlers:
            self._handlers.update(handlers)
        # Engine-executed handler, registered separately so the built-in map
        # stays purely local.
        self._ai_handlers: dict[str, StepHandler] = {
            "ai_task": self._handle_ai_task,
        }

    # -- lifecycle ------------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            runs = list(self._runs.values())
        for run in runs:
            run.guard.cancel.cancel()
            if run.thread is not None and run.thread.is_alive():
                run.thread.join(timeout=2.0)
        if self._owns_store:
            self.store.close()

    def create_employee(
        self,
        *,
        name: str,
        role: str = "",
        review_mode: str = DEFAULT_REVIEW_MODE,
        profile: str = "",
    ) -> dict[str, Any]:
        cleaned_name = (name or "").strip()
        if not cleaned_name or len(cleaned_name) > 80:
            raise EmployeeError("Employee name is required.", code="invalid_name")
        cleaned_role = (role or "").strip()
        if len(cleaned_role) > 200:
            raise EmployeeError("Invalid role.", code="invalid_role")
        cleaned_profile = (profile or "").strip()
        if cleaned_profile and (
            len(cleaned_profile) > 80 or role_by_profile(cleaned_profile) is None
        ):
            raise EmployeeError("Unknown employee profile.", code="invalid_profile")
        mode = validate_review_mode(review_mode or DEFAULT_REVIEW_MODE)
        from ultron.employees.employee_store import ProfileConflictError

        try:
            return self.store.create_employee(
                name=cleaned_name,
                role=cleaned_role,
                review_mode=mode,
                profile=cleaned_profile,
            ).to_dict()
        except ProfileConflictError:
            raise EmployeeError(
                "An employee already uses this profile.", code="invalid_profile"
            ) from None

    def seed_role_profiles(self) -> list[dict[str, Any]]:
        """Ensure the ten built-in role profiles exist; idempotent.

        Seeding is keyed by the fixed ``profile`` id, so calling this on a
        database that already holds employees (including 50–100 custom ones)
        only inserts the missing built-in roles and never duplicates or
        rewrites a user's employee.
        """
        from ultron.employees.employee_store import ProfileConflictError

        created: list[dict[str, Any]] = []
        for role in EMPLOYEE_ROLES:
            existing = self.store.find_employee_by_profile(role.profile)
            if existing is not None:
                continue
            try:
                created.append(
                    self.store.create_employee(
                        name=role.name,
                        role=role.role,
                        review_mode=role.review_mode,
                        profile=role.profile,
                    ).to_dict()
                )
            except ProfileConflictError:
                # Another seeder inserted this profile first; it exists now.
                continue
        return created

    def list_employees(self) -> list[dict[str, Any]]:
        return [record.to_dict() for record in self.store.list_employees()]

    def get_employee(self, employee_id: str) -> dict[str, Any]:
        record = self.store.get_employee(employee_id)
        if record is None:
            raise EmployeeNotFound()
        return record.to_dict()

    # -- executions -----------------------------------------------------------

    def start_execution(
        self, employee_id: str, *, task: str, steps: Any
    ) -> dict[str, Any]:
        """Validate and start one employee execution; returns its snapshot."""
        employee = self.store.get_employee(employee_id)
        if employee is None:
            raise EmployeeNotFound()
        mode = validate_review_mode(employee.review_mode)
        if not isinstance(task, str) or not task.strip():
            raise EmployeeError("Task is required.", code="invalid_task")
        if len(task) > MAX_TASK_LENGTH:
            raise EmployeeError("Task is too long.", code="invalid_task")
        parsed = parse_steps(steps)
        with self._lock:
            if self.store.count_active_executions() >= self._max_concurrent:
                raise EmployeeError(
                    "Too many executions are already running. Try again later.",
                    code="capacity_exceeded",
                )
            execution_id = self.store.create_execution(
                employee_id=employee_id,
                task=task.strip(),
                review_mode=mode,
                steps=[step_to_dict(step) for step in parsed],
            )
            run = _Run(
                execution_id=execution_id,
                employee_id=employee_id,
                review_mode=mode,
                steps=parsed,
                employee_name=employee.name,
                employee_role=employee.role,
            )
            self._runs[execution_id] = run
        thread = threading.Thread(
            target=self._run,
            args=(run,),
            name=f"employee-exec-{execution_id}",
            daemon=True,
        )
        run.thread = thread
        thread.start()
        return self.get_execution(execution_id)

    def get_execution(self, execution_id: str) -> dict[str, Any]:
        record = self.store.get_execution(execution_id)
        if record is None:
            raise ExecutionNotFound()
        record["max_steps"] = MAX_STEPS
        record["approval_required_index"] = record.get("pending_index")
        return record

    def list_executions(
        self, employee_id: Optional[str] = None, *, limit: int = 50
    ) -> dict[str, Any]:
        if employee_id and self.store.get_employee(employee_id) is None:
            raise EmployeeNotFound()
        executions = self.store.list_executions(employee_id, limit=limit)
        return {"executions": executions, "count": len(executions)}

    def cancel_execution(self, execution_id: str) -> dict[str, Any]:
        """Request cancellation; the worker stops at the next check point."""
        record = self.store.get_execution(execution_id)
        if record is None:
            raise ExecutionNotFound()
        with self._lock:
            run = self._runs.get(execution_id)
        if run is not None:
            run.guard.cancel.cancel()
            run.approval_event.set()
            thread = run.thread
            if thread is not None and thread.is_alive():
                # Let the worker record the cancellation before returning so
                # the response shows the final state when it can.
                thread.join(timeout=2.0)
        else:
            # No live worker (process restarted or already finished): an
            # active record (queued, assigned, running or paused) can still be
            # cancelled safely. A queued row transitions directly to
            # cancelled; assigned/running/paused rows too. The single-statement
            # WHERE-clause check in the store makes this race-free.
            if record["status"] in ACTIVE_STATUSES:
                try:
                    self.store.update_execution(
                        execution_id,
                        status=EXEC_CANCELLED,
                        outcome=OUTCOME_STOPPED,
                        finished_at=_now(),
                        error_code="cancelled",
                        error_detail="Execution cancelled.",
                        pending_index=None,
                    )
                except StatusTransitionError:
                    pass
        return self.get_execution(execution_id)

    def decide_approval(
        self, execution_id: str, idx: int, *, decision: str
    ) -> dict[str, Any]:
        if decision not in {APPROVAL_APPROVED, APPROVAL_DENIED}:
            raise EmployeeError("Invalid approval decision.", code="invalid_decision")
        record = self.store.get_execution(execution_id)
        if record is None:
            raise ExecutionNotFound()
        if record["status"] != EXEC_AWAITING_APPROVAL:
            raise EmployeeError(
                "This step is not waiting for approval.",
                code="not_awaiting_approval",
            )
        if idx < 0 or idx >= record["total_steps"]:
            raise EmployeeError("Invalid approval step.", code="invalid_step")
        if record["pending_index"] != idx:
            raise EmployeeError(
                "This step is not waiting for approval.",
                code="not_awaiting_approval",
            )
        if self.store.approval_decision(execution_id, idx) is not None:
            raise EmployeeError(
                "A decision was already recorded for this step.",
                code="approval_already_decided",
            )
        self.store.record_approval(execution_id, idx, decision)
        with self._lock:
            run = self._runs.get(execution_id)
        if run is not None:
            with run.lock:
                if run.approval_index == idx:
                    run.approval_decision = decision
                    run.approval_event.set()
        return self.get_execution(execution_id)

    # -- workers --------------------------------------------------------------

    def _transition(self, execution_id: str, **fields: Any) -> bool:
        """Apply a lifecycle transition; return ``False`` if it was stale.

        A concurrent cancel (or any other terminal transition) may have moved
        the execution first. That is not an error for the worker — it simply
        stops writing status to a finished execution.
        """
        try:
            self.store.update_execution(execution_id, **fields)
            return True
        except StatusTransitionError:
            logger.debug(
                "employee execution %s skipped stale status update", execution_id
            )
            return False

    def _run(self, run: _Run) -> None:
        execution_id = run.execution_id
        progress = Progress(len(run.steps))
        try:
            # Atomic compare-and-set: only one worker can move a queued
            # execution to ``assigned``. A second worker, thread or process
            # sees the row already claimed and exits without doing the work.
            claimed = self.store.claim_queued_execution(
                execution_id, claimed_by=run.thread.name if run.thread else ""
            )
            if not claimed:
                return
            if not self._transition(
                execution_id,
                status=EXEC_RUNNING,
                outcome=OUTCOME_RUNNING,
                progress_json=_json(progress.snapshot()),
                next_step=0,
            ):
                return
            for idx, step in enumerate(run.steps):
                if run.guard.cancel.cancelled:
                    break
                self.store.update_execution(execution_id, next_step=idx)
                snapshot = progress.mark(idx, STEP_RUNNING)
                if not self._persist(run, progress, snapshot, EXEC_RUNNING):
                    return
                self.store.set_step_state(execution_id, idx, STEP_RUNNING)

                decision = evaluate_step(
                    step,
                    review_mode=run.review_mode,
                    capability_policy=self.capability_policy,
                    agent_id=f"employee:{run.employee_id}",
                )
                if not decision.allowed:
                    self._fail_step(run, progress, idx, CapabilityDenied())
                    return
                if decision.requires_approval:
                    if not self._await_approval(run, progress, idx):
                        if run.guard.cancel.cancelled:
                            self._finish_cancelled(run, progress)
                        return
                if run.guard.attempts.unknown:
                    self._stop_run(run, progress, idx, "unverified_input")
                    return
                try:
                    artifact = self._execute_step(run, idx, step)
                except ExecutionCancelled:
                    self._finish_cancelled(run, progress)
                    return
                except EmployeeError as exc:
                    self._fail_step(run, progress, idx, exc)
                    return
                except Exception:  # noqa: BLE001 - fixed detail, never raw text
                    logger.warning(
                        "employee execution %s step %s failed", execution_id, idx
                    )
                    self._fail_step(run, progress, idx, StepFailed())
                    return
                if artifact is not None:
                    try:
                        self._save_artifact(run, idx, artifact)
                    except EmployeeError as exc:
                        self._fail_step(run, progress, idx, exc)
                        return
                    except OSError:
                        logger.warning(
                            "employee execution %s step %s could not save artifact",
                            execution_id,
                            idx,
                        )
                        self._fail_step(
                            run,
                            progress,
                            idx,
                            EmployeeError(
                                "Could not save the artifact.", code="invalid_artifact"
                            ),
                        )
                        return
                snapshot = progress.mark(idx, STEP_VERIFIED)
                self.store.set_step_state(
                    execution_id, idx, STEP_VERIFIED, verified=True
                )
                if not self._persist(run, progress, snapshot, EXEC_RUNNING):
                    return

            if run.guard.cancel.cancelled:
                self._finish_cancelled(run, progress)
                return
            snapshot = progress.snapshot()
            self._transition(
                execution_id,
                status=EXEC_COMPLETED,
                outcome=snapshot["outcome"],
                progress_json=_json(snapshot),
                finished_at=_now(),
                error_code="",
                error_detail="",
                pending_index=None,
            )
        except Exception:  # noqa: BLE001 - fixed detail, never raw exception text
            logger.warning("employee execution %s failed unexpectedly", execution_id)
            snapshot = progress.snapshot()
            self._transition(
                execution_id,
                status=EXEC_FAILED,
                outcome=OUTCOME_STOPPED,
                progress_json=_json(snapshot),
                finished_at=_now(),
                error_code="execution_failed",
                error_detail="Execution failed.",
                pending_index=None,
            )
        finally:
            run.finished = True
            with self._lock:
                self._runs.pop(execution_id, None)

    def _await_approval(self, run: _Run, progress: Progress, idx: int) -> bool:
        """Pause for explicit approval; return ``True`` only when approved."""
        execution_id = run.execution_id
        with run.lock:
            run.approval_decision = None
            run.approval_index = idx
            run.approval_event.clear()
        snapshot = progress.mark(idx, STEP_AWAITING_APPROVAL)
        self.store.set_step_state(
            execution_id,
            idx,
            STEP_AWAITING_APPROVAL,
            detail_code="approval_required",
            detail="Paused. Waiting for approval.",
        )
        self._persist(
            run, progress, snapshot, EXEC_AWAITING_APPROVAL, pending_index=idx
        )
        deadline = time.monotonic() + self._approval_timeout
        while True:
            if run.guard.cancel.cancelled:
                return False
            if run.approval_event.wait(timeout=_APPROVAL_POLL_SECONDS):
                break
            decision = self.store.approval_decision(execution_id, idx)
            if decision is not None:
                with run.lock:
                    run.approval_decision = decision
                break
            if time.monotonic() >= deadline:
                self._stop_step(
                    run,
                    progress,
                    idx,
                    detail_code="approval_timeout",
                    detail="Approval was not given. Execution timed out.",
                )
                self._transition(
                    execution_id,
                    status=EXEC_TIMED_OUT,
                    outcome=progress.snapshot()["outcome"],
                    progress_json=_json(progress.snapshot()),
                    finished_at=_now(),
                    error_code="approval_timeout",
                    error_detail="Approval was not given. Execution timed out.",
                    pending_index=None,
                )
                return False
        with run.lock:
            decision = run.approval_decision
        if run.guard.cancel.cancelled:
            return False
        if decision != APPROVAL_APPROVED:
            self._stop_step(
                run,
                progress,
                idx,
                detail_code="approval_denied",
                detail="The step was not approved. Execution stopped.",
            )
            self._transition(
                execution_id,
                status=EXEC_FAILED,
                outcome=progress.snapshot()["outcome"],
                progress_json=_json(progress.snapshot()),
                finished_at=_now(),
                error_code="approval_denied",
                error_detail="The step was not approved. Execution stopped.",
                pending_index=None,
            )
            return False
        try:
            enforce_step_policy(
                evaluate_step(
                    run.steps[idx],
                    review_mode=run.review_mode,
                    capability_policy=self.capability_policy,
                    agent_id=f"employee:{run.employee_id}",
                ),
                approved=True,
            )
        except ApprovalRequired:
            return False
        # Resume the run: awaiting_approval -> running.
        self._persist(
            run,
            progress,
            progress.snapshot(),
            EXEC_RUNNING,
            pending_index=None,
        )
        return True

    def _execute_step(
        self, run: _Run, idx: int, step: StepSpec
    ) -> Optional[dict[str, Any]]:
        run.guard.require_not_cancelled()
        run.guard.attempts.claim(step)
        handler = self._handlers.get(step.action) or self._ai_handlers.get(step.action)
        if handler is None:
            raise StepStopped(
                "No handler is configured for this action.",
                code="action_unavailable",
            )
        result = handler(step, run)
        run.guard.require_not_cancelled()
        return result

    # -- built-in step handlers ----------------------------------------------

    def _handle_inspect(self, step: StepSpec, run: _Run) -> None:  # noqa: ARG002
        return None

    def _handle_wait(self, step: StepSpec, run: _Run) -> None:  # noqa: ARG002
        return None

    def _handle_open(self, step: StepSpec, run: _Run) -> None:  # noqa: ARG002
        return None

    def _handle_focus(self, step: StepSpec, run: _Run) -> None:  # noqa: ARG002
        return None

    def _handle_write_document(self, step: StepSpec, run: _Run) -> dict[str, Any]:
        filename = validate_document_name(step.target or "document.md")
        body = step.text
        if not body.strip():
            raise EmployeeError("Document text is required.", code="invalid_step")
        data = body.encode("utf-8")
        return {
            "kind": "document",
            "filename": filename,
            "folder": self._document_folder,
            "data": data,
        }

    def _handle_save_screenshot(self, step: StepSpec, run: _Run) -> dict[str, Any]:
        raw = decode_png(step.text)
        suffix = secrets.token_hex(3)
        filename = step.target or screenshot_filename(suffix=suffix)
        if "/" in filename or "\\" in filename or not filename.lower().endswith(".png"):
            raise ArtifactValidationError("Invalid screenshot.")
        return {
            "kind": "screenshot",
            "filename": filename,
            "folder": "pictures",
            "data": raw,
        }

    def _handle_draft_email(self, step: StepSpec, run: _Run) -> dict[str, Any]:
        recipient = validate_email(step.target)
        subject = "Draft email"
        if not step.text.strip():
            raise EmployeeError("Email text is required.", code="invalid_step")
        digest = hashlib.sha256(
            f"{recipient}\n{step.text}".encode("utf-8")
        ).hexdigest()[:8]
        return {
            "kind": "email_draft",
            "filename": f"email-draft-{digest}.json",
            "folder": self._document_folder,
            "data": _json(
                {
                    "recipient": recipient,
                    "subject": subject,
                    "chars": len(step.text),
                    "status": "draft",
                }
            ).encode("utf-8"),
        }

    # -- engine-executed handler (separate from built-in local handlers) -----

    def _handle_ai_task(self, step: StepSpec, run: _Run) -> dict[str, Any]:
        """Dispatch one ``ai_task`` step through the real inference engine.

        This runs after the step already passed the capability and review
        policy. The call is bounded by the inference deadline, rate limited
        per employee identity, audited, and its failure detail is a fixed
        sentence (never raw provider text).
        """
        prompt = step.text
        if not prompt.strip():
            raise EmployeeError("AI task prompt is required.", code="invalid_step")
        filename = validate_document_name(step.target or "ai-output.md")
        content = execute_ai_task(
            self.engine,
            model=self.model,
            employee_id=run.employee_id,
            employee_name=run.employee_name,
            employee_role=run.employee_role,
            prompt=prompt,
            timeout_seconds=self._ai_task_timeout,
            rate_limiter=self.rate_limiter,
            audit_logger=self.audit_logger,
            cancel_wait=run.guard.cancel.wait,
        )
        return {
            "kind": "ai_output",
            "filename": filename,
            "folder": self._document_folder,
            "data": content.encode("utf-8"),
        }

    # -- persistence helpers --------------------------------------------------

    def _save_artifact(self, run: _Run, idx: int, artifact: dict[str, Any]) -> None:
        path, identity = write_artifact(
            artifact["folder"], artifact["filename"], artifact["data"]
        )
        data = artifact["data"]
        self.store.add_artifact(
            execution_id=run.execution_id,
            idx=idx,
            kind=str(artifact["kind"]),
            filename=path.name,
            path=str(path),
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            identity=_identity_stamp(identity),
        )

    def _persist(
        self,
        run: _Run,
        progress: Progress,
        snapshot: dict[str, Any],
        status: str,
        *,
        pending_index: Optional[int] = None,
    ) -> bool:
        fields: dict[str, Any] = {
            "status": status,
            "outcome": snapshot["outcome"],
            "progress_json": _json(snapshot),
            "pending_index": pending_index,
        }
        return self._transition(run.execution_id, **fields)

    def _finish_cancelled(self, run: _Run, progress: Progress) -> None:
        execution_id = run.execution_id
        for idx, state in enumerate(list(progress.states)):
            if state in {"waiting", STEP_RUNNING, STEP_AWAITING_APPROVAL}:
                progress.mark(idx, STEP_STOPPED)
                self.store.set_step_state(
                    execution_id,
                    idx,
                    STEP_STOPPED,
                    detail_code="cancelled",
                    detail="Execution cancelled.",
                )
        snapshot = progress.snapshot()
        self._transition(
            execution_id,
            status=EXEC_CANCELLED,
            outcome=OUTCOME_STOPPED,
            progress_json=_json(snapshot),
            finished_at=_now(),
            error_code="cancelled",
            error_detail="Execution cancelled.",
            pending_index=None,
        )

    def _fail_step(
        self, run: _Run, progress: Progress, idx: int, exc: EmployeeError
    ) -> None:
        code = exc.code
        detail = exc.detail
        progress.mark(idx, STEP_FAILED)
        self.store.set_step_state(
            run.execution_id, idx, STEP_FAILED, detail_code=code, detail=detail
        )
        snapshot = progress.snapshot()
        terminal = EXEC_TIMED_OUT if isinstance(exc, StepTimedOut) else EXEC_FAILED
        self._transition(
            run.execution_id,
            status=terminal,
            outcome=snapshot["outcome"],
            progress_json=_json(snapshot),
            finished_at=_now(),
            error_code=code,
            error_detail=detail,
            pending_index=None,
        )

    def _stop_step(
        self,
        run: _Run,
        progress: Progress,
        idx: int,
        *,
        detail_code: str,
        detail: str,
    ) -> None:
        progress.mark(idx, STEP_STOPPED)
        self.store.set_step_state(
            run.execution_id, idx, STEP_STOPPED, detail_code=detail_code, detail=detail
        )

    def _stop_run(self, run: _Run, progress: Progress, idx: int, code: str) -> None:
        detail = "Execution stopped."
        self._stop_step(run, progress, idx, detail_code=code, detail=detail)
        snapshot = progress.snapshot()
        self._transition(
            run.execution_id,
            status=EXEC_FAILED,
            outcome=snapshot["outcome"],
            progress_json=_json(snapshot),
            finished_at=_now(),
            error_code=code,
            error_detail=detail,
            pending_index=None,
        )

    # -- artifact reads -------------------------------------------------------

    def read_artifact(self, artifact_id: str) -> dict[str, Any]:
        """Verify an artifact file is unchanged and return its metadata + data."""
        record = self.store.get_artifact(artifact_id)
        if record is None:
            raise EmployeeError("Artifact not found", code="artifact_not_found")
        path = Path(record.path)
        expected = _parse_identity(record.identity)
        try:
            verify_identity(path, expected)
        except ArtifactValidationError as exc:
            raise EmployeeError(
                "File missing or changed. Select it again.",
                code="artifact_changed",
            ) from exc
        if record.kind not in {"document", "email_draft", "ai_output"}:
            raise EmployeeError(
                "Artifact content is not readable here.", code="artifact_unreadable"
            )
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise EmployeeError(
                "File missing or changed. Select it again.",
                code="artifact_changed",
            ) from exc
        if len(data) > 1_048_576:
            raise EmployeeError("Artifact is too large.", code="artifact_too_large")
        return {
            "id": record.id,
            "execution_id": record.execution_id,
            "kind": record.kind,
            "filename": record.filename,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "content": data.decode("utf-8", errors="replace"),
        }


def _now() -> str:
    from ultron.employees.employee_store import _now as store_now

    return store_now()


def _json(payload: Any) -> str:
    import json

    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _identity_stamp(identity: Any) -> str:
    parts = (
        identity.device,
        identity.inode,
        identity.size,
        identity.mtime_ns,
        identity.ctime_ns,
    )
    return ":".join(str(part) for part in parts)


def _parse_identity(stamp: str) -> Any:
    from ultron.employees.employee_artifacts import FileIdentity

    parts = stamp.split(":")
    if len(parts) != 5:
        raise ArtifactValidationError("File missing or changed. Select it again.")
    try:
        device, inode, size, mtime_ns, ctime_ns = (int(part) for part in parts)
    except ValueError as exc:
        raise ArtifactValidationError(
            "File missing or changed. Select it again."
        ) from exc
    return FileIdentity(
        device=device, inode=inode, size=size, mtime_ns=mtime_ns, ctime_ns=ctime_ns
    )


# Module-level default service used by the FastAPI router. Tests can replace
# it with ``set_service`` and restore with ``reset_service``.
_service: Optional[EmployeeService] = None
_service_lock = threading.Lock()


def get_service() -> EmployeeService:
    global _service
    with _service_lock:
        if _service is None:
            _service = EmployeeService()
        return _service


def set_service(service: Optional[EmployeeService]) -> Optional[EmployeeService]:
    global _service
    with _service_lock:
        previous = _service
        _service = service
        return previous


def reset_service() -> None:
    global _service
    with _service_lock:
        if _service is not None:
            try:
                _service.close()
            except Exception:  # noqa: BLE001
                logger.debug("employee service close failed", exc_info=True)
        _service = None


__all__ = [
    "DEFAULT_APPROVAL_TIMEOUT_SECONDS",
    "EmployeeService",
    "MAX_TASK_LENGTH",
    "get_service",
    "reset_service",
    "set_service",
]
