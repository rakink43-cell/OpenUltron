"""FastAPI routes for AI employees, executions, approvals and artifacts.

Every body model forbids unknown fields, so a client (or a model) cannot pass
an ``approved``/``reviewed`` flag to bypass the review gate; approval only
comes through the explicit decision endpoint for a step that is already
waiting. Errors are fixed sentences mapped to stable status codes.

Execution and artifact routes are declared before the ``/{employee_id}``
routes so static path segments (``executions``, ``artifacts``) are never
captured as an employee id.
"""

from __future__ import annotations

from typing import Any, List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ultron.employees.employee_errors import (
    ApprovalRequired,
    CapabilityDenied,
    EmployeeError,
    EmployeeNotFound,
    ExecutionNotFound,
)
from ultron.employees.employee_service import EmployeeService, get_service

router = APIRouter(prefix="/v1/employees", tags=["employees"])

_STATUS_BY_CODE = {
    "employee_not_found": 404,
    "execution_not_found": 404,
    "artifact_not_found": 404,
    "capability_denied": 403,
    "invalid_step": 400,
    "invalid_name": 400,
    "invalid_role": 400,
    "invalid_task": 400,
    "invalid_review_mode": 400,
    "invalid_decision": 400,
    "invalid_artifact": 400,
    "not_awaiting_approval": 409,
    "approval_already_decided": 409,
    "approval_required": 409,
    "artifact_unreadable": 415,
    "artifact_too_large": 413,
}


def _service(request: Request) -> EmployeeService:
    service = getattr(request.app.state, "employee_service", None)
    if isinstance(service, EmployeeService):
        return service
    return get_service()


def _error_status(exc: EmployeeError) -> int:
    if isinstance(exc, EmployeeNotFound):
        return 404
    if isinstance(exc, ExecutionNotFound):
        return 404
    if isinstance(exc, CapabilityDenied):
        return 403
    if isinstance(exc, ApprovalRequired):
        return 409
    return _STATUS_BY_CODE.get(exc.code, 400)


def _raise_http(exc: EmployeeError) -> HTTPException:
    return HTTPException(
        status_code=_error_status(exc),
        detail={"code": exc.code, "message": exc.detail},
    )


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EmployeeCreateBody(_StrictModel):
    name: str = Field(min_length=1, max_length=80)
    role: str = Field(default="", max_length=200)
    review_mode: str = Field(default="all")


class ExecutionCreateBody(_StrictModel):
    task: str = Field(min_length=1, max_length=2000)
    steps: List[dict[str, Any]] = Field(min_length=1, max_length=8)


class ApprovalBody(_StrictModel):
    decision: str

    @field_validator("decision")
    @classmethod
    def _valid_decision(cls, value: str) -> str:
        if value not in {"approved", "denied"}:
            raise ValueError("decision must be approved or denied")
        return value


@router.get("")
def list_employees(request: Request) -> dict[str, Any]:
    service = _service(request)
    employees = service.list_employees()
    return {"employees": employees, "count": len(employees)}


@router.post("", status_code=201)
def create_employee(body: EmployeeCreateBody, request: Request) -> dict[str, Any]:
    service = _service(request)
    try:
        return service.create_employee(
            name=body.name, role=body.role, review_mode=body.review_mode
        )
    except EmployeeError as exc:
        raise _raise_http(exc) from None


# -- Execution and artifact routes (declared before /{employee_id}) ----------


@router.get("/executions/{execution_id}")
def get_execution(execution_id: str, request: Request) -> dict[str, Any]:
    service = _service(request)
    try:
        return service.get_execution(execution_id)
    except EmployeeError as exc:
        raise _raise_http(exc) from None


@router.post("/executions/{execution_id}/cancel")
def cancel_execution(execution_id: str, request: Request) -> dict[str, Any]:
    service = _service(request)
    try:
        return service.cancel_execution(execution_id)
    except EmployeeError as exc:
        raise _raise_http(exc) from None


@router.post("/executions/{execution_id}/approvals/{idx}")
def decide_approval(
    execution_id: str, idx: int, body: ApprovalBody, request: Request
) -> dict[str, Any]:
    service = _service(request)
    try:
        return service.decide_approval(execution_id, idx, decision=body.decision)
    except EmployeeError as exc:
        raise _raise_http(exc) from None


@router.get("/artifacts/{artifact_id}")
def get_artifact(artifact_id: str, request: Request) -> dict[str, Any]:
    service = _service(request)
    try:
        return service.read_artifact(artifact_id)
    except EmployeeError as exc:
        raise _raise_http(exc) from None


@router.get("/artifacts/{artifact_id}/download")
def download_artifact(artifact_id: str, request: Request) -> FileResponse:
    service = _service(request)
    try:
        record = service.store.get_artifact(artifact_id)
        if record is None:
            raise EmployeeError("Artifact not found", code="artifact_not_found")
        service.read_artifact(artifact_id)
    except EmployeeError as exc:
        raise _raise_http(exc) from None
    return FileResponse(
        path=record.path,
        filename=record.filename,
        media_type="text/plain; charset=utf-8",
        headers={"X-Content-Type-Options": "nosniff"},
    )


# -- Employee-scoped routes ---------------------------------------------------


@router.get("/{employee_id}")
def get_employee(employee_id: str, request: Request) -> dict[str, Any]:
    service = _service(request)
    try:
        return service.get_employee(employee_id)
    except EmployeeError as exc:
        raise _raise_http(exc) from None


@router.get("/{employee_id}/executions")
def list_employee_executions(
    employee_id: str, request: Request, limit: int = 50
) -> dict[str, Any]:
    service = _service(request)
    try:
        return service.list_executions(employee_id, limit=limit)
    except EmployeeError as exc:
        raise _raise_http(exc) from None


@router.post("/{employee_id}/executions", status_code=201)
def start_execution(
    employee_id: str, body: ExecutionCreateBody, request: Request
) -> dict[str, Any]:
    service = _service(request)
    try:
        return service.start_execution(employee_id, task=body.task, steps=body.steps)
    except EmployeeError as exc:
        raise _raise_http(exc) from None


__all__ = ["router"]
