"""SQLite persistence for AI employees, executions, approvals and artifacts.

All writes go through one connection guarded by an ``RLock`` because an
execution runs on a background worker thread while API handlers read and
cancel it. Only fixed metadata is stored: step ``text`` bodies are never
persisted, and error details are fixed sentences, so the database and the
status API cannot echo credentials or upstream provider text.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from ultron.core.paths import get_config_dir
from ultron.security.file_utils import secure_create

EXEC_QUEUED = "queued"
EXEC_RUNNING = "running"
EXEC_AWAITING_APPROVAL = "awaiting_approval"
EXEC_COMPLETED = "completed"
EXEC_STOPPED = "stopped"
EXEC_CANCELLED = "cancelled"
EXEC_FAILED = "failed"

APPROVAL_APPROVED = "approved"
APPROVAL_DENIED = "denied"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


@dataclass(frozen=True)
class EmployeeRecord:
    id: str
    name: str
    role: str
    review_mode: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role,
            "review_mode": self.review_mode,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class ArtifactRecord:
    id: str
    execution_id: str
    idx: int
    kind: str
    filename: str
    path: str
    size: int
    sha256: str
    identity: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "execution_id": self.execution_id,
            "step_index": self.idx,
            "kind": self.kind,
            "filename": self.filename,
            "size": self.size,
            "sha256": self.sha256,
            "created_at": self.created_at,
        }


class EmployeeStore:
    """SQLite store for employee definitions and execution history."""

    def __init__(self, db_path: str = "") -> None:
        if not db_path:
            db_path = str(get_config_dir() / "employees.db")
        if db_path != ":memory:":
            secure_create(Path(db_path))
        self._db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _create_tables(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS employees (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    review_mode TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS executions (
                    id TEXT PRIMARY KEY,
                    employee_id TEXT NOT NULL,
                    task TEXT NOT NULL,
                    status TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    progress_json TEXT NOT NULL,
                    review_mode TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL DEFAULT '',
                    error_code TEXT NOT NULL DEFAULT '',
                    error_detail TEXT NOT NULL DEFAULT '',
                    total_steps INTEGER NOT NULL DEFAULT 0,
                    next_step INTEGER NOT NULL DEFAULT 0,
                    pending_index INTEGER
                );

                CREATE TABLE IF NOT EXISTS execution_steps (
                    execution_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    state TEXT NOT NULL,
                    detail_code TEXT NOT NULL DEFAULT '',
                    detail TEXT NOT NULL DEFAULT '',
                    verified INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (execution_id, idx)
                );

                CREATE TABLE IF NOT EXISTS approvals (
                    execution_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    decision TEXT NOT NULL,
                    decided_at TEXT NOT NULL,
                    PRIMARY KEY (execution_id, idx)
                );

                CREATE TABLE IF NOT EXISTS artifacts (
                    id TEXT PRIMARY KEY,
                    execution_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    path TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    identity TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    # -- Employees ------------------------------------------------------------

    def create_employee(
        self, *, name: str, role: str = "", review_mode: str = "all"
    ) -> EmployeeRecord:
        record = EmployeeRecord(
            id=_new_id("emp"),
            name=name,
            role=role,
            review_mode=review_mode,
            created_at=_now(),
        )
        with self._lock:
            self._conn.execute(
                "INSERT INTO employees (id, name, role, review_mode, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    record.id,
                    record.name,
                    record.role,
                    record.review_mode,
                    record.created_at,
                ),
            )
            self._conn.commit()
        return record

    def get_employee(self, employee_id: str) -> Optional[EmployeeRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, name, role, review_mode, created_at"
                " FROM employees WHERE id = ?",
                (employee_id,),
            ).fetchone()
        if row is None:
            return None
        return EmployeeRecord(
            id=row["id"],
            name=row["name"],
            role=row["role"],
            review_mode=row["review_mode"],
            created_at=row["created_at"],
        )

    def list_employees(self) -> list[EmployeeRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, role, review_mode, created_at"
                " FROM employees ORDER BY created_at, id"
            ).fetchall()
        return [
            EmployeeRecord(
                id=row["id"],
                name=row["name"],
                role=row["role"],
                review_mode=row["review_mode"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    # -- Executions -----------------------------------------------------------

    def create_execution(
        self,
        *,
        employee_id: str,
        task: str,
        review_mode: str,
        steps: list[dict[str, Any]],
    ) -> str:
        execution_id = _new_id("exec")
        now = _now()
        waiting = ["waiting" for _ in steps]
        progress = {
            "index": 0,
            "total": len(steps),
            "completed": 0,
            "running": False,
            "stopped": True,
            "outcome": "stopped",
            "states": list(waiting),
        }
        with self._lock:
            self._conn.execute(
                "INSERT INTO executions"
                " (id, employee_id, task, status, outcome, progress_json,"
                "  review_mode, created_at, updated_at, total_steps, next_step)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (
                    execution_id,
                    employee_id,
                    task,
                    EXEC_QUEUED,
                    "stopped",
                    json.dumps(progress),
                    review_mode,
                    now,
                    now,
                    len(steps),
                ),
            )
            for idx, step in enumerate(steps):
                self._conn.execute(
                    "INSERT INTO execution_steps"
                    " (execution_id, idx, action, state, detail_code, detail, verified)"
                    " VALUES (?, ?, ?, 'waiting', '', '', 0)",
                    (execution_id, idx, str(step.get("action", ""))),
                )
            self._conn.commit()
        return execution_id

    def update_execution(self, execution_id: str, **fields: Any) -> None:
        allowed = {
            "status",
            "outcome",
            "progress_json",
            "finished_at",
            "error_code",
            "error_detail",
            "next_step",
            "pending_index",
        }
        updates = {key: value for key, value in fields.items() if key in allowed}
        if not updates:
            return
        updates["updated_at"] = _now()
        assignments = ", ".join(f"{key} = ?" for key in updates)
        values = [updates[key] for key in updates]
        values.append(execution_id)
        with self._lock:
            self._conn.execute(
                f"UPDATE executions SET {assignments} WHERE id = ?",  # noqa: S608
                values,
            )
            self._conn.commit()

    def set_step_state(
        self,
        execution_id: str,
        idx: int,
        state: str,
        *,
        detail_code: str = "",
        detail: str = "",
        verified: bool = False,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE execution_steps SET state = ?, detail_code = ?,"
                " detail = ?, verified = ? WHERE execution_id = ? AND idx = ?",
                (state, detail_code, detail, int(verified), execution_id, idx),
            )
            self._conn.commit()

    def get_execution(self, execution_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM executions WHERE id = ?", (execution_id,)
            ).fetchone()
            if row is None:
                return None
            steps = self._conn.execute(
                "SELECT idx, action, state, detail_code, detail, verified"
                " FROM execution_steps WHERE execution_id = ? ORDER BY idx",
                (execution_id,),
            ).fetchall()
            approvals = self._conn.execute(
                "SELECT idx, decision, decided_at FROM approvals"
                " WHERE execution_id = ? ORDER BY idx",
                (execution_id,),
            ).fetchall()
            artifacts = self._conn.execute(
                "SELECT id, execution_id, idx, kind, filename, path, size,"
                " sha256, identity, created_at FROM artifacts"
                " WHERE execution_id = ? ORDER BY idx, created_at",
                (execution_id,),
            ).fetchall()
        return {
            "id": row["id"],
            "employee_id": row["employee_id"],
            "task": row["task"],
            "status": row["status"],
            "outcome": row["outcome"],
            "progress": json.loads(row["progress_json"]),
            "review_mode": row["review_mode"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "finished_at": row["finished_at"],
            "error_code": row["error_code"],
            "error_detail": row["error_detail"],
            "total_steps": row["total_steps"],
            "next_step": row["next_step"],
            "pending_index": row["pending_index"],
            "steps": [
                {
                    "index": step["idx"],
                    "action": step["action"],
                    "state": step["state"],
                    "detail_code": step["detail_code"],
                    "detail": step["detail"],
                    "verified": bool(step["verified"]),
                }
                for step in steps
            ],
            "approvals": [
                {
                    "index": approval["idx"],
                    "decision": approval["decision"],
                    "decided_at": approval["decided_at"],
                }
                for approval in approvals
            ],
            "artifacts": [
                ArtifactRecord(
                    id=artifact["id"],
                    execution_id=artifact["execution_id"],
                    idx=artifact["idx"],
                    kind=artifact["kind"],
                    filename=artifact["filename"],
                    path=artifact["path"],
                    size=artifact["size"],
                    sha256=artifact["sha256"],
                    identity=artifact["identity"],
                    created_at=artifact["created_at"],
                ).to_dict()
                for artifact in artifacts
            ],
        }

    def list_executions(
        self, employee_id: Optional[str] = None, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        bounded = max(1, min(int(limit), 200))
        with self._lock:
            if employee_id:
                rows = self._conn.execute(
                    "SELECT id FROM executions WHERE employee_id = ?"
                    " ORDER BY created_at DESC, id DESC LIMIT ?",
                    (employee_id, bounded),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id FROM executions"
                    " ORDER BY created_at DESC, id DESC LIMIT ?",
                    (bounded,),
                ).fetchall()
        executions = []
        for row in rows:
            record = self.get_execution(row["id"])
            if record is not None:
                executions.append(record)
        return executions

    def record_approval(self, execution_id: str, idx: int, decision: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO approvals"
                " (execution_id, idx, decision, decided_at) VALUES (?, ?, ?, ?)",
                (execution_id, idx, decision, _now()),
            )
            self._conn.commit()

    def approval_decision(self, execution_id: str, idx: int) -> Optional[str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT decision FROM approvals WHERE execution_id = ? AND idx = ?",
                (execution_id, idx),
            ).fetchone()
        return str(row["decision"]) if row is not None else None

    # -- Artifacts ------------------------------------------------------------

    def add_artifact(
        self,
        *,
        execution_id: str,
        idx: int,
        kind: str,
        filename: str,
        path: str,
        size: int,
        sha256: str,
        identity: str,
    ) -> ArtifactRecord:
        record = ArtifactRecord(
            id=_new_id("art"),
            execution_id=execution_id,
            idx=idx,
            kind=kind,
            filename=filename,
            path=path,
            size=size,
            sha256=sha256,
            identity=identity,
            created_at=_now(),
        )
        with self._lock:
            self._conn.execute(
                "INSERT INTO artifacts"
                " (id, execution_id, idx, kind, filename, path, size, sha256,"
                "  identity, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.id,
                    record.execution_id,
                    record.idx,
                    record.kind,
                    record.filename,
                    record.path,
                    record.size,
                    record.sha256,
                    record.identity,
                    record.created_at,
                ),
            )
            self._conn.commit()
        return record

    def get_artifact(self, artifact_id: str) -> Optional[ArtifactRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, execution_id, idx, kind, filename, path, size,"
                " sha256, identity, created_at FROM artifacts WHERE id = ?",
                (artifact_id,),
            ).fetchone()
        if row is None:
            return None
        return ArtifactRecord(
            id=row["id"],
            execution_id=row["execution_id"],
            idx=row["idx"],
            kind=row["kind"],
            filename=row["filename"],
            path=row["path"],
            size=row["size"],
            sha256=row["sha256"],
            identity=row["identity"],
            created_at=row["created_at"],
        )


__all__ = [
    "APPROVAL_APPROVED",
    "APPROVAL_DENIED",
    "ArtifactRecord",
    "EXEC_AWAITING_APPROVAL",
    "EXEC_CANCELLED",
    "EXEC_COMPLETED",
    "EXEC_FAILED",
    "EXEC_QUEUED",
    "EXEC_RUNNING",
    "EXEC_STOPPED",
    "EmployeeRecord",
    "EmployeeStore",
]
