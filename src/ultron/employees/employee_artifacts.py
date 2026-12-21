"""Validation of real execution outputs (artifacts) for AI employees.

Ports the validation concepts from ``task-files.js`` (audited in
``docs/jiwa-audit.md``): file names are names only (no path separators or
control characters), files are regular files and never symlinks, an identity
stamp detects replacement before use, screenshot bytes must carry the PNG
magic number, artifact folders come from a fixed allow-list, and email
targets must be a single complete address.
"""

from __future__ import annotations

import base64
import binascii
import os
import re
import stat
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ultron.employees.employee_errors import EmployeeError

ALLOWED_FOLDERS = ("pictures", "documents", "downloads", "desktop")

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MAX_ARTIFACT_BYTES = 10 * 1024 * 1024
MAX_NAME_LENGTH = 200
MAX_EMAIL_LENGTH = 254

_EMAIL_RE = re.compile(
    r"^[a-z0-9][a-z0-9._%+-]*@[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,63}$",
    re.IGNORECASE,
)
_BAD_FILENAME_RE = re.compile(r"[/\\:*?\"<>|]|[\x00-\x1f\x7f]")
_RESERVED_NAMES = frozenset(
    {"con", "prn", "aux", "nul", "com1", "com2", "lpt1", "lpt2"}
)


class ArtifactValidationError(EmployeeError):
    """Artifact input failed a fixed validation rule."""

    code = "invalid_artifact"
    detail = "Invalid artifact."


def validate_folder(folder: str) -> str:
    """Allow only ``choose`` or a fixed safe folder name."""
    if folder == "choose" or folder in ALLOWED_FOLDERS:
        return folder
    raise ArtifactValidationError(
        "Use choose, pictures, documents, downloads or desktop."
    )


def validate_filename(name: str) -> str:
    """Validate a bare file name; reject paths, control chars and traversal."""
    if not isinstance(name, str):
        raise ArtifactValidationError("Choose a file by name, not a path.")
    if (
        not name
        or len(name) > MAX_NAME_LENGTH
        or name.strip() != name
        or name.startswith(".")
        or name.endswith((".", " "))
        or _BAD_FILENAME_RE.search(name)
        or ".." in name
    ):
        raise ArtifactValidationError("Choose a file by name, not a path.")
    stem = name.split(".", 1)[0].lower()
    if stem in _RESERVED_NAMES:
        raise ArtifactValidationError("Choose a file by name, not a path.")
    return name


def validate_email(email: str) -> str:
    """Validate one complete email address."""
    if (
        not isinstance(email, str)
        or len(email) > MAX_EMAIL_LENGTH
        or not _EMAIL_RE.match(email)
    ):
        raise ArtifactValidationError("Specify one complete email address.")
    return email


def validate_document_name(name: str) -> str:
    """Validate the base name of a generated document (adds ``.md`` if bare)."""
    base = validate_filename(name)
    if "." not in base:
        base = f"{base}.md"
    if len(base) > MAX_NAME_LENGTH:
        raise ArtifactValidationError("Choose a file by name, not a path.")
    return base


def resolve_artifact_path(folder_name: str, filename: str) -> Path:
    """Resolve *filename* inside the home folder for *folder_name*.

    Both components are validated first and the resolved path must stay
    directly inside the folder, so traversal and symlinked parents cannot
    escape it.
    """
    folder = validate_folder(folder_name)
    if folder == "choose":
        raise ArtifactValidationError("Choose a folder first.")
    name = validate_filename(filename)
    base = (Path.home() / folder).resolve()
    candidate = (base / name).resolve()
    if candidate.parent != base:
        raise ArtifactValidationError("Choose a file by name, not a path.")
    return candidate


@dataclass(frozen=True)
class FileIdentity:
    """Identity stamp used to detect file replacement before use."""

    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    def matches(self, other: "FileIdentity") -> bool:
        return self == other


class ArtifactValidationErrorWithReason(ArtifactValidationError):
    """Artifact error carrying a machine reason code."""

    def __init__(self, detail: str, *, reason: str) -> None:
        super().__init__(detail)
        self.reason = reason


def file_identity(path: Path) -> FileIdentity:
    """Return the identity stamp of regular file *path*.

    Symlinks are rejected via ``lstat`` so a link cannot masquerade as the
    selected regular file.
    """
    try:
        info = os.lstat(path)
    except FileNotFoundError as exc:
        raise ArtifactValidationErrorWithReason(
            "File missing or changed. Select it again.", reason="missing"
        ) from exc
    except OSError as exc:
        raise ArtifactValidationErrorWithReason(
            "File missing or changed. Select it again.", reason="unreadable"
        ) from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise ArtifactValidationError("Select a regular file.")
    return FileIdentity(
        device=int(getattr(info, "st_dev", 0)),
        inode=int(getattr(info, "st_ino", 0)),
        size=int(info.st_size),
        mtime_ns=int(getattr(info, "st_mtime_ns", int(info.st_mtime * 1e9))),
        ctime_ns=int(getattr(info, "st_ctime_ns", int(info.st_ctime * 1e9))),
    )


def verify_identity(path: Path, expected: FileIdentity) -> Path:
    """Re-check *path* still matches *expected*, else refuse it."""
    current = file_identity(path)
    if not current.matches(expected):
        raise ArtifactValidationErrorWithReason(
            "File missing or changed. Select it again.", reason="changed"
        )
    return path


def decode_png(data_url: str) -> bytes:
    """Decode a base64 PNG data URL and verify the PNG magic bytes."""
    if not isinstance(data_url, str):
        raise ArtifactValidationError("Invalid screenshot.")
    prefix = "data:image/png;base64,"
    if not data_url.startswith(prefix):
        raise ArtifactValidationError("Screenshot failed.")
    payload = data_url[len(prefix) :]
    if len(payload) > (MAX_ARTIFACT_BYTES // 3 + 4) * 4:
        raise ArtifactValidationError("Invalid screenshot.")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ArtifactValidationError("Invalid screenshot.") from exc
    if not raw.startswith(PNG_MAGIC):
        raise ArtifactValidationError("Invalid screenshot.")
    if len(raw) > MAX_ARTIFACT_BYTES:
        raise ArtifactValidationError("Invalid screenshot.")
    return raw


def screenshot_filename(now: Optional[datetime] = None, suffix: str = "") -> str:
    """Build a timestamped PNG file name."""
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H-%M-%S")
    tail = re.sub(r"[^a-f0-9]", "", (suffix or "").lower())[:6] or "000000"
    return f"screenshot-{stamp}-{tail}.png"


def _write_new_file(path: Path, data: bytes) -> None:
    """Create *path* with owner-only mode, failing if it already exists."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    try:
        fd = os.open(str(path), flags, 0o600)
    except OSError as exc:
        raise ArtifactValidationError("Could not save the artifact.") from exc
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(path, 0o600)
    except OSError as exc:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        raise ArtifactValidationError("Could not save the artifact.") from exc


def write_artifact(
    folder_name: str,
    filename: str,
    data: bytes,
    *,
    overwrite: bool = False,
) -> tuple[Path, FileIdentity]:
    """Write *data* into the managed artifact folder and return its identity."""
    if not isinstance(data, (bytes, bytearray)):
        raise ArtifactValidationError("Invalid artifact.")
    if len(data) > MAX_ARTIFACT_BYTES:
        raise ArtifactValidationError("Artifact is too large.")
    path = resolve_artifact_path(folder_name, filename)
    folder = path.parent
    try:
        folder.mkdir(parents=True, exist_ok=True)
        os.chmod(folder, 0o700)
    except OSError as exc:
        raise ArtifactValidationError("Could not save the artifact.") from exc
    if not overwrite:
        flags_check = path.exists()
        if flags_check or path.is_symlink():
            raise ArtifactValidationError("A file with that name already exists.")
    if overwrite:
        tmp = path.with_name(f".{path.name}.tmp")
        _write_new_file(tmp, bytes(data))
        os.replace(tmp, path)
        os.chmod(path, 0o600)
    else:
        _write_new_file(path, bytes(data))
    return path, file_identity(path)


__all__ = [
    "ALLOWED_FOLDERS",
    "ArtifactValidationError",
    "ArtifactValidationErrorWithReason",
    "FileIdentity",
    "MAX_ARTIFACT_BYTES",
    "PNG_MAGIC",
    "decode_png",
    "file_identity",
    "resolve_artifact_path",
    "screenshot_filename",
    "validate_document_name",
    "validate_email",
    "validate_filename",
    "validate_folder",
    "verify_identity",
    "write_artifact",
]
