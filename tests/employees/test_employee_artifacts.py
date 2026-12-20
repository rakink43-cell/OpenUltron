"""Tests for artifact validation and step parsing (Task 9 helpers)."""

from __future__ import annotations

import base64
import os
import stat
from pathlib import Path

import pytest

from ultron.employees.employee_artifacts import (
    ALLOWED_FOLDERS,
    PNG_MAGIC,
    ArtifactValidationError,
    ArtifactValidationErrorWithReason,
    decode_png,
    file_identity,
    resolve_artifact_path,
    screenshot_filename,
    validate_document_name,
    validate_email,
    validate_filename,
    validate_folder,
    verify_identity,
    write_artifact,
)
from ultron.employees.employee_steps import (
    MAX_STEPS,
    InvalidStep,
    parse_steps,
    validate_step,
)

PNG_DATA_URL = (
    "data:image/png;base64," + base64.b64encode(PNG_MAGIC + b"rest-of-png").decode()
)


class TestFilenameValidation:
    @pytest.mark.parametrize("name", ["report.md", "notes.txt", "a-b_c.pdf"])
    def test_accepts_bare_names(self, name):
        assert validate_filename(name) == name

    @pytest.mark.parametrize(
        "name",
        [
            "",
            " nested.md",
            "trailing.md ",
            "../escape.md",
            "dir/file.md",
            "dir\\file.md",
            ".hidden",
            "file.",
            "bad:name.md",
            "bad*name.md",
            "bad?name.md",
            'bad"name.md',
            "bad<name>.md",
            "bad|name.md",
            "bad\x00name.md",
            "bad\nname.md",
            "con",
            "a" * 201,
        ],
    )
    def test_rejects_paths_and_bad_names(self, name):
        with pytest.raises(ArtifactValidationError):
            validate_filename(name)

    def test_document_name_adds_md_extension(self):
        assert validate_document_name("summary") == "summary.md"
        assert validate_document_name("summary.md") == "summary.md"

    def test_validate_email(self):
        assert validate_email("user@example.com") == "user@example.com"
        for bad in [
            "",
            "not-an-email",
            "a@b",
            "two@@example.com",
            "a b@example.com",
            "a@" + "x" * 300,
        ]:
            with pytest.raises(ArtifactValidationError):
                validate_email(bad)

    def test_validate_folder(self):
        for folder in ALLOWED_FOLDERS:
            assert validate_folder(folder) == folder
        assert validate_folder("choose") == "choose"
        with pytest.raises(ArtifactValidationError):
            validate_folder("/etc")
        with pytest.raises(ArtifactValidationError):
            validate_folder("../pictures")

    def test_resolve_path_stays_in_folder(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        path = resolve_artifact_path("documents", "report.md")
        assert path == (tmp_path / "documents" / "report.md").resolve()
        with pytest.raises(ArtifactValidationError):
            resolve_artifact_path("choose", "report.md")
        with pytest.raises(ArtifactValidationError):
            resolve_artifact_path("documents", "../escape.md")


class TestPngDecoding:
    def test_valid_png(self):
        raw = decode_png(PNG_DATA_URL)
        assert raw.startswith(PNG_MAGIC)

    def test_wrong_prefix_and_bad_base64_and_bad_magic(self):
        with pytest.raises(ArtifactValidationError):
            decode_png("data:image/jpeg;base64,AAAA")
        with pytest.raises(ArtifactValidationError):
            decode_png("data:image/png;base64,***")
        not_png = "data:image/png;base64," + base64.b64encode(b"GIF89a....").decode()
        with pytest.raises(ArtifactValidationError):
            decode_png(not_png)

    def test_oversized_payload_rejected(self):
        huge = (
            "data:image/png;base64,"
            + base64.b64encode(PNG_MAGIC + b"0" * (11 * 1024 * 1024)).decode()
        )
        with pytest.raises(ArtifactValidationError):
            decode_png(huge)

    def test_screenshot_filename(self):
        name = screenshot_filename(suffix="ab12cd")
        assert name.startswith("screenshot-")
        assert name.endswith("-ab12cd.png")
        assert validate_filename(name) == name


class TestFileIdentityAndWrite:
    def test_identity_detects_replacement(self, tmp_path):
        path = tmp_path / "doc.md"
        path.write_text("one")
        identity = file_identity(path)
        assert verify_identity(path, identity) == path
        path.write_text("two-longer")
        with pytest.raises(ArtifactValidationErrorWithReason) as info:
            verify_identity(path, identity)
        assert info.value.reason == "changed"

    def test_symlink_is_rejected(self, tmp_path):
        target = tmp_path / "real.md"
        target.write_text("data")
        link = tmp_path / "link.md"
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks unavailable on this platform")
        with pytest.raises(ArtifactValidationError):
            file_identity(link)

    def test_missing_file_reports_missing(self, tmp_path):
        with pytest.raises(ArtifactValidationErrorWithReason) as info:
            file_identity(tmp_path / "nope.md")
        assert info.value.reason == "missing"

    def test_write_artifact_creates_owner_only_file(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        path, identity = write_artifact("documents", "out.md", b"hello")
        assert path == (tmp_path / "documents" / "out.md").resolve()
        assert path.read_bytes() == b"hello"
        if os.name != "nt":
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
        verify_identity(path, identity)

    def test_write_artifact_refuses_overwrite_by_default(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        write_artifact("documents", "out.md", b"first")
        with pytest.raises(ArtifactValidationError):
            write_artifact("documents", "out.md", b"second")
        write_artifact("documents", "out.md", b"second", overwrite=True)
        assert (tmp_path / "documents" / "out.md").read_bytes() == b"second"

    def test_write_artifact_rejects_non_bytes_and_large(self, tmp_path, monkeypatch):
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
        with pytest.raises(ArtifactValidationError):
            write_artifact("documents", "out.md", "text")  # type: ignore[arg-type]
        with pytest.raises(ArtifactValidationError):
            write_artifact("documents", "big.md", b"x" * (10 * 1024 * 1024 + 1))


class TestStepValidation:
    def test_valid_steps(self):
        steps = parse_steps(
            [
                {"action": "inspect"},
                {"action": "write_document", "target": "report.md", "text": "body"},
                {
                    "action": "click",
                    "target": "Send\u0007",
                    "effect": "send",
                    "count": 1,
                },
            ]
        )
        assert [step.action for step in steps] == ["inspect", "write_document", "click"]
        assert steps[2].target == "Send"

    def test_step_count_bounds(self):
        with pytest.raises(InvalidStep):
            parse_steps([])
        with pytest.raises(InvalidStep):
            parse_steps([{"action": "inspect"}] * (MAX_STEPS + 1))
        with pytest.raises(InvalidStep):
            parse_steps("not a list")

    def test_unknown_action_and_fields_rejected(self):
        with pytest.raises(InvalidStep):
            validate_step({"action": "rm_rf"})
        # A model cannot supply approval flags.
        for flag in ["approved", "reviewed", "confirmed", "skip_review"]:
            with pytest.raises(InvalidStep):
                validate_step({"action": "click", flag: True})
        with pytest.raises(InvalidStep):
            validate_step({"no_action": True})

    def test_text_and_effect_and_count_limits(self):
        with pytest.raises(InvalidStep):
            validate_step({"action": "type", "text": "x" * 5001})
        with pytest.raises(InvalidStep):
            validate_step({"action": "type", "text": "bad\x00text"})
        with pytest.raises(InvalidStep):
            validate_step({"action": "click", "effect": "totally_safe"})
        with pytest.raises(InvalidStep):
            validate_step({"action": "click", "count": -1})
        with pytest.raises(InvalidStep):
            validate_step({"action": "click", "count": True})
        with pytest.raises(InvalidStep):
            validate_step({"action": "click", "count": 101})
        with pytest.raises(InvalidStep):
            validate_step("click")

    def test_target_is_bounded_and_cleaned(self):
        step = validate_step({"action": "click", "target": "  " + "a" * 500 + "  "})
        assert len(step.target) == 120
        assert validate_step({"action": "click", "target": 123}).target == ""

    def test_newlines_allowed_in_text(self):
        step = validate_step({"action": "type", "text": "line1\nline2"})
        assert step.text == "line1\nline2"
