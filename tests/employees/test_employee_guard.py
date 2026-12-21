"""Tests for the AI-employee cancellation/retry guard (Task 7)."""

from __future__ import annotations

import threading
import time

import pytest

from ultron.employees.employee_errors import (
    DuplicateActionError,
    ExecutionCancelled,
    StaleTargetError,
    UnverifiedInputError,
)
from ultron.employees.employee_guard import (
    OUTCOME_PARTIAL,
    OUTCOME_RUNNING,
    OUTCOME_STOPPED,
    OUTCOME_VERIFIED,
    STEP_AWAITING_APPROVAL,
    STEP_FAILED,
    STEP_RUNNING,
    STEP_STOPPED,
    STEP_VERIFIED,
    STEP_WAITING,
    Attempts,
    CancelToken,
    Progress,
    StepGuard,
    StepSpec,
    TypedTextMemory,
)


class TestAttempts:
    def test_safe_action_is_not_claimed(self):
        attempts = Attempts()
        assert attempts.claim(StepSpec(action="inspect")) is False
        assert attempts.unknown is False

    def test_type_is_claimed_once_then_duplicate_marks_unknown(self):
        attempts = Attempts()
        step = StepSpec(action="type", text="hello", target="body")
        assert attempts.claim(step) is True
        # A different text is a different action.
        assert (
            attempts.claim(StepSpec(action="type", text="world", target="body")) is True
        )
        # Repeating the first exact action is refused.
        with pytest.raises(DuplicateActionError):
            attempts.claim(step)
        assert attempts.unknown is True

    @pytest.mark.parametrize(
        "action",
        [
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
        ],
    )
    def test_guarded_actions_are_claimed(self, action):
        attempts = Attempts()
        assert attempts.claim(StepSpec(action=action, target="x", text="")) is True

    @pytest.mark.parametrize(
        "target",
        [
            "Send",
            "pay now",
            "Delete item",
            "Publish",
            "Submit order",
            "purchase",
            "buy",
            "Transfer funds",
            "Confirm booking",
            "Upload file",
        ],
    )
    def test_risky_click_targets_are_claimed(self, target):
        attempts = Attempts()
        assert attempts.claim(StepSpec(action="click", target=target)) is True

    def test_safe_click_target_is_not_claimed(self):
        attempts = Attempts()
        assert attempts.claim(StepSpec(action="click", target="Settings")) is False

    def test_declared_effect_is_claimed_even_for_plain_click(self):
        attempts = Attempts()
        step = StepSpec(action="click", target="Settings", effect="send")
        assert attempts.claim(step) is True
        with pytest.raises(DuplicateActionError):
            attempts.claim(step)

    def test_unknown_state_blocks_even_new_guarded_actions(self):
        attempts = Attempts()
        step = StepSpec(action="send", target="Inbox")
        attempts.claim(step)
        with pytest.raises(DuplicateActionError):
            attempts.claim(step)
        assert attempts.unknown
        with pytest.raises(UnverifiedInputError):
            attempts.claim(StepSpec(action="type", text="next", target="compose"))

    def test_reset_clears_unknown_state(self):
        attempts = Attempts()
        step = StepSpec(action="send", target="Inbox")
        attempts.claim(step)
        with pytest.raises(DuplicateActionError):
            attempts.claim(step)
        attempts.reset()
        assert attempts.unknown is False
        assert attempts.claim(step) is True

    def test_click_variants_share_one_key(self):
        attempts = Attempts()
        attempts.claim(StepSpec(action="click", target="Pay", count=1))
        with pytest.raises(DuplicateActionError):
            attempts.claim(StepSpec(action="double_click", target="pay", count=1))

    def test_non_click_actions_with_different_text_do_not_collide(self):
        attempts = Attempts()
        assert attempts.claim(StepSpec(action="type", text="a", target="t")) is True
        assert attempts.claim(StepSpec(action="type", text="b", target="t")) is True
        assert attempts.unknown is False


class TestTypedTextMemory:
    def test_remembers_same_app_and_window(self):
        memory = TypedTextMemory()
        memory.wrote("hello there", app="mail", window="compose", now=100.0)
        assert memory.written(app="mail", window="compose", now=120.0) == "hello there"

    def test_other_app_or_window_gets_nothing(self):
        memory = TypedTextMemory()
        memory.wrote("hello there", app="mail", window="compose", now=100.0)
        assert memory.written(app="chat", window="compose", now=101.0) == ""
        assert memory.written(app="mail", window="inbox", now=101.0) == ""

    def test_expires_after_ttl(self):
        memory = TypedTextMemory(ttl_seconds=300.0)
        memory.wrote("hello", app="mail", window="compose", now=100.0)
        assert memory.written(app="mail", window="compose", now=399.0) == "hello"
        assert memory.written(app="mail", window="compose", now=400.0) == ""

    def test_second_typing_clears_the_preview(self):
        memory = TypedTextMemory()
        memory.wrote("first part", app="mail", window="compose", now=100.0)
        memory.wrote("second part", app="mail", window="compose", now=101.0)
        assert memory.written(app="mail", window="compose", now=102.0) == ""

    def test_unknown_app_or_window_is_not_remembered(self):
        memory = TypedTextMemory()
        memory.wrote("hello", app="", window="compose", now=100.0)
        assert memory.written(app="", window="compose", now=101.0) == ""
        memory.reset()
        memory.wrote("hello", app="mail", window="", now=100.0)
        assert memory.written(app="mail", window="", now=101.0) == ""


class TestProgress:
    def test_initial_snapshot_is_stopped_and_waiting(self):
        progress = Progress(2)
        snapshot = progress.snapshot()
        assert snapshot["states"] == [STEP_WAITING, STEP_WAITING]
        assert snapshot["outcome"] == OUTCOME_STOPPED
        assert snapshot["completed"] == 0
        assert snapshot["stopped"] is True

    def test_mark_running_reports_running(self):
        progress = Progress(2)
        snapshot = progress.mark(0, STEP_RUNNING)
        assert snapshot["running"] is True
        assert snapshot["outcome"] == OUTCOME_RUNNING
        assert snapshot["index"] == 1

    def test_all_verified_is_verified(self):
        progress = Progress(2)
        progress.mark(0, STEP_VERIFIED)
        snapshot = progress.mark(1, STEP_VERIFIED)
        assert snapshot["outcome"] == OUTCOME_VERIFIED
        assert snapshot["completed"] == 2
        assert snapshot["stopped"] is False

    def test_one_of_two_verified_is_partial(self):
        progress = Progress(2)
        progress.mark(0, STEP_VERIFIED)
        snapshot = progress.mark(1, STEP_STOPPED)
        assert snapshot["outcome"] == OUTCOME_PARTIAL
        assert snapshot["stopped"] is True

    def test_failed_step_is_not_verified(self):
        progress = Progress(1)
        snapshot = progress.mark(0, STEP_FAILED)
        assert snapshot["outcome"] == OUTCOME_STOPPED
        assert snapshot["completed"] == 0

    def test_awaiting_approval_keeps_run_stopped(self):
        progress = Progress(1)
        snapshot = progress.mark(0, STEP_AWAITING_APPROVAL)
        assert snapshot["outcome"] == OUTCOME_STOPPED
        assert snapshot["running"] is False

    def test_start_offset_marks_prior_steps_verified(self):
        progress = Progress(3, start=2)
        assert progress.states == [STEP_VERIFIED, STEP_VERIFIED, STEP_WAITING]
        assert progress.snapshot()["outcome"] == OUTCOME_PARTIAL

    def test_snapshot_is_a_copy(self):
        progress = Progress(1)
        snapshot = progress.snapshot()
        snapshot["states"].append("tampered")
        assert progress.states == [STEP_WAITING]

    def test_invalid_index_or_state_raises(self):
        progress = Progress(1)
        with pytest.raises(IndexError):
            progress.mark(5, STEP_VERIFIED)
        with pytest.raises(ValueError):
            progress.mark(0, "bogus")
        with pytest.raises(ValueError):
            Progress(1, start=5)


class TestCancelToken:
    def test_cancel_sets_flag_and_raises(self):
        token = CancelToken()
        assert token.cancelled is False
        token.raise_if_cancelled()
        token.cancel()
        assert token.cancelled is True
        with pytest.raises(ExecutionCancelled):
            token.raise_if_cancelled()

    def test_wait_returns_early_on_cancel(self):
        token = CancelToken()

        def _cancel():
            time.sleep(0.02)
            token.cancel()

        thread = threading.Thread(target=_cancel)
        thread.start()
        started = time.monotonic()
        assert token.wait(2.0) is True
        assert time.monotonic() - started < 1.0
        thread.join()

    def test_reset_clears_cancel(self):
        token = CancelToken()
        token.cancel()
        token.reset()
        assert token.cancelled is False


class TestStepGuard:
    def test_check_target_raises_stale_with_reviewed_flag(self):
        StepGuard.check_target("Settings", "Settings")
        with pytest.raises(StaleTargetError) as info:
            StepGuard.check_target("Settings", "Settings > Privacy", reviewed=True)
        assert info.value.reviewed is True

    def test_run_step_gates_cancellation_and_runs_action(self):
        guard = StepGuard()
        calls = []
        result = guard.run_step(
            StepSpec(action="inspect"), lambda step: calls.append(step.action) or "ok"
        )
        assert result == "ok"
        assert calls == ["inspect"]

    def test_run_step_refuses_when_cancelled(self):
        guard = StepGuard()
        guard.cancel.cancel()
        with pytest.raises(ExecutionCancelled):
            guard.run_step(StepSpec(action="inspect"), lambda step: "never")
        # A non-claimed step still raises before the action runs.
        guard.cancel.reset()

    def test_before_hook_runs_between_claim_and_action(self):
        guard = StepGuard()
        order = []

        def _before():
            order.append("before")
            guard.cancel.cancel()

        with pytest.raises(ExecutionCancelled):
            guard.run_step(
                StepSpec(action="inspect"),
                lambda step: order.append("action"),
                before=_before,
            )
        assert order == ["before"]

    def test_reset_clears_all_sub_guards(self):
        guard = StepGuard()
        guard.attempts.claim(StepSpec(action="send", target="Inbox"))
        with pytest.raises(DuplicateActionError):
            guard.attempts.claim(StepSpec(action="send", target="Inbox"))
        guard.typed.wrote("x", app="a", window="w")
        guard.cancel.cancel()
        guard.reset()
        assert guard.attempts.unknown is False
        assert guard.cancel.cancelled is False
        assert guard.typed.written(app="a", window="w") == ""
