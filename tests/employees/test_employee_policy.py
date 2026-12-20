"""Tests for AI-employee capability/permission policy (Task 8)."""

from __future__ import annotations

import errno
import socket
import ssl

import pytest

from ultron.employees.employee_errors import (
    ApprovalRequired,
    CapabilityDenied,
    EmployeeError,
)
from ultron.employees.employee_guard import StepSpec
from ultron.employees.employee_policy import (
    DEFAULT_REVIEW_MODE,
    REVIEW_MODES,
    asks_for_approval,
    child_environment,
    classify_failure,
    enforce_step_policy,
    evaluate_step,
    failure_detail,
    is_secret_env_name,
    needs_review,
    provider_failure_sentence,
    redacted_credential_status,
    risk_kind,
    target_risk,
    validate_review_mode,
)
from ultron.security.capabilities import CapabilityPolicy


class TestReviewMode:
    def test_default_mode_is_strictest(self):
        assert DEFAULT_REVIEW_MODE == "all"

    def test_hands_free_mode_is_rejected(self):
        with pytest.raises(EmployeeError) as info:
            validate_review_mode("never")
        assert info.value.code == "invalid_review_mode"
        assert info.value.detail == (
            "Hands-free mode is not allowed. Choose all, matters or clicks."
        )

    def test_unknown_mode_is_rejected(self):
        with pytest.raises(EmployeeError):
            validate_review_mode("sometimes")

    @pytest.mark.parametrize("mode", REVIEW_MODES)
    def test_enforcing_modes_are_accepted(self, mode):
        assert validate_review_mode(mode) == mode

    def test_evaluate_step_rejects_never(self):
        with pytest.raises(EmployeeError):
            evaluate_step(StepSpec(action="inspect"), review_mode="never")


class TestRiskAndReview:
    def test_every_click_needs_review(self):
        assert needs_review(StepSpec(action="click", target="Settings")) is True
        assert needs_review(StepSpec(action="double_click")) is True
        assert needs_review(StepSpec(action="right_click")) is True

    def test_safe_keys_need_no_review_but_other_presses_do(self):
        for key in [
            "tab",
            "shift+tab",
            "escape",
            "left",
            "right",
            "up",
            "down",
            "home",
            "end",
            "pageup",
            "pagedown",
            "ctrl+tab",
            "ctrl+shift+tab",
        ]:
            assert needs_review(StepSpec(action="press", text=key)) is False, key
        assert needs_review(StepSpec(action="press", text="enter")) is True
        assert needs_review(StepSpec(action="press", text="ctrl+s")) is True
        assert needs_review(StepSpec(action="press", text="tab", effect="send")) is True

    def test_mutating_actions_need_review(self):
        for action in [
            "type",
            "record",
            "copy_region",
            "close_tab",
            "close_window",
            "save_screenshot",
            "write_document",
            "draft_email",
            "attach_file",
            "upload",
            "send",
            "delete",
        ]:
            assert needs_review(StepSpec(action=action)) is True, action

    def test_inspect_wait_open_do_not_need_review(self):
        for action in ["inspect", "wait", "open", "focus"]:
            assert needs_review(StepSpec(action=action)) is False, action

    @pytest.mark.parametrize(
        "target,kind",
        [
            ("Pay now", "pay"),
            ("Delete", "delete"),
            ("Send", "send"),
            ("Rename", "move"),
            ("Allow", "agree"),
            ("Buy", "pay"),
        ],
    )
    def test_risky_targets_are_classified(self, target, kind):
        assert target_risk(target) == kind

    def test_bookmarks_is_not_book_and_harmless_names_are_skipped(self):
        assert target_risk("Bookmarks") is None
        assert target_risk("Orders") is None

    def test_declared_effect_adds_risk_only(self):
        plain = StepSpec(action="click", target="Settings")
        risky = StepSpec(action="click", target="Settings", effect="pay")
        assert risk_kind(plain) is None
        assert risk_kind(risky) == "pay"
        assert needs_review(plain) is True
        assert needs_review(risky) is True

    def test_model_effect_cannot_remove_click_review(self):
        step = StepSpec(action="click", target="Delete", effect="none")
        assert asks_for_approval(step, "all") is True
        assert asks_for_approval(step, "clicks") is True
        assert asks_for_approval(step, "matters") is True

    def test_send_always_asks_in_every_mode(self):
        step = StepSpec(action="click", target="Settings", effect="send")
        for mode in REVIEW_MODES:
            assert asks_for_approval(step, mode) is True, mode
        assert asks_for_approval(StepSpec(action="send"), "clicks") is True

    def test_matters_mode_only_asks_for_costly_kinds(self):
        assert asks_for_approval(StepSpec(action="inspect"), "matters") is False
        assert asks_for_approval(StepSpec(action="type", text="x"), "matters") is False
        assert asks_for_approval(StepSpec(action="delete"), "matters") is True

    def test_clicks_mode_asks_for_clicks_and_tab_changes(self):
        assert (
            asks_for_approval(StepSpec(action="click", target="Settings"), "clicks")
            is True
        )
        assert asks_for_approval(StepSpec(action="close_tab"), "clicks") is True
        assert asks_for_approval(StepSpec(action="type", text="x"), "clicks") is False

    def test_all_mode_asks_for_any_reviewed_step(self):
        assert asks_for_approval(StepSpec(action="type", text="x"), "all") is True
        assert asks_for_approval(StepSpec(action="inspect"), "all") is False


class TestCapabilityEnforcement:
    def test_default_policy_allows(self):
        decision = evaluate_step(StepSpec(action="write_document"), review_mode="all")
        assert decision.allowed and decision.requires_approval

    def test_capability_denial_is_not_overridable_by_approval(self):
        policy = CapabilityPolicy(default_deny=True)
        policy.grant("employee:emp_1", "file:write")
        decision = evaluate_step(
            StepSpec(action="send"),
            review_mode="all",
            capability_policy=policy,
            agent_id="employee:emp_1",
        )
        assert decision.allowed is False
        assert decision.reason == "capability_denied"
        assert "channel:send" in decision.capabilities
        with pytest.raises(CapabilityDenied):
            enforce_step_policy(decision, approved=True)

    def test_capability_grant_allows_but_approval_stays_required(self):
        policy = CapabilityPolicy(default_deny=True)
        policy.grant("employee:emp_1", "file:write")
        decision = evaluate_step(
            StepSpec(action="write_document"),
            review_mode="all",
            capability_policy=policy,
            agent_id="employee:emp_1",
        )
        assert decision.allowed is True
        assert decision.requires_approval is True
        with pytest.raises(ApprovalRequired):
            enforce_step_policy(decision)
        enforce_step_policy(decision, approved=True)

    def test_unmapped_action_falls_back_to_tool_invoke(self):
        policy = CapabilityPolicy(default_deny=True)
        decision = evaluate_step(
            StepSpec(action="inspect"),
            capability_policy=policy,
            agent_id="employee:emp_1",
        )
        assert decision.allowed is False
        assert decision.capabilities == ("tool:invoke",)

    def test_anonymous_or_missing_policy_check_fails_closed(self):
        class _Broken:
            def check(self, *_args, **_kwargs):
                raise RuntimeError("boom")

        decision = evaluate_step(
            StepSpec(action="inspect"),
            capability_policy=_Broken(),
            agent_id="employee:emp_1",
        )
        assert decision.allowed is False


class TestCredentials:
    def test_secret_names_are_recognised(self):
        assert is_secret_env_name("OPENAI_API_KEY")
        assert is_secret_env_name("openai_api_key")
        assert is_secret_env_name("TASKFLORE_API_KEY")
        assert is_secret_env_name("SLACK_BOT_TOKEN")
        assert not is_secret_env_name("PATH")
        assert not is_secret_env_name("OPENJARVIS_HOME")

    def test_child_environment_strips_every_api_key(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
        monkeypatch.setenv("openai_api_key", "lower")
        monkeypatch.setenv("MY_CUSTOM_API_KEY", "custom")
        monkeypatch.setenv("SLACK_BOT_TOKEN", "xoxb-secret")
        monkeypatch.setenv("PATH", "/usr/bin")
        env = child_environment()
        assert "OPENAI_API_KEY" not in env
        assert "openai_api_key" not in env
        assert "MY_CUSTOM_API_KEY" not in env
        assert "SLACK_BOT_TOKEN" not in env
        assert env["PATH"] == "/usr/bin"

    def test_child_environment_adds_explicit_extra(self):
        env = child_environment(
            {"PATH": "/bin", "OPENAI_API_KEY": "sk"}, extra={"A": "1"}
        )
        assert env == {"PATH": "/bin", "A": "1"}

    def test_redacted_status_never_echoes_values(self):
        status = redacted_credential_status(
            {"OPENAI_API_KEY": "sk-live-123", "TAVILY_API_KEY": ""}
        )
        assert status["OPENAI_API_KEY"]["configured"] is True
        assert status["OPENAI_API_KEY"]["redacted"] == "[REDACTED]"
        assert "sk-live-123" not in str(status)
        assert status["TAVILY_API_KEY"] == {"configured": False, "redacted": ""}
        assert status["ANTHROPIC_API_KEY"]["configured"] is False


class TestFailureDetail:
    def test_fixed_sentences(self):
        assert provider_failure_sentence("timeout", provider="OpenAI") == (
            "OpenAI timed out. Try again."
        )
        assert provider_failure_sentence("dns") == (
            "Could not resolve The provider. Check your network and DNS."
        )
        assert provider_failure_sentence("bogus") == (
            "The provider request failed. Check your network and API key."
        )

    def test_provider_label_cannot_inject_text(self):
        message = provider_failure_sentence(
            "timeout", provider="Bearer sk-secret\nInjected"
        )
        assert message == "The provider timed out. Try again."
        assert "sk-secret" not in message

    def test_failure_classification_and_no_raw_text(self):
        assert classify_failure(TimeoutError("t")) == "timeout"
        assert classify_failure(socket.gaierror("dns")) == "dns"
        assert classify_failure(ConnectionRefusedError("refused")) == "refused"
        assert classify_failure(ssl.SSLCertVerificationError("cert")) == "tls"
        assert (
            classify_failure(ConnectionError(errno.EHOSTUNREACH, "unreach"))
            == "unreachable"
        )
        assert classify_failure(ValueError("secret prompt")) == "default"
        detail = failure_detail(
            RuntimeError("Authorization: Bearer sk-live-secret"), provider="OpenAI"
        )
        assert detail == "OpenAI request failed. Check your network and API key."
        assert "sk-live-secret" not in detail
