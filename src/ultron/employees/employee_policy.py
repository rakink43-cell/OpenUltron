"""Capability, review and credential policy for AI-employee runs.

Design reference: ``docs/jiwa-audit.md`` — the review-enforcing subset of
``controls/guard.js`` (``needsReview``/``asks``/``reviewMode``) and
``providers.js`` (``takeProviderEnvironment`` plus redacted credential
status), plus ``chat-completions.js`` ``requestFailure`` fixed sentences.

Policy invariants:

* Hands-free execution is not available. ``review_mode="never"`` is rejected
  and the default is the strictest mode (``all``).
* A model-supplied step can only make classification stricter (its declared
  ``effect`` adds risk); it can never grant itself approval.
* Capabilities are checked through the existing
  :class:`ultron.security.capabilities.CapabilityPolicy`.
"""

from __future__ import annotations

import errno
import os
import re
import socket
import ssl
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from ultron.employees.employee_errors import (
    ApprovalRequired,
    CapabilityDenied,
    EmployeeError,
)
from ultron.employees.employee_guard import StepSpec
from ultron.security.capabilities import Capability

REVIEW_MODES = ("all", "matters", "clicks")
DEFAULT_REVIEW_MODE = "all"

# Ordered most-expensive first, matching the audited cost order.
_RISK_ORDER = ("pay", "delete", "run", "send", "record", "move", "agree")
_DECLARED_EFFECTS = frozenset({"pay", "delete", "run", "send", "move", "agree"})

_SAFE_KEYS_RE = re.compile(
    r"^(?:tab|shift\+tab|escape|left|right|up|down|home|end|pageup|pagedown|"
    r"primary\+[lfta=\-1-9]|ctrl\+(?:shift\+)?tab)$",
    re.IGNORECASE,
)

# Button/target words that make a click costly. Latin words use boundaries so
# "Bookmarks" is not "book"; the list is intentionally small and fixed.
_RISK_WORDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pay",
        re.compile(
            r"(?<![\w])(?:pay(?:ment)?|buy|purchase|check ?out|subscribe|donate|"
            r"transfer|withdraw|bid|reserve|order(?: now)?)(?![\w])",
            re.IGNORECASE,
        ),
    ),
    (
        "delete",
        re.compile(
            r"(?<![\w])(?:delete|remove|erase|trash|discard|uninstall|wipe|"
            r"destroy|reset)(?![\w])",
            re.IGNORECASE,
        ),
    ),
    (
        "send",
        re.compile(
            r"(?<![\w])(?:send|post|publish|share|submit|tweet|invite)(?![\w])",
            re.IGNORECASE,
        ),
    ),
    (
        "move",
        re.compile(
            r"(?<![\w])(?:move|rename|replace)(?![\w])",
            re.IGNORECASE,
        ),
    ),
    (
        "agree",
        re.compile(
            r"(?<![\w])(?:allow|authori[sz]e|approve|grant|install|deploy|merge|"
            r"i agree)(?![\w])",
            re.IGNORECASE,
        ),
    ),
)

_HARMLESS_TARGET_RE = re.compile(
    r"^(?:orders|order (?:by|history)|posts$|bookings$|payments?$|shared|"
    r"move (?:up|down))",
    re.IGNORECASE,
)

_CLICK_ACTIONS = frozenset({"click", "double_click", "right_click"})
_REVIEWED_ACTIONS = frozenset(
    {
        "type",
        "press",
        "record",
        "copy_region",
        "close_tab",
        "close_window",
        "save_screenshot",
        "write_document",
        "draft_email",
        "ai_task",
        "attach_file",
        "upload",
        "send",
        "delete",
        "new_tab",
        "minimize_all",
    }
)

# Canonical capability per employee-step action. Unknown actions fall back to
# ``TOOL_INVOKE`` (the same floor as remote-controlled MCP tools).
_ACTION_CAPABILITIES: dict[str, tuple[Capability, ...]] = {
    "write_document": (Capability.FILE_WRITE,),
    "save_screenshot": (Capability.FILE_WRITE,),
    "delete": (Capability.FILE_WRITE,),
    "attach_file": (Capability.FILE_READ,),
    "send": (Capability.CHANNEL_SEND, Capability.NETWORK_FETCH),
    "draft_email": (Capability.NETWORK_FETCH,),
    "ai_task": (Capability.NETWORK_FETCH,),
    "upload": (Capability.NETWORK_FETCH,),
    "open": (Capability.NETWORK_FETCH,),
}

_API_KEY_ENV_RE = re.compile(r"_API_KEY$", re.IGNORECASE)
# Names that hold credentials but do not end in _API_KEY.
_EXTRA_SECRET_ENV_NAMES = frozenset(
    {
        # Cloud inference and tool keys reported by credential status even
        # when they are not present in the current process environment.
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "ATLASCLOUD_API_KEY",
        "DEEPSEEK_API_KEY",
        "MINIMAX_API_KEY",
        "NIM_API_KEY",
        "CARTESIA_API_KEY",
        "ELEVENLABS_API_KEY",
        "OPENWEATHERMAP_API_KEY",
        "TAVILY_API_KEY",
        "YOUDOTCOM_API_KEY",
        "SERPLY_API_KEY",
        "FIRECRAWL_API_KEY",
        "FXMACRODATA_API_KEY",
        "OPENAI_CODEX_API_KEY",
        "SLACK_BOT_TOKEN",
        "SLACK_APP_TOKEN",
        "TELEGRAM_BOT_TOKEN",
        "DISCORD_BOT_TOKEN",
        "EMAIL_PASSWORD",
        "WHATSAPP_ACCESS_TOKEN",
        "GOOGLE_CHAT_WEBHOOK_URL",
        "TEAMS_WEBHOOK_URL",
        "BLUEBUBBLES_PASSWORD",
        "LINE_CHANNEL_ACCESS_TOKEN",
        "LINE_CHANNEL_SECRET",
        "VIBER_AUTH_TOKEN",
        "MESSENGER_PAGE_ACCESS_TOKEN",
        "MESSENGER_VERIFY_TOKEN",
        "REDDIT_CLIENT_SECRET",
        "REDDIT_PASSWORD",
        "MASTODON_ACCESS_TOKEN",
        "TWITCH_TOKEN",
        "MATRIX_ACCESS_TOKEN",
        "MATTERMOST_TOKEN",
        "ZULIP_API_KEY",
        "ROCKETCHAT_AUTH_TOKEN",
        "XMPP_PASSWORD",
        "FEISHU_APP_SECRET",
        "NOSTR_PRIVATE_KEY",
        "TASKFLORE_API_KEY",
        "OPENJARVIS_API_KEY",
        "GITHUB_TOKEN",
        "GH_TOKEN",
    }
)

_FIXED_FAILURES = {
    "timeout": "{provider} timed out. Try again.",
    "incomplete": "The response from {provider} ended early. Check your connection.",
    "dns": "Could not resolve {provider}. Check your network and DNS.",
    "refused": (
        "The {provider} connection was refused. Check your network or proxy settings."
    ),
    "unreachable": "Could not reach {provider}. Check your network or proxy settings.",
    "tls": (
        "Could not verify the {provider} server certificate. "
        "Check your device clock or contact your network administrator."
    ),
    "default": "{provider} request failed. Check your network and API key.",
}

_PROVIDER_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,31}$")


def validate_review_mode(mode: str) -> str:
    """Return a review-enforcing mode; ``never`` is always rejected."""
    if mode not in REVIEW_MODES:
        raise EmployeeError(
            "Hands-free mode is not allowed. Choose all, matters or clicks.",
            code="invalid_review_mode",
        )
    return mode


def target_risk(target: str) -> Optional[str]:
    """Classify a click target label as a risky kind, or ``None``."""
    if not target or _HARMLESS_TARGET_RE.match(target):
        return None
    for kind, pattern in _RISK_WORDS:
        if pattern.search(target):
            return kind
    return None


def risk_kind(step: StepSpec) -> Optional[str]:
    """Return the most expensive risk kind for *step*, or ``None``."""
    found: list[str] = []
    if step.action == "record":
        found.append("record")
    if step.action == "close_tab":
        found.append("unknown")
    if step.effect in _DECLARED_EFFECTS:
        found.append(step.effect)
    if step.action in _CLICK_ACTIONS:
        named = target_risk(step.target)
        if named:
            found.append(named)
        elif not step.target and step.effect != "none":
            found.append("unknown")
    if step.action == "press":
        if step.effect == "send":
            found.append("send")
        elif not _SAFE_KEYS_RE.match(step.text or ""):
            found.append("unknown")
    if step.action in {"type", "write_document"} and re.search(r"[\r\n]", step.text):
        found.append("unknown")
    if step.action == "send":
        found.append("send")
    if step.action == "delete":
        found.append("delete")
    for kind in _RISK_ORDER:
        if kind in found:
            return kind
    return "unknown" if "unknown" in found else None


def needs_review(step: StepSpec) -> bool:
    """Every click and every mutating/irreversible action needs review."""
    action = step.action
    if action in _CLICK_ACTIONS:
        return True
    if action == "press":
        if step.effect == "send":
            return True
        return not bool(_SAFE_KEYS_RE.match(step.text or ""))
    if action in _REVIEWED_ACTIONS:
        return True
    return step.effect in _DECLARED_EFFECTS


def asks_for_approval(step: StepSpec, mode: str = DEFAULT_REVIEW_MODE) -> bool:
    """Return whether *step* must be explicitly approved under *mode*."""
    mode = validate_review_mode(mode)
    if step.effect == "send" or step.action == "send":
        return True
    # An AI task sends the prompt to an external model provider, so it always
    # asks regardless of review mode.
    if step.action == "ai_task":
        return True
    kind = risk_kind(step)
    if mode == "matters":
        return kind is not None
    if mode == "clicks":
        return step.action in _CLICK_ACTIONS or step.action in {
            "close_tab",
            "close_window",
        }
    # mode == "all"
    return needs_review(step)


@dataclass(frozen=True)
class StepPolicyDecision:
    """Policy outcome for one employee step."""

    allowed: bool
    needs_review: bool
    requires_approval: bool
    review_mode: str
    risk_kind: Optional[str]
    capabilities: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "needs_review": self.needs_review,
            "requires_approval": self.requires_approval,
            "review_mode": self.review_mode,
            "risk_kind": self.risk_kind,
            "capabilities": list(self.capabilities),
            "reason": self.reason,
        }


def step_capabilities(step: StepSpec) -> tuple[Capability, ...]:
    mapped = _ACTION_CAPABILITIES.get(step.action)
    if mapped is not None:
        return mapped
    return (Capability.TOOL_INVOKE,)


def evaluate_step(
    step: StepSpec,
    *,
    review_mode: str = DEFAULT_REVIEW_MODE,
    capability_policy: Any = None,
    agent_id: str = "",
) -> StepPolicyDecision:
    """Evaluate capability + review policy for *step*.

    *capability_policy* is an optional ``CapabilityPolicy``; when supplied its
    ``check`` runs with the canonical capability for the action. ``agent_id``
    of an employee follows the ``employee:<id>`` convention.
    """
    mode = validate_review_mode(review_mode)
    required = step_capabilities(step)
    capability_names = tuple(capability.value for capability in required)
    kind = risk_kind(step)
    review = needs_review(step)
    ask = asks_for_approval(step, mode)
    identity = agent_id or "employee"
    if capability_policy is not None:
        for capability in required:
            try:
                allowed = bool(capability_policy.check(identity, capability.value))
            except Exception:
                allowed = False
            if not allowed:
                return StepPolicyDecision(
                    allowed=False,
                    needs_review=review,
                    requires_approval=ask,
                    review_mode=mode,
                    risk_kind=kind,
                    capabilities=capability_names,
                    reason="capability_denied",
                )
    return StepPolicyDecision(
        allowed=True,
        needs_review=review,
        requires_approval=ask,
        review_mode=mode,
        risk_kind=kind,
        capabilities=capability_names,
        reason="approval_required" if ask else "allowed",
    )


def enforce_step_policy(
    decision: StepPolicyDecision,
    *,
    approved: bool = False,
) -> None:
    """Raise the fixed policy error when *decision* blocks execution.

    An approval only lifts ``approval_required``; a capability denial is never
    overridable.
    """
    if not decision.allowed:
        raise CapabilityDenied()
    if decision.requires_approval and not approved:
        raise ApprovalRequired()


def is_secret_env_name(name: str) -> bool:
    """Return whether *name* holds a credential that must not leak."""
    upper = name.upper()
    if upper in _EXTRA_SECRET_ENV_NAMES:
        return True
    return bool(_API_KEY_ENV_RE.search(upper))


def child_environment(
    base: Optional[Mapping[str, str]] = None,
    *,
    extra: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """Return a child-process environment with credentials removed.

    Every ``*_API_KEY`` name (case-insensitive, so Windows spellings are
    caught) and the known non-suffixed token names are dropped from the copy;
    *extra* values are added afterwards.
    """
    source = os.environ if base is None else base
    env = {key: value for key, value in source.items() if not is_secret_env_name(key)}
    if extra:
        env.update(extra)
    return env


def redacted_credential_status(
    base: Optional[Mapping[str, str]] = None,
) -> dict[str, dict[str, Any]]:
    """Return configured-vs-missing status per credential name, no values."""
    source = os.environ if base is None else base
    names: set[str] = set()
    from ultron.core.credentials import TOOL_CREDENTIALS

    for keys in TOOL_CREDENTIALS.values():
        names.update(keys)
    names.update(_EXTRA_SECRET_ENV_NAMES)
    for name in list(source):
        if is_secret_env_name(name):
            names.add(name)
    status: dict[str, dict[str, Any]] = {}
    for name in sorted(names):
        value = source.get(name)
        status[name] = {
            "configured": bool(value and str(value).strip()),
            "redacted": "[REDACTED]" if value else "",
        }
    return status


def provider_failure_sentence(reason: str, *, provider: str = "The provider") -> str:
    """Return the fixed user-facing sentence for a failure *reason*."""
    label = provider if _PROVIDER_LABEL_RE.match(provider or "") else "The provider"
    template = _FIXED_FAILURES.get(reason, _FIXED_FAILURES["default"])
    return template.format(provider=label)


def classify_failure(exc: BaseException) -> str:
    """Classify *exc* to a fixed failure reason without inspecting its text."""
    if isinstance(exc, (TimeoutError, socket.timeout)):
        return "timeout"
    if isinstance(exc, ssl.SSLCertVerificationError):
        return "tls"
    if isinstance(exc, socket.gaierror):
        return "dns"
    if isinstance(exc, ConnectionRefusedError):
        return "refused"
    if isinstance(exc, (ConnectionError, OSError)):
        code = getattr(exc, "errno", None)
        if code == errno.ECONNREFUSED:
            return "refused"
        if code in {
            errno.ENETUNREACH,
            errno.EHOSTUNREACH,
            errno.ENETDOWN,
            errno.ETIMEDOUT,
        }:
            return "unreachable"
        if code in {errno.ECONNRESET, errno.EPIPE}:
            return "incomplete"
    if type(exc).__name__ in {"IncompleteResponseError", "RemoteProtocolError"}:
        return "incomplete"
    if type(exc).__name__ in {"APITimeoutError", "ReadTimeout"}:
        return "timeout"
    return "default"


def failure_detail(exc: BaseException, *, provider: str = "The provider") -> str:
    """Return a fixed failure sentence for *exc*; never its message text."""
    return provider_failure_sentence(classify_failure(exc), provider=provider)


__all__ = [
    "DEFAULT_REVIEW_MODE",
    "REVIEW_MODES",
    "StepPolicyDecision",
    "asks_for_approval",
    "child_environment",
    "classify_failure",
    "enforce_step_policy",
    "evaluate_step",
    "failure_detail",
    "is_secret_env_name",
    "needs_review",
    "provider_failure_sentence",
    "redacted_credential_status",
    "risk_kind",
    "step_capabilities",
    "target_risk",
    "validate_review_mode",
]
