from __future__ import annotations

import re
from typing import List, Tuple

_CREDENTIAL_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("api_key", re.compile(r"sk-[a-zA-Z0-9_-]{20,}")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("github_token", re.compile(r"gh[pousr]_[a-zA-Z0-9]{36}")),
    ("github_token", re.compile(r"github_pat_[a-zA-Z0-9_]{20,}")),
    ("slack_token", re.compile(r"xox[bpors]-[0-9A-Za-z\-]+")),
    ("google_key", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("bearer_token", re.compile(r"Bearer\s+[a-zA-Z0-9_\-.]{20,}")),
    # ``?key=...`` / ``&key=...`` query parameters (e.g. a Google endpoint URL
    # echoed in a client exception) must never be printed verbatim.
    ("query_key", re.compile(r"([?&]key=)[^&\s'\"]+", re.IGNORECASE)),
]


class CredentialStripper:
    """Redacts credentials from text using compiled regex patterns."""

    def __init__(self) -> None:
        self._patterns = _CREDENTIAL_PATTERNS

    def strip(self, text: str) -> str:
        for label, pattern in self._patterns:
            if label == "query_key":
                text = pattern.sub(rf"\1[REDACTED:{label}]", text)
            else:
                text = pattern.sub(f"[REDACTED:{label}]", text)
        return text


def wrap_tool_output(tool_name: str, content: str, success: bool = True) -> str:
    status = "success" if success else "error"
    header = f'<tool_result name="{tool_name}" status="{status}">'
    return f"{header}\n{content}\n</tool_result>"
