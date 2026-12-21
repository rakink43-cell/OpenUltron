"""The ten built-in AI-employee role profiles.

Each profile is a fixed template used to seed a default roster and to describe
what an employee is for. Profiles are data only: a profile never grants a
capability and never relaxes the review gate — every capability still goes
through :class:`ultron.security.capabilities.CapabilityPolicy` under the
``employee:<id>`` identity and every reviewed step still asks for approval.

The roster is intentionally small and stable. Seeding is idempotent by
``profile`` id, so a database can hold 10 seeded employees plus any number of
additional custom employees (50–100+) without changing the schema.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_ROLE_NAME = 80


@dataclass(frozen=True)
class EmployeeRole:
    """One built-in role template."""

    profile: str
    name: str
    role: str
    review_mode: str = "all"


# Ten profiles covering the supported (reviewed, bounded) work categories.
# Every profile defaults to the strictest review mode; a profile that declares
# ``matters`` only skips review for steps that are neither clicks nor costly.
EMPLOYEE_ROLES: tuple[EmployeeRole, ...] = (
    EmployeeRole(
        profile="research_analyst",
        name="Research Analyst",
        role="research",
    ),
    EmployeeRole(
        profile="report_writer",
        name="Report Writer",
        role="reporting",
    ),
    EmployeeRole(
        profile="inbox_assistant",
        name="Inbox Assistant",
        role="email",
    ),
    EmployeeRole(
        profile="calendar_coordinator",
        name="Calendar Coordinator",
        role="scheduling",
    ),
    EmployeeRole(
        profile="document_editor",
        name="Document Editor",
        role="documents",
    ),
    EmployeeRole(
        profile="data_reviewer",
        name="Data Reviewer",
        role="analysis",
    ),
    EmployeeRole(
        profile="screenshot_reporter",
        name="Screenshot Reporter",
        role="captures",
    ),
    EmployeeRole(
        profile="outreach_coordinator",
        name="Outreach Coordinator",
        role="outreach",
    ),
    EmployeeRole(
        profile="ops_checker",
        name="Operations Checker",
        role="operations",
    ),
    EmployeeRole(
        profile="knowledge_curator",
        name="Knowledge Curator",
        role="knowledge",
    ),
)

ROLE_PROFILES: tuple[str, ...] = tuple(role.profile for role in EMPLOYEE_ROLES)


def role_by_profile(profile: str) -> EmployeeRole | None:
    """Return the built-in role for *profile*, or ``None``."""
    for role in EMPLOYEE_ROLES:
        if role.profile == profile:
            return role
    return None


__all__ = [
    "EMPLOYEE_ROLES",
    "MAX_ROLE_NAME",
    "ROLE_PROFILES",
    "EmployeeRole",
    "role_by_profile",
]
