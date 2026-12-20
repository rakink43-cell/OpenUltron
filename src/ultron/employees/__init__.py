"""AI-employee supervision: guarded execution, artifacts and progress.

Behavioral design reference: the ``AryaBandhu/jiwa`` desktop assistant was
audited in ``docs/jiwa-audit.md``. The review-enforcing subset of its action
guard, attempt claims, file validation and progress reporting is reimplemented
here in Python for OpenUltron; no code is copied verbatim and the hands-free
default is deliberately not ported.

Entry points:

* :mod:`ultron.employees.employee_guard` — duplicate-action claims, typed-text
  memory, cancellation tokens and the running/verified/partial/stopped
  progress tracker.
* :mod:`ultron.employees.employee_policy` — risk classification, review-mode
  enforcement, capability checks, redacted credential status and fixed
  failure sentences.
* :mod:`ultron.employees.employee_artifacts` — filename/folder/email/PNG
  validation and regular-file identity checks for real execution outputs.
* :mod:`ultron.employees.employee_service` — SQLite-backed employee,
  execution and artifact records plus background execution/cancellation.
"""

from __future__ import annotations

__all__: list[str] = []
