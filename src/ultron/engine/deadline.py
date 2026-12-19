"""Per-request inference deadline propagated through context variables.

The server runs synchronous inference in a worker thread and awaits it with
``asyncio.wait_for``. Python threads cannot be interrupted portably, so the
same absolute deadline is also published through a context variable: the cloud
engine reads the remaining budget at the moment it issues an upstream call
and hands that budget to the provider SDK/client. Retries are disabled for
deadline-bounded calls so a retry can never outlive the deadline it was given.

When no deadline is active (the normal OpenUltron server) every helper here is
a no-op and provider call shapes stay unchanged.
"""

from __future__ import annotations

import contextvars
import math
import time
from collections.abc import Iterator
from contextlib import contextmanager

_active_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "ultron_inference_deadline", default=None
)
# Provider SDKs reject zero/negative timeouts; clamp to a tiny positive budget
# so an almost-expired deadline surfaces as a prompt upstream timeout instead
# of a client-side parameter error.
_MIN_CALL_TIMEOUT_SECONDS = 0.01


@contextmanager
def inference_deadline(seconds: float | None) -> Iterator[None]:
    """Bound inference calls made in this context to *seconds* from now."""
    if seconds is None:
        yield
        return
    value = float(seconds)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Inference deadline must be a positive number of seconds")
    token = _active_deadline.set(time.monotonic() + value)
    try:
        yield
    finally:
        _active_deadline.reset(token)


def remaining_seconds() -> float | None:
    """Return seconds left before the active deadline, or ``None`` if unbounded."""
    deadline = _active_deadline.get()
    if deadline is None:
        return None
    return max(deadline - time.monotonic(), 0.0)


def bounded_timeout(default_seconds: float) -> float:
    """Clamp *default_seconds* to the active deadline when one is set."""
    remaining = remaining_seconds()
    if remaining is None:
        return default_seconds
    return max(min(default_seconds, remaining), _MIN_CALL_TIMEOUT_SECONDS)


__all__ = [
    "bounded_timeout",
    "inference_deadline",
    "remaining_seconds",
]
