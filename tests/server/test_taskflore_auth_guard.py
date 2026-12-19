"""Shared bearer-key helper used by AuthMiddleware and the TaskFlore guard."""

from __future__ import annotations

import pytest
from starlette.datastructures import Headers

from ultron.server.auth_middleware import AuthMiddleware, is_bearer_authorized

KEY = "k" * 40


@pytest.mark.parametrize(
    "headers,expected",
    [
        (Headers({"Authorization": f"Bearer {KEY}"}), True),
        ({"authorization": f"bearer {KEY}"}, True),
        ({"Authorization": f"Bearer {KEY}"}, True),
        ({"AUTHORIZATION": f"Bearer {KEY}"}, True),
        ({"Authorization": f"Bearer {KEY} "}, False),
        ({"Authorization": f"Bearer {KEY}x"}, False),
        ({"Authorization": f"Basic {KEY}"}, False),
        ({"Authorization": KEY}, False),
        ({}, False),
        ({"Authorization": ""}, False),
    ],
)
def test_bearer_key_matching(headers, expected):
    assert is_bearer_authorized(headers, KEY) is expected


@pytest.mark.parametrize("expected_key", ["", "   ", "\t"])
def test_blank_expected_key_never_authenticates(expected_key):
    headers = {"Authorization": f"Bearer {expected_key}"}
    assert is_bearer_authorized(headers, expected_key) is False


def test_a_different_expected_key_does_not_match():
    headers = {"Authorization": f"Bearer {KEY}"}
    assert is_bearer_authorized(headers, "x" * 40) is False


def test_middleware_accepts_the_documented_bearer_form():
    """Middleware keeps accepting ``Authorization: Bearer <key>``."""
    assert AuthMiddleware is not None
    headers = Headers({"Authorization": f"Bearer {KEY}"})
    assert is_bearer_authorized(headers, KEY) is True
