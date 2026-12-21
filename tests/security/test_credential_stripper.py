from __future__ import annotations


def test_strips_openai_key():
    from ultron.security.credential_stripper import CredentialStripper

    stripper = CredentialStripper()
    text = (
        "Error: auth failed with key "
        "sk-proj-abc123def456ghi789jkl012mno345pqr678stu901vwx234"
    )
    result = stripper.strip(text)
    assert "sk-proj-" not in result
    assert "[REDACTED:" in result


def test_strips_aws_key():
    from ultron.security.credential_stripper import CredentialStripper

    stripper = CredentialStripper()
    text = "Using credentials AKIAIOSFODNN7EXAMPLE for access"
    result = stripper.strip(text)
    assert "AKIA" not in result
    assert "[REDACTED:" in result


def test_strips_github_token():
    from ultron.security.credential_stripper import CredentialStripper

    stripper = CredentialStripper()
    text = "Token: ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghij"
    result = stripper.strip(text)
    assert "ghp_" not in result


def test_preserves_normal_text():
    from ultron.security.credential_stripper import CredentialStripper

    stripper = CredentialStripper()
    text = "The function returned 42 results."
    result = stripper.strip(text)
    assert result == text


def test_tool_output_wrapping():
    from ultron.security.credential_stripper import wrap_tool_output

    content = "Search results: found 3 items"
    wrapped = wrap_tool_output("web_search", content, success=True)
    assert '<tool_result name="web_search" status="success">' in wrapped
    assert "Search results" in wrapped
    assert "</tool_result>" in wrapped


def test_strips_google_api_key():
    from ultron.security.credential_stripper import CredentialStripper

    stripper = CredentialStripper()
    text = "Request failed with AIzaSyA1234567890abcdefghijklmnopqrstuv"
    result = stripper.strip(text)
    assert "AIza" not in result
    assert "[REDACTED:google_key]" in result


def test_strips_google_key_in_query_string():
    from ultron.security.credential_stripper import CredentialStripper

    stripper = CredentialStripper()
    text = (
        "POST https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini:streamGenerateContent?alt=sse&key=AIzaSySecretValue1234567890"
    )
    result = stripper.strip(text)
    assert "AIzaSySecret" not in result
    assert "key=[REDACTED:query_key]" in result
    # The rest of the URL is preserved for debugging.
    assert "alt=sse" in result


def test_strips_fine_grained_github_and_slack_tokens():
    from ultron.security.credential_stripper import CredentialStripper

    stripper = CredentialStripper()
    text = (
        "github_pat_11ABCDEFG0123456789_abcdefghij "
        "xoxp-123456789012-abcdefghijklmnopqrstuvwx"
    )
    result = stripper.strip(text)
    assert "github_pat_" not in result
    assert "xoxp-" not in result


def test_normal_text_with_key_word_is_not_redacted():
    from ultron.security.credential_stripper import CredentialStripper

    stripper = CredentialStripper()
    text = "The monkey inspected the keys and the keyboard."
    assert stripper.strip(text) == text
