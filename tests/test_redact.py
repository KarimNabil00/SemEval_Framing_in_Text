"""Credential redaction used by the Kaggle notebook and shell wrappers."""

from __future__ import annotations

import pytest

from st1.redact import redact_command, redact_secrets, redact_url


def test_url_userinfo_is_removed_but_host_and_path_survive():
    url = "https://user:ghp_abcdefghijklmnopqrstuvwxyz0123456789@github.com/org/repo.git"
    redacted = redact_url(url)
    assert "user" not in redacted
    assert "ghp_" not in redacted
    assert redacted.startswith("https://***@github.com/org/repo.git")


def test_url_without_userinfo_is_unchanged():
    url = "https://github.com/org/repo.git"
    assert redact_url(url) == url


@pytest.mark.parametrize(
    "secret",
    [
        "ghp_" + "a" * 36,
        "github_pat_11ABCDEFG0123456789_abcdefghijklmnop",
        "glpat-abcdefghijklmnop",
    ],
)
def test_known_token_shapes_are_redacted(secret):
    assert secret not in redact_secrets(f"token is {secret} here")
    assert "***" in redact_secrets(f"token is {secret} here")


@pytest.mark.parametrize(
    "text",
    [
        "PASSWORD=hunter2",
        "password='hunter2'",
        "api_key=abc123",
        "API-KEY=abc123",
        "TOKEN=abc123",
        'secret="abc123"',
    ],
)
def test_secret_assignments_are_redacted(text):
    redacted = redact_secrets(text)
    assert "abc123" not in redacted
    assert "hunter2" not in redacted
    assert "***" in redacted


def test_redact_secrets_is_idempotent():
    text = "git clone https://u:t@github.com/o/r secret=abc"
    once = redact_command(text)
    assert redact_command(once) == once


def test_command_redaction_handles_multiple_urls_and_quotes():
    command = (
        'git clone --branch "main" '
        '"https://user:token@github.com/org/repo.git" && '
        "curl -H 'Authorization: token=abc123' https://example.com/x"
    )
    redacted = redact_command(command)
    assert "user:token" not in redacted
    assert "token=abc123" not in redacted
    assert "https://example.com/x" in redacted
    assert "git clone --branch" in redacted
