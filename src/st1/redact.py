"""Credential redaction for logs, provenance and shell error messages.

The notebook and CLI wrappers print commands before running them. Those
commands can embed a clone URL with a personal access token, or inline
``TOKEN=...`` secrets, so every command is funnelled through these pure
helpers. They are deliberately conservative: if a value looks like a secret it
is replaced, and userinfo in any URL is dropped even when it does not look like
a token.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

_URL_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s'\"]+")
_TOKEN_RE = re.compile(
    r"\b(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]+|glpat-[A-Za-z0-9_\-]{10,})\b"
)
_USERINFO_RE = re.compile(r"(?i)([a-z][a-z0-9+.-]*://)[^/\s@]+@")
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(password|passwd|token|secret|api[_-]?key)=(['\"]?)[^\s'\"]+\2"
)


def redact_secrets(text: object) -> str:
    """Remove known token shapes and ``key=secret`` assignments."""
    redacted = str(text)
    redacted = _USERINFO_RE.sub(r"\1***@", redacted)
    redacted = _TOKEN_RE.sub("***", redacted)
    redacted = _SECRET_ASSIGNMENT_RE.sub(r"\1=***", redacted)
    return redacted


def redact_url(url: object) -> str:
    """Drop URL userinfo (``user:token@``) and inline secrets before logging."""
    text = str(url)
    try:
        parts = urlsplit(text)
    except ValueError:
        return redact_secrets(text)
    if not parts.scheme or not parts.netloc:
        return redact_secrets(text)
    netloc = parts.netloc
    if "@" in netloc:
        netloc = "***@" + netloc.rsplit("@", 1)[1]
    without_userinfo = urlunsplit(
        (parts.scheme, netloc, parts.path, parts.query, parts.fragment)
    )
    return redact_secrets(without_userinfo)


def redact_command(command: object) -> str:
    """Redact every URL/credential inside a shell command string."""
    redacted_urls = _URL_RE.sub(
        lambda match: redact_url(match.group(0)), str(command)
    )
    return redact_secrets(redacted_urls)


__all__ = ["redact_command", "redact_secrets", "redact_url"]
