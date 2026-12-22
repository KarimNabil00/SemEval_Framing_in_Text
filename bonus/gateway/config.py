"""Settings read from environment variables.

Every numeric default is an initial configuration assumption, not a measurement.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

BACKENDS = ("space", "mock")
MOCK_MODES = ("ok", "down", "timeout", "quota", "bad_reply")
DEFAULT_SPACE_ID = "thehobaa/framelens-api"
_SPACE_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*")


class ConfigError(ValueError):
    """The process must not start with this configuration."""


@dataclass(frozen=True)
class Settings:
    backend: str
    model_version: str
    space_id: str = DEFAULT_SPACE_ID
    hf_token: str | None = field(default=None, repr=False)  # never printed
    mock_mode: str = "ok"
    upstream_timeout_s: float = 90.0
    connect_timeout_s: float = 30.0
    http_timeout_s: float = 30.0
    connect_retry_delay_s: float = 2.0
    cache_max_entries: int = 500
    cache_ttl_s: float = 3600.0
    max_input_chars: int = 5000


def _number(env: Mapping[str, str], name: str, default, kind=float):
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = kind(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number") from None
    if not math.isfinite(value) or value <= 0:
        raise ConfigError(f"{name} must be greater than zero")
    return value


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env

    # No default: neither the real nor the mock backend is ever chosen silently.
    backend = env.get("FRAMELENS_BACKEND", "").strip()
    if backend not in BACKENDS:
        raise ConfigError("FRAMELENS_BACKEND must be set to 'space' or 'mock'")

    mock_mode = env.get("FRAMELENS_MOCK_MODE", "").strip()
    token = env.get("HF_TOKEN", "").strip() or None
    version = env.get("FRAMELENS_MODEL_VERSION", "").strip()
    space_id = env.get("FRAMELENS_SPACE_ID", "").strip() or DEFAULT_SPACE_ID

    if backend == "mock":
        if env.get("RENDER"):
            raise ConfigError("The mock backend is not allowed on Render")
        mock_mode = mock_mode or "ok"
        if mock_mode not in MOCK_MODES:
            raise ConfigError(f"FRAMELENS_MOCK_MODE must be one of {MOCK_MODES}")
        version = version or "mock"
        token = None  # a mock never needs the secret
    else:
        if mock_mode:
            raise ConfigError("FRAMELENS_MOCK_MODE is set but the backend is 'space'")
        if not token:
            raise ConfigError("HF_TOKEN is required for the 'space' backend")
        if not version:
            raise ConfigError("FRAMELENS_MODEL_VERSION is required for the 'space' backend")
        # Only a Hub id is accepted, so the token cannot be sent to another host.
        if not _SPACE_ID.fullmatch(space_id):
            raise ConfigError("FRAMELENS_SPACE_ID must look like 'owner/name'")

    return Settings(
        backend=backend,
        model_version=version,
        space_id=space_id,
        hf_token=token,
        mock_mode=mock_mode or "ok",
        upstream_timeout_s=_number(env, "FRAMELENS_UPSTREAM_TIMEOUT_S", 90.0),
        connect_timeout_s=_number(env, "FRAMELENS_CONNECT_TIMEOUT_S", 30.0),
        http_timeout_s=_number(env, "FRAMELENS_HTTP_TIMEOUT_S", 30.0),
        connect_retry_delay_s=_number(env, "FRAMELENS_CONNECT_RETRY_DELAY_S", 2.0),
        cache_max_entries=_number(env, "FRAMELENS_CACHE_MAX_ENTRIES", 500, int),
        cache_ttl_s=_number(env, "FRAMELENS_CACHE_TTL_S", 3600.0),
        max_input_chars=_number(env, "FRAMELENS_MAX_INPUT_CHARS", 5000, int),
    )
