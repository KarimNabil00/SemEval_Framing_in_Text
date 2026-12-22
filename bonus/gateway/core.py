"""The request path: validate, look in the cache, call upstream, check, store."""

from __future__ import annotations

import uuid
from typing import Protocol

from gateway.cache import ResultCache, cache_key
from gateway.config import Settings
from gateway.mock import MockBackend
from gateway.upstream import SpaceBackend
from gateway.validation import validate_reply, validate_text


class Backend(Protocol):
    source: str

    def predict(self, text: str) -> object: ...


def build_backend(settings: Settings) -> Backend:
    if settings.backend == "space":
        return SpaceBackend(settings)
    if settings.backend == "mock":
        return MockBackend(settings.mock_mode)
    raise ValueError(f"unknown backend {settings.backend!r}")  # never guess


class GatewayCore:
    def __init__(
        self,
        settings: Settings,
        backend: Backend | None = None,
        cache: ResultCache | None = None,
    ) -> None:
        self.settings = settings
        self.backend = backend or build_backend(settings)
        self.cache = cache or ResultCache(settings.cache_max_entries, settings.cache_ttl_s)

    def predict(self, text: object) -> dict:
        """Return a result, or raise ``GatewayError``. A failure has no prediction."""
        text = validate_text(text, self.settings.max_input_chars)
        key = cache_key(text, self.settings.model_version)

        result = self.cache.get(key)
        cached = result is not None
        if not cached:
            result = validate_reply(self.backend.predict(text))
            self.cache.put(key, result)

        return {
            **result,
            "cached": cached,
            "source": self.backend.source,
            "request_id": uuid.uuid4().hex,
        }
