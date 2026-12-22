"""Client for the existing Hugging Face Space ``/predict`` endpoint.

Only the connection step is retried (once). A submitted job is never resent,
because it may already have used GPU quota.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import TimeoutError as FutureTimeout

from gateway.config import Settings
from gateway.errors import (
    GatewayError,
    QuotaExhausted,
    UpstreamError,
    UpstreamTimeout,
    UpstreamUnavailable,
)

log = logging.getLogger("framelens.upstream")
API_NAME = "/predict"


def _default_client_factory(settings: Settings):
    from gradio_client import Client  # imported late: mock mode does not need it

    return Client(
        settings.space_id,
        token=settings.hf_token,
        verbose=False,
        analytics_enabled=False,
        httpx_kwargs={"timeout": settings.http_timeout_s},
    )


class _Connection:
    """One connection attempt in a daemon thread, so that it can be given a deadline."""

    def __init__(self, factory: Callable[[], object]) -> None:
        self.client: object | None = None
        self.error: str | None = None
        self.thread = threading.Thread(target=self._run, args=(factory,), daemon=True)
        self.thread.start()

    def _run(self, factory: Callable[[], object]) -> None:
        try:
            self.client = factory()
        except Exception as exc:  # keep only the type: messages may hold secrets
            self.error = type(exc).__name__


class SpaceBackend:
    source = "space"

    def __init__(
        self,
        settings: Settings,
        client_factory: Callable[[Settings], object] = _default_client_factory,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._factory = client_factory
        self._sleep = sleep
        self._connection: _Connection | None = None
        self._lock = threading.Lock()

    def predict(self, text: str) -> object:
        client = self._connect()
        job = None
        try:
            job = client.submit(text, api_name=API_NAME)
            return job.result(timeout=self._settings.upstream_timeout_s)
        except (FutureTimeout, TimeoutError):
            if job is not None:
                job.cancel()  # best effort: the Space may keep working
            raise UpstreamTimeout() from None
        except Exception as exc:
            raise self._classify(exc) from None

    def _connect(self):
        with self._lock:
            for attempt in (1, 2):
                connection = self._connection
                if connection is None:
                    factory = lambda: self._factory(self._settings)  # noqa: E731
                    connection = self._connection = _Connection(factory)
                connection.thread.join(self._settings.connect_timeout_s)
                if connection.thread.is_alive():
                    # Keep it: a later request waits on it instead of starting another.
                    raise UpstreamUnavailable()
                if connection.client is not None:
                    return connection.client
                self._connection = None
                log.warning("connection attempt %d failed: %s", attempt, connection.error)
                if attempt == 1:
                    self._sleep(self._settings.connect_retry_delay_s)
            raise UpstreamUnavailable()

    def _classify(self, exc: Exception) -> GatewayError:
        text = f"{getattr(exc, 'title', '')} {exc}".lower()
        log.warning("prediction failed: %s", type(exc).__name__)
        if "quota" in text:
            return QuotaExhausted()
        if type(exc).__name__ != "AppError":  # not from the app, so reconnect next time
            with self._lock:
                self._connection = None
        return UpstreamError()
