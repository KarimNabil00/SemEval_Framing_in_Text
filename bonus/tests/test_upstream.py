"""SpaceBackend against a fake gradio client. No network is used."""

import dataclasses
import logging
import threading
from concurrent.futures import TimeoutError as FutureTimeout

import pytest
from conftest import FAKE_TOKEN, make_reply

from gateway.errors import QuotaExhausted, UpstreamError, UpstreamTimeout, UpstreamUnavailable
from gateway.upstream import SpaceBackend


class AppError(ValueError):
    """Same class name as gradio_client's application error."""


class Job:
    def __init__(self, outcome):
        self.outcome, self.cancelled, self.timeout = outcome, False, None

    def result(self, timeout):
        self.timeout = timeout
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    def cancel(self):
        self.cancelled = True


class Client:
    def __init__(self, outcome):
        self.outcome, self.jobs, self.sent = outcome, [], []

    def submit(self, text, api_name):
        self.sent.append((text, api_name))
        self.jobs.append(Job(self.outcome))
        return self.jobs[-1]


def backend_for(settings, *outcomes):
    """Each outcome is a client, or an exception raised while connecting."""
    remaining, attempts, sleeps = list(outcomes), [], []

    def factory(_settings):
        attempts.append(1)
        item = remaining.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return SpaceBackend(settings, factory, sleeps.append), attempts, sleeps


def test_success_uses_predict_endpoint_and_timeout(space_settings):
    client = Client(make_reply())
    backend, attempts, _ = backend_for(space_settings, client)
    assert backend.predict("t") == make_reply()
    backend.predict("u")
    assert client.sent == [("t", "/predict"), ("u", "/predict")]
    assert client.jobs[0].timeout == 90.0
    assert len(attempts) == 1  # the connection is reused


def test_connection_is_retried_once_then_succeeds(space_settings):
    backend, attempts, sleeps = backend_for(space_settings, OSError(), Client(make_reply()))
    assert backend.predict("t") == make_reply()
    assert (len(attempts), sleeps) == (2, [2.0])


def test_connection_gives_up_after_two_attempts(space_settings):
    backend, attempts, _ = backend_for(space_settings, OSError(), OSError(), Client(None))
    with pytest.raises(UpstreamUnavailable):
        backend.predict("t")
    assert len(attempts) == 2


def test_hanging_connection_hits_deadline_and_is_not_duplicated(space_settings):
    release, attempts = threading.Event(), []

    def factory(_settings):
        attempts.append(1)
        release.wait(5)
        return Client(make_reply())

    settings = dataclasses.replace(space_settings, connect_timeout_s=0.05)
    backend = SpaceBackend(settings, factory)
    try:
        for _ in range(2):
            with pytest.raises(UpstreamUnavailable):
                backend.predict("t")
        assert len(attempts) == 1
    finally:
        release.set()


def test_timeout_cancels_and_does_not_resend(space_settings):
    client = Client(FutureTimeout())
    backend, _, _ = backend_for(space_settings, client)
    with pytest.raises(UpstreamTimeout):
        backend.predict("t")
    assert len(client.jobs) == 1 and client.jobs[0].cancelled


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (AppError("You have exceeded your GPU quota"), QuotaExhausted),
        (AppError("something broke"), UpstreamError),
        (ConnectionError("dropped"), UpstreamError),
    ],
)
def test_failures_after_submit_are_not_retried(space_settings, raised, expected):
    client = Client(raised)
    backend, _, _ = backend_for(space_settings, client)
    with pytest.raises(expected):
        backend.predict("t")
    assert len(client.jobs) == 1


def test_reconnects_after_a_dropped_connection(space_settings):
    backend, attempts, _ = backend_for(
        space_settings, Client(ConnectionError()), Client(make_reply())
    )
    with pytest.raises(UpstreamError):
        backend.predict("t")
    assert backend.predict("t") == make_reply()
    assert len(attempts) == 2


def test_secrets_reach_neither_errors_nor_logs(space_settings, caplog):
    leak = RuntimeError(f"401 for token {FAKE_TOKEN}")
    backend, _, _ = backend_for(space_settings, Client(leak))
    with caplog.at_level(logging.DEBUG), pytest.raises(UpstreamError) as caught:
        backend.predict("private article text")
    shown = f"{caught.value} {caught.value.to_dict()} {caplog.text}"
    assert FAKE_TOKEN not in shown and "private article" not in shown
    assert caught.value.__suppress_context__
