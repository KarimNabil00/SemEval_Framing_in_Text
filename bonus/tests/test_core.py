import pytest
from conftest import make_reply

from gateway.core import GatewayCore, build_backend
from gateway.errors import (
    GatewayError,
    InvalidInput,
    InvalidReply,
    QuotaExhausted,
    UpstreamTimeout,
    UpstreamUnavailable,
)
from gateway.mock import MockBackend
from gateway.upstream import SpaceBackend


def test_miss_then_hit(mock_settings):
    core = GatewayCore(mock_settings)
    first = core.predict("A paragraph.")
    second = core.predict("A paragraph.")
    assert (first["cached"], second["cached"]) == (False, True)
    assert core.backend.calls == 1
    assert first["source"] == second["source"] == "mock"
    assert first["predictions"] == second["predictions"]
    assert first["request_id"] != second["request_id"]


@pytest.mark.parametrize(
    ("mode", "error", "status"),
    [
        ("down", UpstreamUnavailable, 503),
        ("timeout", UpstreamTimeout, 504),
        ("quota", QuotaExhausted, 503),
        ("bad_reply", InvalidReply, 503),
    ],
)
def test_miss_followed_by_failure_has_no_prediction(mock_settings, mode, error, status):
    core = GatewayCore(mock_settings, backend=MockBackend(mode))
    with pytest.raises(error) as caught:
        core.predict("A paragraph.")
    assert caught.value.http_status == status
    assert set(caught.value.to_dict()) == {"error", "message", "upstream_may_have_run"}
    assert len(core.cache) == 0  # failures are never cached


def test_hit_is_served_while_upstream_is_down(mock_settings):
    core = GatewayCore(mock_settings)
    core.predict("Seen before.")
    core.backend.mode = "down"
    assert core.predict("Seen before.")["cached"] is True
    with pytest.raises(GatewayError):
        core.predict("Never seen.")


def test_invalid_input_never_reaches_upstream(mock_settings):
    core = GatewayCore(mock_settings)
    with pytest.raises(InvalidInput):
        core.predict("   ")
    assert core.backend.calls == 0


def test_text_is_sent_unchanged(mock_settings):
    seen = []

    class Recorder:
        source = "test"

        def predict(self, text):
            seen.append(text)
            return make_reply()

    GatewayCore(mock_settings, backend=Recorder()).predict(" a\n\nb ")
    assert seen == [" a\n\nb "]


def test_backend_follows_configuration_only(mock_settings, space_settings):
    assert isinstance(build_backend(mock_settings), MockBackend)
    assert isinstance(build_backend(space_settings), SpaceBackend)
