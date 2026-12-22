"""Stand-in for the Space, for tests and local development only.

Its "ok" reply is deliberately empty (every score 0.0) and every gateway result
made from it is marked ``source: mock``.
"""

from __future__ import annotations

from gateway.errors import QuotaExhausted, UpstreamTimeout, UpstreamUnavailable
from gateway.labels import LABELS

_FAILURES = {
    "down": UpstreamUnavailable,
    "timeout": UpstreamTimeout,
    "quota": QuotaExhausted,
}


class MockBackend:
    source = "mock"

    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode
        self.calls = 0

    def predict(self, text: str) -> object:
        self.calls += 1
        if self.mode in _FAILURES:
            raise _FAILURES[self.mode]()
        if self.mode == "bad_reply":
            return {"predictions": {}}
        empty = {"probability": 0.0, "threshold": 1.0, "predicted": False}
        return {
            "predicted_labels": [],
            "number_of_predicted_labels": 0,
            "predictions": {label: dict(empty) for label in LABELS},
        }
