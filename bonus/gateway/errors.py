"""Errors the gateway can return. None of them ever carries a prediction.

Messages are fixed text, so upstream details and secrets cannot leak into them.
"""

from __future__ import annotations


class GatewayError(Exception):
    code = "gateway_error"
    http_status = 500
    message = "The request could not be completed."
    upstream_may_have_run = False

    def __init__(self, message: str | None = None) -> None:
        self.message = message or type(self).message
        super().__init__(self.message)

    def to_dict(self) -> dict:
        return {
            "error": self.code,
            "message": self.message,
            "upstream_may_have_run": self.upstream_may_have_run,
        }


class InvalidInput(GatewayError):
    code = "invalid_input"
    http_status = 422
    message = "Text must be a non-empty string."


class InputTooLarge(GatewayError):
    code = "input_too_large"
    http_status = 413
    message = "Text is longer than the allowed maximum."


class UpstreamUnavailable(GatewayError):
    """The job was never submitted."""

    code = "upstream_unavailable"
    http_status = 503
    message = "The model service could not be reached."


class QuotaExhausted(GatewayError):
    code = "quota_exhausted"
    http_status = 503
    message = "The model service has no GPU quota left."


class UpstreamTimeout(GatewayError):
    code = "upstream_timeout"
    http_status = 504
    message = "The model service did not answer in time."
    upstream_may_have_run = True


class UpstreamError(GatewayError):
    """The job was submitted and then failed."""

    code = "upstream_error"
    http_status = 503
    message = "The model service failed to process the request."
    upstream_may_have_run = True


class InvalidReply(GatewayError):
    code = "invalid_upstream_reply"
    http_status = 503
    message = "The model service returned an unexpected reply."
    upstream_may_have_run = True
