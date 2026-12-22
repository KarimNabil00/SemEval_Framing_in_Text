"""Checks on what comes in and on what the model service sends back.

Neither function changes the text or the numbers it checks.
"""

from __future__ import annotations

import math

from gateway.errors import InputTooLarge, InvalidInput, InvalidReply
from gateway.labels import LABELS


def validate_text(text: object, max_chars: int) -> str:
    if not isinstance(text, str) or not text.strip():
        raise InvalidInput()
    if len(text) > max_chars:
        raise InputTooLarge(f"Text is longer than {max_chars} characters.")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise InvalidInput("Text is not valid Unicode.") from None
    return text


def _unit_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and 0.0 <= value <= 1.0
    )


def validate_reply(reply: object) -> dict:
    """Accept a reply only if it has exactly the 14 labels, in order, well formed."""
    if not isinstance(reply, dict):
        raise InvalidReply()
    predictions = reply.get("predictions")
    if not isinstance(predictions, dict) or tuple(predictions) != LABELS:
        raise InvalidReply()
    for item in predictions.values():
        if not (
            isinstance(item, dict)
            and _unit_number(item.get("probability"))
            and _unit_number(item.get("threshold"))
            and isinstance(item.get("predicted"), bool)
        ):
            raise InvalidReply()
    # "predicted" is taken as sent: the Space decides it before rounding the numbers.
    chosen = [label for label in LABELS if predictions[label]["predicted"]]
    if reply.get("predicted_labels") != chosen:
        raise InvalidReply()
    if reply.get("number_of_predicted_labels") != len(chosen):
        raise InvalidReply()
    return reply
