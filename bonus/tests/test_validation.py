import pytest
from conftest import make_reply

from gateway.errors import InputTooLarge, InvalidInput, InvalidReply
from gateway.labels import LABELS
from gateway.validation import validate_reply, validate_text


@pytest.mark.parametrize("text", ["", "  \n\t ", None, 5, "bad \ud800"])
def test_invalid_text(text):
    with pytest.raises(InvalidInput):
        validate_text(text, 100)


def test_length_limit():
    assert validate_text("a" * 10, 10) == "a" * 10
    with pytest.raises(InputTooLarge):
        validate_text("a" * 11, 10)


def test_text_is_not_modified():
    text = "  Two\n\nlines,   spaced.  "
    assert validate_text(text, 100) == text


def test_good_reply_is_returned_unchanged():
    reply = make_reply("Economic", "Political")
    assert validate_reply(reply) == make_reply("Economic", "Political")


def _reorder(reply):
    reply["predictions"] = dict(reversed(list(reply["predictions"].items())))


def _set(key, value):
    return lambda reply: reply["predictions"][LABELS[0]].update({key: value})


@pytest.mark.parametrize(
    "damage",
    [
        lambda r: r["predictions"].pop(LABELS[0]),
        lambda r: r["predictions"].update(Extra={}),
        _reorder,
        _set("probability", 1.5),
        _set("probability", float("nan")),
        _set("probability", "0.5"),
        _set("threshold", None),
        _set("predicted", 1),
        lambda r: r.update(predicted_labels=["Economic"]),
        lambda r: r.update(number_of_predicted_labels=3),
        lambda r: r.pop("predictions"),
    ],
)
def test_malformed_reply_is_rejected(damage):
    reply = make_reply()
    damage(reply)
    with pytest.raises(InvalidReply):
        validate_reply(reply)
