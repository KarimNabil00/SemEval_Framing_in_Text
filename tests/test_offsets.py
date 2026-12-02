from __future__ import annotations

from st1.data.articles import article_title, load_article, normalize_ws, slice_span
from st1.data.build import frame_from_participant


def test_load_article_preserves_crlf(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"Title\r\n\r\nFirst para.\r\n\r\nSecond para.\r\n")
    text = load_article(path)
    assert "\r\n" in text
    assert text.count("\r\n") == 5


def test_load_article_keeps_bom(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"\xef\xbb\xbfTitle\r\n\r\nBody.\r\n")
    text = load_article(path)
    assert text.startswith("\ufeff")
    assert text.index("Body") == len("\ufeffTitle\r\n\r\n")


def test_slice_span_uses_character_offsets(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"Title\r\n\r\nFirst para.\r\n\r\nSecond para.\r\n")
    text = load_article(path)
    start = text.index("Second")
    assert slice_span(text, start, start + len("Second para.")) == "Second para."


def test_crlf_offsets_do_not_drift(tmp_path):
    """A span after several CRLFs must still slice correctly."""
    path = tmp_path / "a.txt"
    path.write_bytes(b"Title\r\n\r\nOne.\r\n\r\nTwo.\r\n\r\nThree.\r\n")
    text = load_article(path)
    start = text.index("Three.")
    assert text[start : start + 6] == "Three."


def test_normalize_ws_collapses_whitespace():
    assert normalize_ws("a\r\n\r\nb\t c") == "a b c"


def test_article_title_is_first_line(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"My Title\r\n\r\nBody.\r\n")
    assert article_title(load_article(path)) == "My Title"


def test_frame_from_participant_round_trip(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "doc.txt").write_bytes(b"Headline\r\n\r\nAlpha paragraph.\r\n\r\nBeta paragraph.\r\n")
    article = load_article(raw / "doc.txt")
    start = article.index("Beta")
    end = start + len("Beta paragraph.")
    participant = tmp_path / "part.txt"
    participant.write_text(f"doc.txt\t{start}\t{end}\n", encoding="utf-8")

    frame = frame_from_participant(participant, raw)
    assert len(frame) == 1
    assert frame.iloc[0]["text"] == "Beta paragraph."
    assert frame.iloc[0]["title"] == "Headline"
    assert bool(frame.iloc[0]["offset_ok"]) is True
