from app.engines import LexiconEngine
from app.labels import LABELS


def test_single_keyword_flags_frame():
    e = LexiconEngine()
    p = e.predict(["The Senate vote on the tax bill."])[0]
    flagged = {LABELS[i] for i in range(len(LABELS)) if p[i] >= e.thresholds[i]}
    assert {"Political", "Economic"} <= flagged
