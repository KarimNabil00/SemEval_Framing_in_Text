"""API tests that need no GPU, no torch and no Hugging Face access."""

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.engines import N, parse_thresholds
from app.labels import LABELS
from app.main import create_app
from app.textproc import build_texts, split_paragraphs

ARTICLE = "The court issued a ruling on the tax law.\n\nVoters said in a poll that costs are too high.\n\nPolice made an arrest."


class FakeModel:
    name = "transformer"
    model_id = "fake/model"
    candidate = "fake"
    context_mode = "paragraph"
    context_window = 1
    max_length = 256
    thresholds = np.full(N, 0.5)
    thresholds_source = "test"
    device = "cpu"
    delay = 0.0

    def predict(self, texts):
        time.sleep(self.delay)
        out = np.full((len(texts), N), 0.1)
        out[:, LABELS.index("Economic")] = 0.9
        return out


def make(model=False, **kw):
    s = Settings(model_repo_id="fake/model" if model else "", cache_size=kw.pop("cache_size", 16),
                 admin_token="secret", **kw)
    app = create_app(s)
    svc = app.state.service
    if model:
        svc.primary = FakeModel()
        svc.state = "ready"
    return TestClient(app), svc


def test_split_paragraphs():
    assert len(split_paragraphs(ARTICLE)) == 3
    assert split_paragraphs("a\nb\nc") == ["a", "b", "c"]  # no blank lines -> one per line
    assert split_paragraphs("  \n\n ") == []


def test_build_texts_matches_training_format():
    out = build_texts(["p1", "p2", "p3"], "T", "title_neighbours", 1)
    assert out[0] == "p1 | T | p2"
    assert out[1] == "p2 | T | p1 | p3"
    assert build_texts(["x  y"], "T", "paragraph") == ["x y"]


def test_thresholds_reorder_and_validate():
    labels = list(reversed(LABELS))
    arr, src = parse_thresholds({"labels": labels, "thresholds": list(np.linspace(0.1, 0.9, N))}, 0.5)
    assert src == "thresholds.json" and arr[LABELS.index(labels[0])] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        parse_thresholds([0.5] * 3, 0.5)
    assert parse_thresholds(None, 0.4)[1] == "default"


def test_demo_mode():
    c, _ = make(model=False)
    r = c.post("/api/analyze", json={"text": ARTICLE})
    assert r.status_code == 200
    d = r.json()
    assert d["demo"] is True and d["engine"] == "lexicon" and not d["degraded"]
    assert len(d["paragraphs"]) == 3 and len(d["paragraphs"][0]["frames"]) == 14
    h = c.get("/api/health").json()
    assert h["model_state"] == "demo"


def test_validation_errors():
    c, _ = make()
    assert c.post("/api/analyze", json={"text": ""}).status_code == 422
    assert c.post("/api/analyze", json={"text": "  \n\n  "}).status_code == 422
    assert c.post("/api/analyze", json={"text": "x" * 20001}).status_code == 413
    assert c.get("/api/labels").json()[0]["id"] == LABELS[0]


def test_model_path_and_cache():
    c, svc = make(model=True)
    d = c.post("/api/analyze", json={"text": ARTICLE}).json()
    assert d["engine"] == "transformer" and not d["degraded"] and not d["cached"]
    assert d["paragraphs"][0]["predicted"] == ["Economic"]
    assert c.post("/api/analyze", json={"text": ARTICLE}).json()["cached"] is True
    assert svc.stats["cache_hits"] == 1


def test_failure_switch_falls_back():
    c, _ = make(model=True)
    assert c.post("/api/admin/model", json={"enabled": False}).status_code == 401
    ok = c.post("/api/admin/model", json={"enabled": False}, headers={"X-Admin-Token": "secret"})
    assert ok.json() == {"model_enabled": False}
    d = c.post("/api/analyze", json={"text": ARTICLE}).json()
    assert d["degraded"] is True and d["engine"] == "lexicon"
    c.post("/api/admin/model", json={"enabled": True}, headers={"X-Admin-Token": "secret"})
    assert c.post("/api/analyze", json={"text": ARTICLE + " x"}).json()["engine"] == "transformer"


def test_slow_model_times_out_to_fallback():
    c, svc = make(model=True, model_timeout_s=0.1)
    svc.primary.delay = 0.6
    d = c.post("/api/analyze", json={"text": ARTICLE}).json()
    assert d["degraded"] and d["engine"] == "lexicon"
    svc.primary.delay = 0.0


def test_primary_exception_falls_back():
    c, svc = make(model=True)
    svc.primary.predict = lambda texts: (_ for _ in ()).throw(RuntimeError("boom"))
    d = c.post("/api/analyze", json={"text": ARTICLE}).json()
    assert d["degraded"] and "transformer" in d["degraded_reason"]


def test_admin_disabled_without_token():
    app = create_app(Settings(cache_size=0))
    assert TestClient(app).post("/api/admin/model", json={"enabled": False}).status_code == 404


def test_frontend_is_served():
    c, _ = make()
    r = c.get("/")
    assert r.status_code == 200 and "Framing in the News" in r.text
