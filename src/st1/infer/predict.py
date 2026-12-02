"""Inference: turn a trained run directory back into paragraph probabilities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from st1.constants import LABELS
from st1.models.context import build_texts


class Predictor:
    """Uniform interface over the TF-IDF and transformer artefacts."""

    def __init__(self, kind: str, obj, max_length: int = 256) -> None:
        self.kind = kind
        self.obj = obj
        self.max_length = max_length

    @classmethod
    def load(cls, cfg: dict, run_dir: str | Path) -> "Predictor":
        run_dir = Path(run_dir)
        max_length = int(cfg.get("data", {}).get("max_length", 256))
        linear_path = run_dir / "model.joblib"
        if linear_path.exists():
            import joblib

            return cls("tfidf", joblib.load(linear_path), max_length)

        model_dir = run_dir / "model"
        if not model_dir.exists():
            raise FileNotFoundError(
                f"No model found in {run_dir} (expected model.joblib or model/)"
            )
        return cls("encoder", model_dir, max_length)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if self.kind == "tfidf":
            return self.obj.predict_proba(texts)
        from st1.models.encoder import predict_texts

        return predict_texts(self.obj, texts, max_length=self.max_length)


def predict_dataframe(df: pd.DataFrame, cfg: dict, predictor: Predictor) -> np.ndarray:
    context = cfg.get("context", {})
    texts = build_texts(
        df,
        mode=context.get("mode", "paragraph"),
        window=int(context.get("window", 1)),
    )
    return predictor.predict_proba(texts)


def load_thresholds(run_dir: str | Path) -> list[float]:
    path = Path(run_dir) / "thresholds.json"
    if not path.exists():
        return [0.5] * len(LABELS)
    data = json.loads(path.read_text(encoding="utf-8"))
    thresholds = data["thresholds"] if isinstance(data, dict) else data
    if len(thresholds) != len(LABELS):
        raise ValueError(f"Expected {len(LABELS)} thresholds, got {len(thresholds)}")
    return [float(value) for value in thresholds]
