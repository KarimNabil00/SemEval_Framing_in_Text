"""Cross-validation and full-data training orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from st1.constants import LABELS
from st1.data.build import label_matrix
from st1.data.splits import group_kfold_indices
from st1.eval.metrics import (
    labels_from_probabilities,
    micro_macro,
    per_label_table,
    tune_per_label_thresholds,
)
from st1.models.context import build_texts
from st1.models.linear import TfidfLinearModel
from st1.utils.logging import get_logger

log = get_logger("st1.train")


def _model_from_config(cfg: dict):
    model_cfg = cfg.get("model", {})
    if model_cfg.get("type") == "tfidf":
        features = cfg.get("features", {})
        classifier = cfg.get("classifier", {})
        return TfidfLinearModel(
            word_ngram=tuple(features.get("word_ngram", (1, 2))),
            char_ngram=tuple(features.get("char_ngram", (3, 5))),
            min_df=int(features.get("min_df", 2)),
            max_features=int(features.get("max_features", 200_000)),
            sublinear_tf=bool(features.get("sublinear_tf", True)),
            C=float(classifier.get("C", 4.0)),
            max_iter=int(classifier.get("max_iter", 2000)),
            class_weight=classifier.get("class_weight", "balanced"),
        )
    return None


def build_inputs(df: pd.DataFrame, cfg: dict) -> list[str]:
    context = cfg.get("context", {})
    return build_texts(
        df,
        mode=context.get("mode", "paragraph"),
        window=int(context.get("window", 1)),
    )


def _fit_predict(
    cfg: dict,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_dir: Path | None = None,
):
    train_texts = build_inputs(train_df, cfg)
    val_texts = build_inputs(val_df, cfg)
    train_y = label_matrix(train_df).to_numpy(dtype=np.float32)
    val_y = label_matrix(val_df).to_numpy(dtype=np.float32)

    model = _model_from_config(cfg)
    if model is not None:
        model.fit(train_texts, train_y)
        return model.predict_proba(val_texts)

    from st1.models.encoder import train_fold

    if output_dir is None:
        raise ValueError("Encoder training needs an output directory")
    return train_fold(
        cfg,
        train_texts=train_texts,
        train_labels=train_y,
        val_texts=val_texts,
        val_labels=val_y,
        output_dir=output_dir,
        train_groups=train_df["doc_id"].tolist(),
    )


def run_cv(df: pd.DataFrame, cfg: dict, *, run_dir: Path) -> dict:
    """Document-grouped CV; returns OOF probabilities and tuned thresholds."""
    labeled = df[df["is_labeled"]].reset_index(drop=True)
    if labeled.empty:
        raise ValueError("No labelled rows to train on")

    n_splits = int(cfg.get("train", {}).get("num_folds", 5))
    splits = group_kfold_indices(
        labeled["doc_id"], n_splits=n_splits, seed=int(cfg.get("seed", 42))
    )

    oof = np.zeros((len(labeled), len(LABELS)), dtype=np.float64)
    fold_rows = []

    for fold, (train_idx, val_idx) in enumerate(splits):
        train_df = labeled.iloc[train_idx]
        val_df = labeled.iloc[val_idx]
        log.info(
            "fold %d/%d: %d train / %d val paragraphs (%d docs)",
            fold + 1,
            len(splits),
            len(train_df),
            len(val_df),
            val_df["doc_id"].nunique(),
        )
        probs = _fit_predict(
            cfg, train_df, val_df, output_dir=run_dir / "folds" / f"fold{fold}"
        )
        oof[val_idx] = probs

        gold = labeled.iloc[val_idx]["labels"].tolist()
        pred = labels_from_probabilities(probs, 0.5)
        scores = micro_macro(gold, pred)
        fold_rows.append({"fold": fold, **scores})
        log.info("fold %d: micro-F1=%.4f macro-F1=%.4f", fold + 1, scores["micro_f1"], scores["macro_f1"])

    gold_all = labeled["labels"].tolist()
    tuned = tune_per_label_thresholds(
        gold_all,
        oof,
        grid=cfg.get("thresholds", {}).get("grid", [0.5]),
        start_threshold=float(cfg.get("train", {}).get("checkpoint_threshold", 0.25)),
        min_positives=int(cfg.get("thresholds", {}).get("per_label_min_positives", 50)),
    )
    tuned_pred = labels_from_probabilities(oof, tuned["thresholds"])
    tuned_scores = micro_macro(gold_all, tuned_pred)
    base_scores = micro_macro(gold_all, labels_from_probabilities(oof, 0.5))

    np.save(run_dir / "oof_probabilities.npy", oof)
    labeled[["doc_id", "start", "end", "text", "labels"]].to_parquet(
        run_dir / "oof_rows.parquet", index=False
    )
    per_label_table(gold_all, tuned_pred).to_csv(run_dir / "per_label.csv", index=False)

    result = {
        "folds": fold_rows,
        "oof_at_0.5": base_scores,
        "oof_tuned": tuned_scores,
        "thresholds": tuned,
        "num_folds": len(splits),
    }
    (run_dir / "cv_metrics.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    log.info(
        "OOF: micro-F1=%.4f macro-F1=%.4f (tuned, was %.4f at 0.5)",
        tuned_scores["micro_f1"],
        tuned_scores["macro_f1"],
        base_scores["micro_f1"],
    )
    return result


def train_full(df: pd.DataFrame, cfg: dict, *, run_dir: Path) -> Path:
    """Fit on every labelled row and persist the artefacts for inference."""
    labeled = df[df["is_labeled"]].reset_index(drop=True)
    texts = build_inputs(labeled, cfg)
    y = label_matrix(labeled).to_numpy(dtype=np.float32)

    model = _model_from_config(cfg)
    if model is not None:
        import joblib

        model.fit(texts, y)
        path = run_dir / "model.joblib"
        joblib.dump(model, path)
        return path

    from st1.models.encoder import fit_full

    model_dir = run_dir / "model"
    fit_full(cfg, texts=texts, labels=y, output_dir=model_dir, groups=labeled["doc_id"].tolist())
    return model_dir
