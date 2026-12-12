"""Predict paragraphs for a participant file and write an official-format TSV.

Usage:
    python scripts/04_predict.py --run runs/20261202-120000_e1_tfidf \
        --participant data/raw/3_dev-set-nov-release/EN/subtask-1-participant.txt \
        --raw-dir data/raw/3_dev-set-nov-release/EN/raw-documents \
        --out submissions/dev_e1.tsv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: E402,F401

from st1.constants import LABELS  # noqa: E402
from st1.data.build import frame_from_participant  # noqa: E402
from st1.data.readers import read_participant  # noqa: E402
from st1.eval.metrics import labels_from_probabilities  # noqa: E402
from st1.infer.predict import (  # noqa: E402
    Predictor,
    load_threshold_artifact,
    predict_dataframe,
    verify_inference_metadata,
)
from st1.submit.writer import write_predictions  # noqa: E402
from st1.utils.logging import get_logger  # noqa: E402

log = get_logger("st1.predict")


class PredictionOutputError(RuntimeError):
    """Raised when a staged prediction file could not be finalized."""


def load_inference_config(run_dir: str | Path) -> tuple[dict, Path]:
    """Load the config used for inference.

    ``--fit-final`` writes ``inference_config.json`` with the *selected*
    candidate's resolved config (context mode, max_length). Prefer it over the
    run-level ``config.json``, which records the base nested protocol and is
    not necessarily the encoder configuration that produced ``model/``.
    """
    run_dir = Path(run_dir)
    inference_path = run_dir / "inference_config.json"
    path = inference_path if inference_path.exists() else run_dir / "config.json"
    return json.loads(path.read_text(encoding="utf-8")), path


def _staged_paths(out_path: Path) -> tuple[Path, Path, Path, Path]:
    """Return final and uniquely named staging paths.

    The final TSV/NPY are never touched until both staged files have been
    written successfully. ``uuid4`` keeps concurrent attempts from sharing a
    temporary file.
    """

    npy_path = out_path.with_suffix(".npy")
    token = f"{os.getpid()}.{uuid.uuid4().hex}"
    tsv_temp = out_path.with_name(f".{out_path.name}.{token}.tmp")
    npy_temp = npy_path.with_name(f".{npy_path.name}.{token}.tmp.npy")
    return npy_path, tsv_temp, npy_temp, out_path


def _remove_stale(*paths: Path) -> None:
    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _publish_outputs(staged: list[tuple[Path, Path]]) -> None:
    """Publish staged files only after every one exists.

    Multi-file publication cannot be a single atomic operation. The strategy is
    backup-then-replace: each existing final file is renamed to a unique backup,
    the staged file is moved into place, and the backups are deleted only after
    every replacement succeeds. Any failure removes only files published by this
    attempt and restores the original set, so a failed rerun never destroys a
    previous valid output.
    """

    backups: list[tuple[Path, Path]] = []
    published: list[Path] = []
    try:
        for temp, final in staged:
            if not temp.exists():
                raise PredictionOutputError(f"staged output is missing: {temp}")
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.exists():
                backup = final.with_name(
                    f".{final.name}.bak-{os.getpid()}-{uuid.uuid4().hex}"
                )
                os.replace(final, backup)
                backups.append((backup, final))
            os.replace(temp, final)
            published.append(final)
    except BaseException:
        for path in reversed(published):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        for backup, final in reversed(backups):
            if backup.exists():
                os.replace(backup, final)
        raise
    else:
        for backup, _ in backups:
            try:
                backup.unlink()
            except FileNotFoundError:
                pass


def run_prediction(
    run_dir: Path,
    participant: Path,
    raw_dir: Path,
    out_path: Path,
    *,
    require_calibration: bool = True,
    allow_legacy_calibration: bool = False,
    allow_default_thresholds: bool = False,
    allow_legacy_model_metadata: bool = False,
) -> dict:
    if allow_legacy_calibration and allow_default_thresholds:
        raise ValueError(
            "--allow-legacy-calibration and --allow-default-thresholds are mutually exclusive"
        )
    if allow_legacy_calibration:
        require_calibration = False

    run_dir = Path(run_dir)
    out_path = Path(out_path)
    participant = Path(participant)
    raw_dir = Path(raw_dir)

    # Never remove an existing final output up front. A failed attempt must
    # leave the previous valid TSV/NPY byte-identical.
    npy_path, tsv_temp, npy_temp, final_tsv = _staged_paths(out_path)
    _remove_stale(tsv_temp, npy_temp)

    cfg, config_path = load_inference_config(run_dir)

    # Resolve thresholds before loading the model or writing any output. A
    # missing/legacy artifact must fail before a submission file is produced.
    thresholds_source = "artifact"
    artifact = None
    if allow_default_thresholds:
        log.warning(
            "using explicit fallback thresholds of 0.5 for every label; this "
            "bypasses calibrated thresholds"
        )
        thresholds = [0.5] * len(LABELS)
        calibrated_on = "default_0.5"
        thresholds_source = "default"
    else:
        artifact = load_threshold_artifact(
            run_dir, require_calibrated=require_calibration
        )
        thresholds = list(artifact.thresholds)
        calibrated_on = artifact.calibrated_on
        if calibrated_on == "legacy":
            log.warning(
                "using legacy uncalibrated thresholds from %s; provenance is "
                "recorded as 'legacy' in the output metadata",
                run_dir / "thresholds.json",
            )

    frame = frame_from_participant(participant, raw_dir)
    if not frame["offset_ok"].all():
        bad = int((~frame["offset_ok"]).sum())
        log.warning("%d rows have empty or whitespace-only spans", bad)

    predictor = Predictor.load(cfg, run_dir)
    metadata = verify_inference_metadata(
        run_dir,
        artifact=artifact,
        cfg=cfg,
        config_path=config_path,
        predictor=predictor,
        require_calibration=require_calibration,
        allow_missing_artifact=allow_default_thresholds,
        require_model_metadata=not allow_legacy_model_metadata,
    )

    # Stage every output and only publish once prediction and validation have
    # fully succeeded. A failure removes only the unique staging files.
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        probabilities = predict_dataframe(frame, cfg, predictor)
        labels = labels_from_probabilities(probabilities, thresholds)
        rows = read_participant(participant)
        write_predictions(rows, labels, tsv_temp)
        np.save(npy_temp, probabilities)
        _publish_outputs([(npy_temp, npy_path), (tsv_temp, final_tsv)])
    except BaseException:
        _remove_stale(tsv_temp, npy_temp)
        raise

    frameless = sum(1 for row in labels if not row)
    stats = {
        "rows": len(rows),
        "documents": len({row.doc_id for row in rows}),
        "frameless": frameless,
        "frameless_rate": frameless / max(len(rows), 1),
        "mean_labels": float(np.mean([len(row) for row in labels])) if labels else 0.0,
        "output": str(out_path),
        "probabilities": str(npy_path),
        "inference_config": str(config_path),
        "thresholds_source": thresholds_source,
        "calibrated_on": calibrated_on,
        "strict_calibration": bool(require_calibration and not allow_default_thresholds),
        "strict_model_metadata": not allow_legacy_model_metadata,
        "metadata_verified": metadata is not None,
        "candidate": (metadata or {}).get("candidate"),
        "max_length": int(getattr(predictor, "max_length", 0)),
    }
    log.info(
        "wrote %d rows (%d docs), %.1f%% frameless, %.2f labels/row -> %s",
        stats["rows"],
        stats["documents"],
        100 * stats["frameless_rate"],
        stats["mean_labels"],
        out_path,
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Run directory produced by 03_train.py")
    parser.add_argument("--participant", required=True, help="subtask-1-participant.txt")
    parser.add_argument("--raw-dir", required=True, help="Folder with the raw .txt documents")
    parser.add_argument("--out", required=True, help="Destination TSV")
    threshold_group = parser.add_mutually_exclusive_group()
    threshold_group.add_argument(
        "--allow-legacy-calibration",
        action="store_true",
        help=(
            "Explicitly accept a legacy threshold file without calibration "
            "provenance. Strict calibration is the default."
        ),
    )
    threshold_group.add_argument(
        "--allow-default-thresholds",
        action="store_true",
        help="Explicitly accept 0.5 for every label when no artifact is used",
    )
    parser.add_argument(
        "--allow-legacy-model-metadata",
        action="store_true",
        help=(
            "Explicitly accept a run without st1_meta.json. Model identity and "
            "inference-config hashing are then unverified. This is independent "
            "of threshold strictness."
        ),
    )
    args = parser.parse_args()

    run_prediction(
        Path(args.run),
        Path(args.participant),
        Path(args.raw_dir),
        Path(args.out),
        allow_legacy_calibration=args.allow_legacy_calibration,
        allow_default_thresholds=args.allow_default_thresholds,
        allow_legacy_model_metadata=args.allow_legacy_model_metadata,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
