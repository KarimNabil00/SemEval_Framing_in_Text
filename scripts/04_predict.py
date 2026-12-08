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
import sys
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
)
from st1.submit.writer import write_predictions  # noqa: E402
from st1.utils.logging import get_logger  # noqa: E402

log = get_logger("st1.predict")


def run_prediction(
    run_dir: Path,
    participant: Path,
    raw_dir: Path,
    out_path: Path,
    *,
    require_calibration: bool = False,
    allow_default_thresholds: bool = False,
) -> dict:
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    frame = frame_from_participant(participant, raw_dir)
    if not frame["offset_ok"].all():
        bad = int((~frame["offset_ok"]).sum())
        log.warning("%d rows have empty or whitespace-only spans", bad)

    predictor = Predictor.load(cfg, run_dir)
    probabilities = predict_dataframe(frame, cfg, predictor)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path.with_suffix(".npy"), probabilities)

    if allow_default_thresholds:
        log.warning("using explicit fallback thresholds of 0.5 for every label")
        thresholds = [0.5] * len(LABELS)
    else:
        artifact = load_threshold_artifact(
            run_dir, require_calibrated=require_calibration
        )
        thresholds = list(artifact.thresholds)
    labels = labels_from_probabilities(probabilities, thresholds)
    rows = read_participant(participant)
    write_predictions(rows, labels, out_path)

    frameless = sum(1 for row in labels if not row)
    stats = {
        "rows": len(rows),
        "documents": len({row.doc_id for row in rows}),
        "frameless": frameless,
        "frameless_rate": frameless / max(len(rows), 1),
        "mean_labels": float(np.mean([len(row) for row in labels])) if labels else 0.0,
        "output": str(out_path),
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
        "--require-calibration",
        action="store_true",
        help="Reject legacy threshold files that lack calibration provenance",
    )
    threshold_group.add_argument(
        "--allow-default-thresholds",
        action="store_true",
        help="Explicitly accept 0.5 for every label when no artifact exists",
    )
    args = parser.parse_args()

    run_prediction(
        Path(args.run),
        Path(args.participant),
        Path(args.raw_dir),
        Path(args.out),
        require_calibration=args.require_calibration,
        allow_default_thresholds=args.allow_default_thresholds,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
