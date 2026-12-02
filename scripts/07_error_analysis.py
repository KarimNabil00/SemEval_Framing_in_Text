"""Error analysis from out-of-fold predictions produced by 03_train.py.

Usage:
    python scripts/07_error_analysis.py --run runs/20261202-120000_e2_xlmr_para
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: E402,F401

from st1.constants import LABELS  # noqa: E402
from st1.eval.metrics import labels_from_probabilities, micro_macro, per_label_table  # noqa: E402
from st1.utils.logging import get_logger  # noqa: E402

log = get_logger("st1.errors")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--top-k", type=int, default=25)
    args = parser.parse_args()

    run_dir = Path(args.run)
    frame = pd.read_parquet(run_dir / "oof_rows.parquet")
    probabilities = np.load(run_dir / "oof_probabilities.npy")
    thresholds = json.loads((run_dir / "thresholds.json").read_text(encoding="utf-8"))["thresholds"]
    frame["labels"] = frame["labels"].map(lambda value: list(value))

    gold = frame["labels"].tolist()
    pred = labels_from_probabilities(probabilities, thresholds)
    scores = micro_macro(gold, pred)
    log.info("OOF micro-F1=%.4f macro-F1=%.4f", scores["micro_f1"], scores["macro_f1"])

    table = per_label_table(gold, pred)
    table["threshold"] = table["label"].map(dict(zip(LABELS, thresholds, strict=True)))
    table.to_csv(run_dir / "per_label_with_thresholds.csv", index=False)
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    gold_rate = float(np.mean([len(row) == 0 for row in gold]))
    pred_rate = float(np.mean([len(row) == 0 for row in pred]))
    log.info("frameless rate: gold=%.3f pred=%.3f", gold_rate, pred_rate)

    rows = []
    for label_idx, label in enumerate(LABELS):
        for row_idx, (gold_row, pred_row) in enumerate(zip(gold, pred, strict=True)):
            is_gold = label in gold_row
            is_pred = label in pred_row
            if is_gold == is_pred:
                continue
            rows.append(
                {
                    "label": label,
                    "error": "FP" if is_pred else "FN",
                    "confidence": float(probabilities[row_idx, label_idx]),
                    "doc_id": frame.iloc[row_idx]["doc_id"],
                    "text": str(frame.iloc[row_idx]["text"])[:300],
                }
            )
    errors = pd.DataFrame(rows)
    if not errors.empty:
        errors["margin"] = np.where(
            errors["error"] == "FP", errors["confidence"], 1.0 - errors["confidence"]
        )
        errors.sort_values("margin", ascending=False).head(args.top_k).to_csv(
            run_dir / "top_errors.csv", index=False
        )
        errors.groupby(["label", "error"]).size().unstack(fill_value=0).to_csv(
            run_dir / "error_counts.csv"
        )
    log.info("wrote error tables to %s", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
