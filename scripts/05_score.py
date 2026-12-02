"""Score a prediction TSV against gold annotations (and optionally the official scorer).

Usage:
    python scripts/05_score.py --gold path/to/subtask-1-annotations.txt \
        --pred submissions/dev_e1.tsv --out-dir results/e1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: E402,F401

from st1.data.readers import read_annotations, read_prediction_file  # noqa: E402
from st1.eval.metrics import micro_macro, per_label_table  # noqa: E402
from st1.eval.official import run_official_scorer  # noqa: E402
from st1.utils.logging import get_logger  # noqa: E402

log = get_logger("st1.score")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--scorer", default=None, help="Path to scorer-subtask-1.py")
    parser.add_argument("--frames", default="configs/labels.txt")
    args = parser.parse_args()

    gold_rows = read_annotations(args.gold)
    pred_rows = read_prediction_file(args.pred)

    gold_by_key = {(r.doc_id, r.start, r.end): r.labels for r in gold_rows}
    pred_by_key = {(r.doc_id, r.start, r.end): r.labels for r in pred_rows}

    missing = sorted(set(gold_by_key) - set(pred_by_key))
    extra = sorted(set(pred_by_key) - set(gold_by_key))
    if missing or extra:
        log.warning("key mismatch: %d missing, %d extra", len(missing), len(extra))

    keys = [key for key in gold_by_key if key in pred_by_key]
    gold = [list(gold_by_key[key]) for key in keys]
    pred = [list(pred_by_key[key]) for key in keys]

    scores = micro_macro(gold, pred)
    log.info("rows scored: %d", len(keys))
    log.info("micro-F1 = %.4f | macro-F1 = %.4f", scores["micro_f1"], scores["macro_f1"])

    table = per_label_table(gold, pred)
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
        table.to_csv(out_dir / "per_label.csv", index=False)

    if args.scorer:
        official = run_official_scorer(
            args.scorer,
            gold_path=args.gold,
            pred_path=args.pred,
            frames_path=args.frames,
        )
        log.info(
            "official scorer: micro-F1=%.4f macro-F1=%.4f",
            official["micro_f1"],
            official["macro_f1"],
        )
        if args.out_dir:
            (Path(args.out_dir) / "official_metrics.json").write_text(
                json.dumps(official, indent=2), encoding="utf-8"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
