"""Build a ready-to-upload Codabench zip: predict -> validate -> package.

Usage:
    python scripts/06_make_submission.py --run runs/20261202-120000_e1_tfidf \
        --participant data/raw/3_dev-set-nov-release/EN/subtask-1-participant.txt \
        --raw-dir data/raw/3_dev-set-nov-release/EN/raw-documents \
        --out submissions/dev_e1.zip
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: E402,F401

from st1.data.validate import validate_submission  # noqa: E402
from st1.submit.package import make_submission_zip  # noqa: E402
from st1.utils.logging import get_logger  # noqa: E402

from importlib import import_module  # noqa: E402

log = get_logger("st1.submit")

run_prediction = import_module("04_predict").run_prediction


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--participant", required=True)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out", required=True, help="Destination .zip")
    parser.add_argument("--name", default="predictions.tsv", help="File name inside the zip")
    args = parser.parse_args()

    out_zip = Path(args.out)
    tsv_path = out_zip.with_suffix(".tsv")
    stats = run_prediction(
        Path(args.run), Path(args.participant), Path(args.raw_dir), tsv_path
    )

    checks = validate_submission(tsv_path, args.participant)
    log.info("structural validation passed: %s", checks)

    package = make_submission_zip(tsv_path, out_zip, arcname=args.name)
    metadata = {
        "run": str(args.run),
        "participant": str(args.participant),
        "predictions": str(tsv_path),
        "zip": str(package),
        "prediction_file_in_zip": args.name,
        **stats,
        **checks,
    }
    out_zip.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log.info("submission ready: %s", package)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
