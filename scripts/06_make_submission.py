"""Build a ready-to-upload Codabench zip: predict -> validate -> package.

Usage:
    python scripts/06_make_submission.py --run runs/20261202-120000_e1_tfidf \
        --participant data/raw/3_dev-set-nov-release/EN/subtask-1-participant.txt \
        --raw-dir data/raw/3_dev-set-nov-release/EN/raw-documents \
        --out submissions/dev_e1.zip

    # Package an already validated prediction TSV without loading the model:
    python scripts/06_make_submission.py --from-tsv submissions/dev_e1.tsv \
        --participant data/raw/3_dev-set-nov-release/EN/subtask-1-participant.txt \
        --out submissions/dev_e1.zip
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import uuid
from importlib import import_module
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _bootstrap  # noqa: E402,F401

from st1.data.validate import validate_submission  # noqa: E402
from st1.submit.package import (  # noqa: E402
    make_submission_zip,
    verify_submission_zip,
)
from st1.train.artifacts import sha256_file, write_json_atomic  # noqa: E402
from st1.utils.logging import get_logger  # noqa: E402

log = get_logger("st1.submit")

run_prediction = import_module("04_predict").run_prediction


def _remove_stale(*paths: Path) -> None:
    for path in paths:
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def _remove_tree(path: Path) -> None:
    shutil.rmtree(path, ignore_errors=True)


def _expunge(path: Path) -> None:
    path = Path(path)
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        _remove_tree(path)


def _new_staging_dir(out_zip: Path) -> Path:
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(prefix=f".{out_zip.stem}.staging-", dir=out_zip.parent)
    )


def _publish_outputs(
    staged: list[tuple[Path, Path]],
    *,
    verify=None,
) -> None:
    """Backup-then-replace a submission output set.

    Multi-file publication is not one atomic OS operation. This strategy keeps
    every pre-existing target untouched until all staged files are ready, then
    renames old targets to unique backups, moves new files into place, runs an
    optional post-publication verification, and only then deletes the backups.
    Any failure removes only the files published by this attempt and restores
    the previous set byte-for-byte.

    Commit order is data first, container second, metadata last; the metadata
    file is the commit marker. If the process dies mid-publish the backups stay
    on disk (hidden files) so the previous set can be recovered manually.
    """

    backups: list[tuple[Path, Path]] = []
    published: list[Path] = []
    try:
        for temp, final in staged:
            if not temp.exists():
                raise FileNotFoundError(f"staged output is missing: {temp}")
            final.parent.mkdir(parents=True, exist_ok=True)
            if final.exists():
                backup = final.with_name(
                    f".{final.name}.bak-{os.getpid()}-{uuid.uuid4().hex}"
                )
                os.replace(final, backup)
                backups.append((backup, final))
            os.replace(temp, final)
            published.append(final)
        if verify is not None:
            verify()
    except BaseException:
        for path in reversed(published):
            _expunge(path)
        for backup, final in reversed(backups):
            if backup.exists():
                os.replace(backup, final)
        raise
    else:
        for backup, _ in backups:
            _expunge(backup)


def package_verified(
    tsv_path: Path,
    zip_path: Path,
    *,
    arcname: str,
) -> dict:
    """Package ``tsv_path`` into ``zip_path`` and verify those exact bytes."""
    _remove_stale(zip_path)
    make_submission_zip(tsv_path, zip_path, arcname=arcname)
    # The bytes that were validated must be exactly the bytes packaged.
    return verify_submission_zip(
        zip_path,
        expected_name=arcname,
        expected_bytes=tsv_path.read_bytes(),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        help="Run directory used for inference (required unless --from-tsv is used)",
    )
    parser.add_argument("--participant", required=True)
    parser.add_argument(
        "--raw-dir",
        help="Folder with raw .txt documents (required unless --from-tsv is used)",
    )
    parser.add_argument("--out", required=True, help="Destination .zip")
    parser.add_argument(
        "--from-tsv",
        help=(
            "Package an existing prediction TSV after validating it against the "
            "participant file. No model is loaded and no inference is run."
        ),
    )
    parser.add_argument("--name", default="predictions.tsv", help="File name inside the zip")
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
        help="Explicitly accept 0.5 for every label when no calibrated artifact exists",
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

    if args.from_tsv:
        if args.run:
            parser.error("--run is not used with --from-tsv")
        if args.raw_dir:
            parser.error("--raw-dir is not used with --from-tsv")
        if args.allow_default_thresholds or args.allow_legacy_calibration:
            parser.error(
                "threshold flags do not apply to --from-tsv; calibration must have "
                "been resolved when the TSV was produced"
            )
        if args.allow_legacy_model_metadata:
            parser.error(
                "--allow-legacy-model-metadata is not used with --from-tsv; no "
                "model is loaded or verified"
            )
    else:
        if not args.run:
            parser.error("--run is required unless --from-tsv is used")
        if not args.raw_dir:
            parser.error("--raw-dir is required unless --from-tsv is used")

    out_zip = Path(args.out)
    participant = Path(args.participant)
    metadata_path = out_zip.with_suffix(".json")
    final_tsv = out_zip.with_suffix(".tsv")
    staging_dir = _new_staging_dir(out_zip)

    try:
        staged_tsv: Path | None = None
        if args.from_tsv:
            tsv_path = Path(args.from_tsv)
            if not tsv_path.is_file():
                raise FileNotFoundError(tsv_path)
            stats = {
                "from_tsv": str(tsv_path),
                "tsv_sha256": sha256_file(tsv_path),
                "inference_rerun": False,
            }
            predictions_path = tsv_path
        else:
            tsv_path = staging_dir / "predictions.tsv"
            stats = run_prediction(
                Path(args.run),
                participant,
                Path(args.raw_dir),
                tsv_path,
                allow_legacy_calibration=args.allow_legacy_calibration,
                allow_default_thresholds=args.allow_default_thresholds,
                allow_legacy_model_metadata=args.allow_legacy_model_metadata,
            )
            stats["inference_rerun"] = True
            # The staging NPY is intentionally not retained by the packager.
            stats["probabilities"] = None
            stats["probabilities_retained"] = False
            staged_tsv = tsv_path
            predictions_path = final_tsv

        # Validate the exact file that will be packaged. Nothing downstream
        # regenerates or rewrites the TSV.
        checks = validate_submission(tsv_path, participant)
        log.info("structural validation passed: %s", checks)
        packaged_bytes = tsv_path.read_bytes()
        packaged_sha256 = sha256_file(tsv_path)

        staged_zip = staging_dir / "submission.zip"
        verified = package_verified(tsv_path, staged_zip, arcname=args.name)

        metadata = {
            "run": str(args.run) if args.run else None,
            "participant": str(participant),
            "predictions": str(predictions_path),
            "predictions_sha256": packaged_sha256,
            "zip": str(out_zip),
            "zip_member": verified,
            "prediction_file_in_zip": args.name,
            "strict_calibration": bool(stats.get("strict_calibration", False)),
            "strict_model_metadata": bool(stats.get("strict_model_metadata", False)),
            **stats,
            **checks,
        }
        # Keep the checksum of the exact packaged bytes.
        metadata["packaged_tsv_sha256"] = packaged_sha256
        staged_metadata = staging_dir / "submission.json"
        write_json_atomic(staged_metadata, metadata)

        staged: list[tuple[Path, Path]] = []
        if staged_tsv is not None:
            staged.append((staged_tsv, final_tsv))
        staged.append((staged_zip, out_zip))
        staged.append((staged_metadata, metadata_path))

        def _post_publish_check() -> None:
            verify_submission_zip(
                out_zip,
                expected_name=args.name,
                expected_bytes=packaged_bytes,
            )
            published = json.loads(metadata_path.read_text(encoding="utf-8"))
            if published.get("packaged_tsv_sha256") != packaged_sha256:
                raise ValueError("published submission metadata is inconsistent")

        _publish_outputs(staged, verify=_post_publish_check)
    finally:
        _remove_tree(staging_dir)

    log.info("submission ready: %s", out_zip)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
