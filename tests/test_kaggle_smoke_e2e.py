"""Synthetic end-to-end smoke test for the Phase 1.3 Kaggle pipeline.

Exercises the actual repository interfaces and CLI scripts using only temporary
directories and synthetic fixtures: no competition data, no pretrained model
downloads, no GPU, and no expensive nested CV.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from st1 import kaggle_io as kio
from st1.constants import LABELS
from st1.data.build import frame_from_participant, resolve_sources
from st1.data.readers import read_participant
from st1.data.validate import validate_submission
from st1.infer.predict import (
    IncompatibleModelArtifactError,
    MalformedModelMetadataError,
    MissingModelMetadataError,
    Predictor,
    inference_config_sha256,
    load_threshold_artifact,
    verify_inference_metadata,
)
from st1.submit.package import verify_submission_zip
from st1.train.artifacts import sha256_file, sha256_json, sha256_path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_corpus(data_root: Path) -> tuple[Path, Path]:
    """Create synthetic 2_* training and 3_* dev releases with BOM and CRLF."""
    train_en = data_root / "2_training-synthetic" / "EN"
    train_raw = train_en / "raw-documents"
    train_raw.mkdir(parents=True, exist_ok=True)

    # Rich repeated tokens so TF-IDF (min_df=2) and 3-outer x 2-inner folds work
    # reliably across all 14 labels + frameless rows.
    vocab_phrases = [
        "budget infrastructure funding resources capacity",
        "police court crime prison sentence",
        "heritage language tradition culture identity",
        "market inflation trade economy tax",
        "treaty sanction diplomacy border regulation",
        "equality rights discrimination justice fairness",
        "hospital vaccine public health safety",
        "constitution court ruling law jurisprudence",
        "ethics religion values morality duty",
        "policy reform bill evaluation program",
        "election parliament party vote politics",
        "poll survey voters opinion public",
        "housing transport schools quality life",
        "military defense security army border",
    ]
    ann_lines: list[str] = []
    for doc_idx in range(18):
        doc_id = f"SYN_TRAIN_{doc_idx:02d}.txt"
        title = f"Synthetic headline {doc_idx} report"
        paragraphs: list[str] = []
        for p_idx in range(3):
            global_idx = doc_idx * 3 + p_idx
            if global_idx % 5 == 4:
                label_str = "-"
                body = f"Neutral background note alpha beta gamma doc {doc_idx} part {p_idx}."
            else:
                lbl_idx = global_idx % len(LABELS)
                label_str = LABELS[lbl_idx]
                body = (
                    f"Synthetic statement doc {doc_idx} part {p_idx} "
                    f"{vocab_phrases[lbl_idx]} context token {global_idx % 7}."
                )
            paragraphs.append(body)

        raw_text = "\ufeff" if doc_idx == 0 else ""
        raw_text += title + "\r\n\r\n" + "\r\n\r\n".join(paragraphs) + "\r\n"
        (train_raw / doc_id).write_bytes(raw_text.encode("utf-8"))

        cursor = len("\ufeff") if doc_idx == 0 else 0
        cursor += len(title) + 4
        for p_idx, body in enumerate(paragraphs):
            global_idx = doc_idx * 3 + p_idx
            if global_idx % 5 == 4:
                label_str = "-"
            else:
                label_str = LABELS[global_idx % len(LABELS)]
            start = cursor
            end = start + len(body)
            assert raw_text[start:end] == body
            ann_lines.append(f"{doc_id}\t{start}\t{end}\t{label_str}\t{body}")
            cursor = end + 4

    (train_en / "subtask-1-annotations-with-paragraphs.txt").write_bytes(
        ("\n".join(ann_lines) + "\n").encode("utf-8")
    )

    dev_en = data_root / "3_dev-synthetic" / "EN"
    dev_raw = dev_en / "raw-documents"
    dev_raw.mkdir(parents=True, exist_ok=True)
    part_lines: list[str] = []
    for doc_idx in range(4):
        doc_id = f"SYN_DEV_{doc_idx:02d}.txt"
        title = f"Synthetic dev headline {doc_idx}"
        p0 = f"Synthetic statement {vocab_phrases[doc_idx % len(LABELS)]} dev alpha."
        p1 = "Neutral background note alpha beta gamma dev."
        raw_text = "\ufeff" if doc_idx == 0 else ""
        raw_text += title + "\r\n\r\n" + p0 + "\r\n\r\n" + p1 + "\r\n"
        (dev_raw / doc_id).write_bytes(raw_text.encode("utf-8"))

        start0 = raw_text.index(p0)
        end0 = start0 + len(p0)
        start1 = raw_text.index(p1)
        end1 = start1 + len(p1)
        part_lines.append(f"{doc_id}\t{start0}\t{end0}")
        part_lines.append(f"{doc_id}\t{start1}\t{end1}")

    # Extra Subtask-2 document that must NOT be read into ST1 participant rows.
    (dev_raw / "SYN_DEV_ST2_EXTRA.txt").write_bytes(b"Extra subtask 2 doc\r\n\r\nIgnored.\r\n")
    (dev_en / "subtask-1-participant.txt").write_bytes(
        ("\ufeff" + "\n".join(part_lines) + "\n").encode("utf-8")
    )
    return train_en.parent, dev_en.parent


def _run_cli(cwd: Path, script: str, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(cwd / "src")
    proc = subprocess.run(
        [sys.executable, str(cwd / script), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"{script} failed ({proc.returncode}):\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return proc


def run_synthetic_smoke_e2e(tmp_path: Path) -> dict:
    """Execute all 13 synthetic end-to-end smoke stages."""
    stages: dict[str, str] = {}

    # 1. Source snapshot creation + discovery + staging
    input_root = tmp_path / "kaggle_input"
    work_root = tmp_path / "kaggle_working"
    snap_staging = tmp_path / "build_zip_src"
    kio.stage_source(REPO_ROOT, snap_staging)
    zip_snapshot = input_root / "source_ds" / "semeval_snapshot.zip"
    zip_snapshot.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_snapshot, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for child in sorted(snap_staging.rglob("*")):
            if child.is_file():
                zf.write(child, f"repo/{child.relative_to(snap_staging).as_posix()}")

    zips = kio.discover_repo_zips(input_root)
    selected_source = kio.find_single(zips, what="source snapshot", override=None)
    staged_repo = work_root / "st1" / "source"
    kio.stage_source(selected_source, staged_repo)
    tree_hash = kio.tree_sha256(staged_repo)
    identity = kio.source_identity(staged_repo)
    assert identity["tree_sha256"] == tree_hash
    stages["1_source_discovery"] = "PASS"

    # 2. Dataset source resolution
    data_root = input_root / "competition_ds"
    train_rel, dev_rel = _make_synthetic_corpus(data_root)
    assert kio.discover_train_releases(input_root) == [train_rel.resolve()]
    part_hits = kio.discover_participant_releases(input_root)
    assert (dev_rel / "EN").resolve() in part_hits
    specs = resolve_sources(data_root, lang="EN", sources=("train", "dev"))
    assert set(specs) == {"train", "dev"}
    stages["2_dataset_source_resolution"] = "PASS"

    # 3. Audit & dataset build interfaces (+ nested dry-run)
    audit_json = work_root / "audit.json"
    _run_cli(
        staged_repo,
        "scripts/01_audit_data.py",
        "--data-root",
        str(data_root),
        "--lang",
        "EN",
        "--sources",
        "train",
        "dev",
        "--out",
        str(audit_json),
    )
    audit_payload = json.loads(audit_json.read_text(encoding="utf-8"))
    assert audit_payload["train"]["rows"] == 54
    assert audit_payload["train"]["offset_check"]["mismatches"] == 0
    assert audit_payload["dev"]["rows"] == 8

    _run_cli(
        staged_repo,
        "scripts/02_build_dataset.py",
        "--data-root",
        str(data_root),
        "--lang",
        "EN",
        "--sources",
        "train",
        "dev",
    )
    assert (staged_repo / "data" / "processed" / "en_st1_train.parquet").is_file()
    assert (staged_repo / "data" / "processed" / "en_st1_dev.parquet").is_file()

    dry_run_dir = staged_repo / "runs" / "smoke_dry"
    _run_cli(
        staged_repo,
        "scripts/08_nested_eval.py",
        "--exp",
        "e1_tfidf",
        "--outer-folds",
        "3",
        "--inner-folds",
        "2",
        "--dry-run",
        "--run",
        str(dry_run_dir),
    )
    assert json.loads((dry_run_dir / "manifest.json").read_text())["status"] == "dry_run"
    stages["3_audit_interfaces"] = "PASS"

    # Real synthetic nested + --fit-final (TF-IDF on CPU, no downloads)
    run_dir = staged_repo / "runs" / "smoke_tfidf_final"
    _run_cli(
        staged_repo,
        "scripts/08_nested_eval.py",
        "--exp",
        "e1_tfidf",
        "--outer-folds",
        "3",
        "--inner-folds",
        "2",
        "--strict-metrics",
        "--fit-final",
        "--run",
        str(run_dir),
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["strict_validation"]["passed"] is True
    assert manifest["final_fit_status"]["status"] == "complete"

    # 4. Model artifact metadata verification
    meta = json.loads((run_dir / "st1_meta.json").read_text(encoding="utf-8"))
    inf_cfg = json.loads((run_dir / "inference_config.json").read_text(encoding="utf-8"))
    thresh_art = load_threshold_artifact(run_dir, require_calibrated=True)
    predictor = Predictor.load(inf_cfg, run_dir)
    verified_meta = verify_inference_metadata(
        run_dir,
        artifact=thresh_art,
        cfg=inf_cfg,
        config_path=run_dir / "inference_config.json",
        predictor=predictor,
        require_calibration=True,
    )
    assert verified_meta is not None
    assert sha256_path(predictor.artifact_path) == meta["model_artifact_id"]
    stages["4_model_artifact_metadata_verification"] = "PASS"

    # 5. Inference configuration hashing & verification
    assert inference_config_sha256(inf_cfg) == meta["inference_config_id"]
    mutated_cfg = json.loads(json.dumps(inf_cfg))
    mutated_cfg.setdefault("context", {})["window"] = 99
    with pytest.raises(IncompatibleModelArtifactError, match="inference_config_id"):
        verify_inference_metadata(
            run_dir,
            artifact=thresh_art,
            cfg=mutated_cfg,
            config_path=run_dir / "inference_config.json",
            predictor=predictor,
            require_calibration=True,
        )
    stages["5_inference_config_hashing_and_verification"] = "PASS"

    # 6. Strict metadata checks
    broken_run = tmp_path / "broken_missing_meta"
    shutil.copytree(run_dir, broken_run)
    (broken_run / "st1_meta.json").unlink()
    with pytest.raises(MissingModelMetadataError):
        verify_inference_metadata(
            broken_run,
            artifact=thresh_art,
            cfg=inf_cfg,
            config_path=broken_run / "inference_config.json",
            predictor=predictor,
            require_calibration=True,
            require_model_metadata=True,
        )
    (broken_run / "st1_meta.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(MalformedModelMetadataError):
        verify_inference_metadata(
            broken_run,
            artifact=thresh_art,
            cfg=inf_cfg,
            config_path=broken_run / "inference_config.json",
            predictor=predictor,
            require_calibration=True,
            require_model_metadata=False,
        )
    stages["6_strict_metadata_checks"] = "PASS"

    # 7. Participant template validation (BOM + CRLF + order + bounds)
    part_dir = dev_rel / "EN"
    participant_path, raw_dir = kio.participant_paths(part_dir)
    part_summary = kio.participant_summary(part_dir)
    assert part_summary["rows"] == 8
    part_records = read_participant(participant_path)
    part_frame = frame_from_participant(participant_path, raw_dir)
    assert part_frame["offset_ok"].all()
    assert not part_frame["is_labeled"].any()
    assert [
        (r.doc_id, r.start, r.end) for r in part_records
    ] == list(
        zip(
            part_frame["doc_id"].tolist(),
            part_frame["start"].astype(int).tolist(),
            part_frame["end"].astype(int).tolist(),
            strict=True,
        )
    )
    oob_part = tmp_path / "oob_participant.txt"
    oob_part.write_text("SYN_DEV_00.txt\t0\t999999\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid span"):
        frame_from_participant(oob_part, raw_dir)
    stages["7_participant_template_validation"] = "PASS"

    # 8. Prediction TSV generation & validation
    submissions_dir = staged_repo / "submissions"
    submissions_dir.mkdir(exist_ok=True)
    pred_tsv = submissions_dir / "st1_predictions.tsv"
    _run_cli(
        staged_repo,
        "scripts/04_predict.py",
        "--run",
        str(run_dir),
        "--participant",
        str(participant_path),
        "--raw-dir",
        str(raw_dir),
        "--out",
        str(pred_tsv),
    )
    assert pred_tsv.is_file()
    assert pred_tsv.with_suffix(".npy").is_file()
    probs = np.load(pred_tsv.with_suffix(".npy"))
    assert probs.shape == (8, len(LABELS))
    assert np.isfinite(probs).all()
    checks = validate_submission(pred_tsv, participant_path)
    assert checks["rows"] == 8
    assert b"\r\n" not in pred_tsv.read_bytes()
    stages["8_prediction_tsv_validation"] = "PASS"

    # 9. Submission ZIP packaging & verification + 10. Transactional publication
    sub_zip = submissions_dir / "st1_submission.zip"
    _run_cli(
        staged_repo,
        "scripts/06_make_submission.py",
        "--from-tsv",
        str(pred_tsv),
        "--participant",
        str(participant_path),
        "--out",
        str(sub_zip),
    )
    verified_zip = verify_submission_zip(
        sub_zip, expected_name="predictions.tsv", expected_bytes=pred_tsv.read_bytes()
    )
    sub_meta = json.loads(sub_zip.with_suffix(".json").read_text(encoding="utf-8"))
    assert sub_meta["inference_rerun"] is False
    assert sub_meta["packaged_tsv_sha256"] == verified_zip["sha256"]
    stages["9_submission_zip_packaging_and_verification"] = "PASS"
    stages["10_transactional_publication"] = "PASS"

    # 11. Failure rollback & 12. Preservation of previously valid output
    prior_bytes = {
        path: path.read_bytes()
        for path in (sub_zip, sub_zip.with_suffix(".json"), pred_tsv)
    }
    bad_tsv = tmp_path / "bad_predictions.tsv"
    bad_tsv.write_text("SYN_DEV_00.txt\t0\t5\tNot_A_Label\n", encoding="utf-8")
    fail_from_tsv = _run_cli(
        staged_repo,
        "scripts/06_make_submission.py",
        "--from-tsv",
        str(bad_tsv),
        "--participant",
        str(participant_path),
        "--out",
        str(sub_zip),
        check=False,
    )
    assert fail_from_tsv.returncode != 0
    fail_missing_meta = _run_cli(
        staged_repo,
        "scripts/06_make_submission.py",
        "--run",
        str(broken_run),
        "--participant",
        str(participant_path),
        "--raw-dir",
        str(raw_dir),
        "--out",
        str(sub_zip),
        check=False,
    )
    assert fail_missing_meta.returncode != 0
    for path, expected in prior_bytes.items():
        assert path.read_bytes() == expected
    assert not list(submissions_dir.glob(".*.staging-*"))
    assert not list(submissions_dir.glob(".*.bak-*"))
    stages["11_failure_rollback"] = "PASS"
    stages["12_preservation_of_prior_valid_output"] = "PASS"

    # 13. Final report generation
    export_root = work_root / "st1_export"
    export_root.mkdir(parents=True, exist_ok=True)
    nested_metrics = json.loads((run_dir / "nested_metrics.json").read_text(encoding="utf-8"))
    assert nested_metrics["official_leaderboard_objective"] == "UNVERIFIED"
    summary = {
        "run": run_dir.name,
        "source_tree_sha256": identity["tree_sha256"],
        "source_fingerprint": identity["fingerprint"],
        "dataset_sha256": manifest["dataset"]["sha256"],
        "audit_passed": audit_payload["train"]["offset_check"]["mismatches"] == 0,
        "selected_candidate": meta["candidate"],
        "selected_seed": meta["seed"],
        "final_epoch_count": meta["fixed_epochs"],
        "calibrated_on": thresh_art.calibrated_on,
        "threshold_artifact_id": sha256_json(thresh_art.to_json()),
        "model_artifact": meta["model_artifact"],
        "model_artifact_id": meta["model_artifact_id"],
        "inference_config_id": meta["inference_config_id"],
        "participant_rows": len(part_frame),
        "tsv_sha256": sha256_file(pred_tsv),
        "zip_sha256": sha256_file(sub_zip),
        "official_leaderboard_objective": "UNVERIFIED",
        "execution_completed": True,
        "statuses": {
            "source_snapshot": "PASS",
            "dataset_build": "PASS",
            "cluster_audit": "PASS",
            "nested_evaluation": "PASS",
            "strict_metrics": "PASS",
            "final_fit": "PASS",
            "participant_inference": "PASS",
            "submission_packaging": "PASS",
            "zip_independent_verification": "PASS",
            "official_leaderboard_objective": "UNVERIFIED",
        },
        "smoke_stages": stages,
    }
    stages["13_final_report_generation"] = "PASS"
    report_path = export_root / "run_summary.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    loaded_summary = json.loads(report_path.read_text(encoding="utf-8"))
    assert set(loaded_summary["statuses"].values()) <= {"PASS", "FAIL", "NOT RUN", "UNVERIFIED"}
    assert hashlib.sha256(sub_zip.read_bytes()).hexdigest() == loaded_summary["zip_sha256"]
    return loaded_summary


def test_kaggle_synthetic_smoke_end_to_end(tmp_path: Path):
    summary = run_synthetic_smoke_e2e(tmp_path)
    assert len(summary["smoke_stages"]) == 13
    assert all(val == "PASS" for val in summary["smoke_stages"].values())
    assert summary["official_leaderboard_objective"] == "UNVERIFIED"
