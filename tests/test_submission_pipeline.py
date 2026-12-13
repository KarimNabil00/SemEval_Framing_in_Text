"""End-to-end participant inference, strict calibration and packaging tests.

These use tiny synthetic raw documents and a stub predictor. No competition
data, model weights or GPU work is required.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from st1.constants import LABELS, NONE_LABEL
from st1.data.build import frame_from_participant
from st1.data.readers import read_participant
from st1.eval.calibration import (
    THRESHOLD_SCHEMA_VERSION,
    ThresholdArtifact,
    write_threshold_artifact,
)
from st1.submit.package import check_submission_zip
from st1.submit.writer import write_predictions
from st1.train.artifacts import sha256_json, sha256_path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import _bootstrap  # noqa: E402,F401

from st1.data.validate import validate_submission  # noqa: E402
from st1.infer.predict import (  # noqa: E402
    IncompatibleModelArtifactError,
    IncompatibleThresholdArtifactError,
    MalformedModelMetadataError,
    MissingModelMetadataError,
    MissingThresholdArtifactError,
    Predictor,
    inference_config_sha256,
    load_threshold_artifact,
    predict_dataframe,
    verify_inference_metadata,
)

predict_mod = importlib.import_module("04_predict")
submit_mod = importlib.import_module("06_make_submission")

TITLE = "Headline for the synthetic article"
PARAGRAPHS = ["First body paragraph.", "Second body paragraph."]
RAW = TITLE + "\r\n\r\n" + PARAGRAPHS[0] + "\r\n\r\n" + PARAGRAPHS[1] + "\r\n"
DOC = "doc_synthetic.txt"


class _StubPredictor:
    kind = "tfidf"
    max_length = 64
    artifact_path: Path | None = None

    def __init__(self, value: float = 0.9, label_index: int = 3) -> None:
        self.value = value
        self.label_index = label_index
        self.artifact_path = None

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        probabilities = np.full((len(texts), len(LABELS)), 0.05, dtype=float)
        probabilities[:, self.label_index] = self.value
        return probabilities


@pytest.fixture
def stub_predictor(monkeypatch):
    monkeypatch.setattr(
        predict_mod.Predictor,
        "load",
        classmethod(lambda cls, cfg, run_dir: _StubPredictor()),
    )
    return _StubPredictor


def _artifact(**overrides) -> ThresholdArtifact:
    payload = {
        "schema_version": THRESHOLD_SCHEMA_VERSION,
        "labels": tuple(LABELS),
        "thresholds": tuple(0.5 for _ in LABELS),
        "fallback_threshold": 0.5,
        "objective": "micro_f1",
        "min_positives": 10,
        "calibrated_on": "inner_oof",
        "support": {label: 12 for label in LABELS},
        "status": {label: "tuned" for label in LABELS},
        "calibration_score": 0.5,
        "n_rows": 100,
        "run_id": "synthetic",
        "source_artifact_hashes": {"inner_oof.parquet": "abc"},
    }
    payload.update(overrides)
    return ThresholdArtifact(**payload)


def _write_raw(raw_dir: Path, text: str = RAW, doc: str = DOC) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / doc
    path.write_bytes(text.encode("utf-8"))
    return path


def _spans() -> list[tuple[str, int, int]]:
    """Exact end-exclusive spans plus the expected extracted strings."""
    spans = [(DOC, 0, len(TITLE))]
    for paragraph in PARAGRAPHS:
        start = RAW.index(paragraph)
        spans.append((DOC, start, start + len(paragraph)))
    return spans


def _write_participant(
    path: Path,
    rows: list[tuple[str, int, int]] | None = None,
    *,
    encoding: str = "utf-8",
    newline: str = "\n",
) -> Path:
    rows = rows or _spans()
    body = "".join(f"{doc}\t{start}\t{end}{newline}" for doc, start, end in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body.encode(encoding))
    return path


def _make_run(tmp_path: Path, *, thresholds: str = "calibrated") -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(
        json.dumps({"data": {"max_length": 64}, "context": {"mode": "paragraph"}}),
        encoding="utf-8",
    )
    if thresholds == "calibrated":
        write_threshold_artifact(run / "thresholds.json", _artifact())
    elif thresholds == "legacy":
        (run / "thresholds.json").write_text(json.dumps([0.5] * len(LABELS)))
    elif thresholds == "invalid_schema":
        payload = _artifact().to_json()
        payload["schema_version"] = "st1.thresholds.v0"
        (run / "thresholds.json").write_text(json.dumps(payload))
    elif thresholds == "no_provenance":
        payload = _artifact().to_json()
        payload.pop("calibrated_on")
        (run / "thresholds.json").write_text(json.dumps(payload))
    elif thresholds == "missing":
        pass
    else:  # pragma: no cover - defensive
        raise ValueError(thresholds)
    return run


def _final_run(tmp_path: Path, **meta_overrides):
    """Build a run directory with final-fit metadata that matches its artifacts."""
    run = tmp_path / "final_run"
    run.mkdir()
    cfg = {
        "experiment": "e6_roberta_ctx",
        "context": {"mode": "paragraph"},
        "data": {"max_length": 64},
    }
    (run / "inference_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (run / "config.json").write_text("{}", encoding="utf-8")
    model = run / "model.joblib"
    import joblib

    joblib.dump({"kind": "tfidf", "labels": list(LABELS)}, model)
    artifact = _artifact(run_id=run.name)
    write_threshold_artifact(run / "thresholds.json", artifact)
    metadata = {
        "schema_version": "st1.nested.final.v1",
        "run_id": run.name,
        "candidate": "e6_roberta_ctx",
        "fixed_epochs": 1,
        "calibration": "median_outer",
        "calibration_source_folds": [0, 1],
        "calibration_source_hashes": {"outer_00/thresholds.json": "abc"},
        "threshold_calibrated_on": "inner_oof",
        "model_artifact": "model.joblib",
        "model_artifact_id": sha256_path(model),
        "threshold_artifact_id": sha256_json(artifact.to_json()),
        "inference_config": "inference_config.json",
        "inference_config_id": inference_config_sha256(cfg),
        "context_mode": "paragraph",
        "max_length": 64,
        "seed": 42,
    }
    metadata.update(meta_overrides)
    (run / "st1_meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    return run, artifact


def _encoder_run(
    tmp_path: Path,
    *,
    stale_joblib: bool = False,
    meta_model_artifact: str = "model",
    model_artifact_id: str | None = None,
):
    """Encoder layout (``model/``) plus optional stale ``model.joblib``."""
    run = tmp_path / "encoder_run"
    run.mkdir()
    cfg = {
        "experiment": "e6_roberta_ctx",
        "context": {"mode": "title_neighbours", "window": 1},
        "data": {"max_length": 64},
    }
    (run / "inference_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (run / "config.json").write_text("{}", encoding="utf-8")
    model_dir = run / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "st1_meta.json").write_text(
        json.dumps({"max_length": 64, "epochs": 3}), encoding="utf-8"
    )
    if stale_joblib:
        (run / "model.joblib").write_bytes(b"stale-tfidf-model")
    artifact = _artifact(run_id=run.name)
    write_threshold_artifact(run / "thresholds.json", artifact)
    metadata = {
        "schema_version": "st1.nested.final.v1",
        "run_id": run.name,
        "candidate": "e6_roberta_ctx",
        "fixed_epochs": 3,
        "calibration": "median_outer",
        "calibration_source_folds": [0, 1],
        "calibration_source_hashes": {"outer_00/thresholds.json": "abc"},
        "threshold_calibrated_on": "inner_oof",
        "model_artifact": meta_model_artifact,
        "model_artifact_id": model_artifact_id or sha256_path(model_dir),
        "threshold_artifact_id": sha256_json(artifact.to_json()),
        "inference_config": "inference_config.json",
        "inference_config_id": inference_config_sha256(cfg),
        "context_mode": "title_neighbours",
        "max_length": 64,
        "seed": 42,
    }
    (run / "st1_meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    return run, artifact, cfg


def _verify(
    run: Path,
    artifact: ThresholdArtifact,
    *,
    cfg: dict | None = None,
    require_model_metadata: bool = True,
):
    config_path = run / "inference_config.json"
    if not config_path.exists():
        config_path = run / "config.json"
    cfg = cfg or json.loads(config_path.read_text(encoding="utf-8"))
    predictor = _StubPredictor()
    predictor.artifact_path = run / "model.joblib"
    predictor.kind = "tfidf"
    return verify_inference_metadata(
        run,
        artifact=artifact,
        cfg=cfg,
        config_path=config_path,
        predictor=predictor,
        require_calibration=True,
        require_model_metadata=require_model_metadata,
    )


# ---------------------------------------------------------------------------
# Extraction and participant integrity
# ---------------------------------------------------------------------------


def test_bom_crlf_participant_and_end_exclusive_extraction(tmp_path):
    participant = _write_participant(
        tmp_path / "participant.txt", encoding="utf-8-sig", newline="\r\n"
    )
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)

    records = read_participant(participant)
    assert [(r.doc_id, r.start, r.end) for r in records] == _spans()

    frame = frame_from_participant(participant, raw_dir)
    assert frame["text"].tolist() == [TITLE, *PARAGRAPHS]
    assert frame["offset_ok"].all()
    # End-exclusive: the character at ``end`` is the paragraph separator.
    assert all(RAW[row.end] == "\r" for row in frame.itertuples(index=False))


def test_frame_preserves_participant_order_and_keys(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    rows = list(reversed(_spans()))
    participant = _write_participant(tmp_path / "participant.txt", rows)

    frame = frame_from_participant(participant, raw_dir)
    assert [(r.doc_id, r.start, r.end) for r in read_participant(participant)] == rows
    assert list(zip(frame["doc_id"], frame["start"], frame["end"], strict=True)) == rows


def test_missing_raw_document_raises(tmp_path):
    participant = _write_participant(tmp_path / "participant.txt")
    with pytest.raises(FileNotFoundError):
        frame_from_participant(participant, tmp_path / "missing-raw")


def test_out_of_bounds_span_raises(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    participant = _write_participant(
        tmp_path / "participant.txt", [(DOC, 0, len(RAW) + 10)]
    )
    with pytest.raises(ValueError, match="Invalid span"):
        frame_from_participant(participant, raw_dir)


def test_empty_span_is_flagged_not_silently_accepted(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    participant = _write_participant(tmp_path / "participant.txt", [(DOC, 5, 5)])
    frame = frame_from_participant(participant, raw_dir)
    assert frame["text"].tolist() == [""]
    assert bool(frame["offset_ok"].iloc[0]) is False


def test_duplicate_participant_keys_are_preserved(tmp_path):
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    key = _spans()[1]
    participant = _write_participant(
        tmp_path / "participant.txt", [key, key]
    )
    frame = frame_from_participant(participant, raw_dir)
    assert len(frame) == 2

    rows = read_participant(participant)
    out = write_predictions(rows, [[] for _ in rows], tmp_path / "pred.tsv")
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
    checks = validate_submission(out, participant)
    assert checks["rows"] == 2


# ---------------------------------------------------------------------------
# Writer, validator and packaging
# ---------------------------------------------------------------------------


def test_writer_field_counts_and_canonical_labels(tmp_path):
    participant = _write_participant(tmp_path / "participant.txt")
    rows = read_participant(participant)
    out = write_predictions(rows, [[], ["Economic"], [LABELS[0]]], tmp_path / "pred.tsv")

    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0].split("\t") == [DOC, "0", str(len(TITLE))]
    assert lines[1].split("\t")[3:] == ["Economic"]
    assert lines[2].split("\t")[3:] == [LABELS[0]]
    validate_submission(out, participant)


def test_writer_rejects_none_and_unknown_labels(tmp_path):
    rows = read_participant(_write_participant(tmp_path / "participant.txt"))
    with pytest.raises(ValueError, match="Never write 'None'"):
        write_predictions(rows[:1], [[NONE_LABEL]], tmp_path / "none.tsv")
    with pytest.raises(ValueError, match="Invalid label"):
        write_predictions(rows[:1], [["Not_A_Label"]], tmp_path / "bad.tsv")


def test_output_is_utf8_lf_and_zip_has_one_root_file(tmp_path):
    participant = _write_participant(tmp_path / "participant.txt")
    rows = read_participant(participant)
    tsv = write_predictions(rows, [["Economic"]] * len(rows), tmp_path / "pred.tsv")

    payload = tsv.read_bytes()
    assert b"\r\n" not in payload
    payload.decode("utf-8")  # must not raise
    assert all("\t" in line for line in payload.decode("utf-8").splitlines())

    zip_path = submit_mod.make_submission_zip(tsv, tmp_path / "submission.zip")
    info = check_submission_zip(zip_path)
    assert info["file"] == "pred.tsv"
    assert info["size_bytes"] > 0


def test_cli_strict_calibration_is_the_default(monkeypatch, tmp_path):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    run = _make_run(tmp_path)
    out = tmp_path / "submission.zip"
    captured = {}

    def fake_run_prediction(run_dir, participant_path, raw, tsv_path, **kwargs):
        captured.update(kwargs)
        rows = read_participant(participant_path)
        write_predictions(rows, [[LABELS[3]] for _ in rows], tsv_path)
        return {"rows": len(rows)}

    monkeypatch.setattr(submit_mod, "run_prediction", fake_run_prediction)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06_make_submission.py",
            "--run",
            str(run),
            "--participant",
            str(participant),
            "--raw-dir",
            str(raw_dir),
            "--out",
            str(out),
        ],
    )
    assert submit_mod.main() == 0
    assert captured["allow_legacy_calibration"] is False
    assert captured["allow_default_thresholds"] is False
    assert out.exists()


def test_cli_legacy_opt_out_is_forwarded(monkeypatch, tmp_path):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    run = _make_run(tmp_path)
    out = tmp_path / "submission.zip"
    captured = {}

    def fake_run_prediction(run_dir, participant_path, raw, tsv_path, **kwargs):
        captured.update(kwargs)
        rows = read_participant(participant_path)
        write_predictions(rows, [[LABELS[3]] for _ in rows], tsv_path)
        return {"rows": len(rows)}

    monkeypatch.setattr(submit_mod, "run_prediction", fake_run_prediction)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06_make_submission.py",
            "--run",
            str(run),
            "--participant",
            str(participant),
            "--raw-dir",
            str(raw_dir),
            "--out",
            str(out),
            "--allow-legacy-calibration",
        ],
    )
    assert submit_mod.main() == 0
    assert captured["allow_legacy_calibration"] is True
    assert captured["allow_default_thresholds"] is False


def test_cli_legacy_model_metadata_is_independent_and_forwarded(
    monkeypatch, tmp_path
):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    run = _make_run(tmp_path)
    out = tmp_path / "submission.zip"
    captured = {}

    def fake_run_prediction(run_dir, participant_path, raw, tsv_path, **kwargs):
        captured.update(kwargs)
        rows = read_participant(participant_path)
        write_predictions(rows, [[LABELS[3]] for _ in rows], tsv_path)
        return {"rows": len(rows)}

    monkeypatch.setattr(submit_mod, "run_prediction", fake_run_prediction)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06_make_submission.py",
            "--run",
            str(run),
            "--participant",
            str(participant),
            "--raw-dir",
            str(raw_dir),
            "--out",
            str(out),
            "--allow-legacy-model-metadata",
        ],
    )
    assert submit_mod.main() == 0
    # Calibration strictness is untouched by the model-metadata opt-out.
    assert captured["allow_legacy_calibration"] is False
    assert captured["allow_default_thresholds"] is False
    assert captured["allow_legacy_model_metadata"] is True


@pytest.mark.parametrize(
    "thresholds, error",
    [
        ("missing", MissingThresholdArtifactError),
        ("legacy", IncompatibleThresholdArtifactError),
        ("invalid_schema", IncompatibleThresholdArtifactError),
        ("no_provenance", IncompatibleThresholdArtifactError),
    ],
)
def test_strict_calibration_fails_before_any_output(
    monkeypatch, tmp_path, stub_predictor, thresholds, error
):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    run = _make_run(tmp_path, thresholds=thresholds)
    out = tmp_path / "submission.zip"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06_make_submission.py",
            "--run",
            str(run),
            "--participant",
            str(participant),
            "--raw-dir",
            str(raw_dir),
            "--out",
            str(out),
        ],
    )
    with pytest.raises(error):
        submit_mod.main()
    assert not out.exists()
    assert not out.with_suffix(".tsv").exists()


def test_legacy_opt_in_is_explicit_and_recorded(monkeypatch, tmp_path, stub_predictor):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    run = _make_run(tmp_path, thresholds="legacy")
    out = tmp_path / "submission.zip"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06_make_submission.py",
            "--run",
            str(run),
            "--participant",
            str(participant),
            "--raw-dir",
            str(raw_dir),
            "--out",
            str(out),
            "--allow-legacy-calibration",
            "--allow-legacy-model-metadata",
        ],
    )
    assert submit_mod.main() == 0
    metadata = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["calibrated_on"] == "legacy"
    assert metadata["strict_calibration"] is False
    assert metadata["thresholds_source"] == "artifact"


def test_valid_calibrated_artifact_end_to_end(
    monkeypatch, tmp_path, stub_predictor
):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    run = _make_run(tmp_path)
    out = tmp_path / "submission.zip"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06_make_submission.py",
            "--run",
            str(run),
            "--participant",
            str(participant),
            "--raw-dir",
            str(raw_dir),
            "--out",
            str(out),
            "--allow-legacy-model-metadata",
        ],
    )
    assert submit_mod.main() == 0
    assert out.exists()
    tsv = out.with_suffix(".tsv")
    lines = tsv.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(_spans())
    assert all(line.split("\t")[3] == LABELS[3] for line in lines)
    metadata = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["calibrated_on"] == "inner_oof"
    assert metadata["thresholds_source"] == "artifact"
    assert metadata["packaged_tsv_sha256"] == metadata["predictions_sha256"]
    assert metadata["zip_member"]["file"] == "predictions.tsv"
    with open(out, "rb") as handle:
        assert handle.read(2) == b"PK"


def test_validation_failure_prevents_zip_creation(monkeypatch, tmp_path):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    run = _make_run(tmp_path)
    out = tmp_path / "submission.zip"

    def bad_prediction(run_dir, participant_path, raw, tsv_path, **kwargs):
        rows = read_participant(participant_path)[:-1]  # drop one row
        write_predictions(rows, [[] for _ in rows], tsv_path)
        return {"rows": len(rows)}

    monkeypatch.setattr(submit_mod, "run_prediction", bad_prediction)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06_make_submission.py",
            "--run",
            str(run),
            "--participant",
            str(participant),
            "--raw-dir",
            str(raw_dir),
            "--out",
            str(out),
        ],
    )
    with pytest.raises(AssertionError, match="Invalid submission"):
        submit_mod.main()
    assert not out.exists()


def test_failed_rerun_preserves_previous_zip_and_tsv(
    monkeypatch, tmp_path, stub_predictor
):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    run = _make_run(tmp_path)
    out = tmp_path / "submission.zip"
    argv = [
        "06_make_submission.py",
        "--run",
        str(run),
        "--participant",
        str(participant),
        "--raw-dir",
        str(raw_dir),
        "--out",
        str(out),
        "--allow-legacy-model-metadata",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert submit_mod.main() == 0
    assert out.exists()
    before = {
        path: path.read_bytes()
        for path in (out, out.with_suffix(".tsv"), out.with_suffix(".json"))
    }

    def bad_prediction(run_dir, participant_path, raw, tsv_path, **kwargs):
        rows = read_participant(participant_path)[:-1]
        write_predictions(rows, [[] for _ in rows], tsv_path)
        return {"rows": len(rows)}

    monkeypatch.setattr(submit_mod, "run_prediction", bad_prediction)
    with pytest.raises(AssertionError, match="Invalid submission"):
        submit_mod.main()
    for path, payload in before.items():
        assert path.read_bytes() == payload
    assert not list(tmp_path.glob(".*.staging-*"))


def test_failed_rerun_preserves_previous_outputs_when_prediction_raises(
    monkeypatch, tmp_path, stub_predictor
):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    run = _make_run(tmp_path)
    out = tmp_path / "submission.zip"
    argv = [
        "06_make_submission.py",
        "--run",
        str(run),
        "--participant",
        str(participant),
        "--raw-dir",
        str(raw_dir),
        "--out",
        str(out),
        "--allow-legacy-model-metadata",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert submit_mod.main() == 0
    before = {
        path: path.read_bytes()
        for path in (out, out.with_suffix(".tsv"), out.with_suffix(".json"))
    }

    def explode(*args, **kwargs):
        raise RuntimeError("synthetic prediction failure")

    monkeypatch.setattr(submit_mod, "run_prediction", explode)
    with pytest.raises(RuntimeError, match="synthetic prediction failure"):
        submit_mod.main()
    for path, payload in before.items():
        assert path.read_bytes() == payload
    assert not list(tmp_path.glob(".*.staging-*"))


def test_post_publish_verification_failure_rolls_back(
    monkeypatch, tmp_path, stub_predictor
):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    run = _make_run(tmp_path)
    out = tmp_path / "submission.zip"
    argv = [
        "06_make_submission.py",
        "--run",
        str(run),
        "--participant",
        str(participant),
        "--raw-dir",
        str(raw_dir),
        "--out",
        str(out),
        "--allow-legacy-model-metadata",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert submit_mod.main() == 0
    before = {
        path: path.read_bytes()
        for path in (out, out.with_suffix(".tsv"), out.with_suffix(".json"))
    }

    real_verify = submit_mod.verify_submission_zip
    calls = {"n": 0}

    def flaky_verify(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("synthetic post-publish verification failure")
        return real_verify(*args, **kwargs)

    monkeypatch.setattr(submit_mod, "verify_submission_zip", flaky_verify)
    with pytest.raises(ValueError, match="post-publish"):
        submit_mod.main()
    for path, payload in before.items():
        assert path.read_bytes() == payload
    assert not list(tmp_path.glob(".*.staging-*"))
    assert not list(tmp_path.glob(".*.bak-*"))


def test_successful_rerun_replaces_the_old_output_set(
    monkeypatch, tmp_path, stub_predictor
):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    run = _make_run(tmp_path)
    out = tmp_path / "submission.zip"
    argv = [
        "06_make_submission.py",
        "--run",
        str(run),
        "--participant",
        str(participant),
        "--raw-dir",
        str(raw_dir),
        "--out",
        str(out),
        "--allow-legacy-model-metadata",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    assert submit_mod.main() == 0
    before = {
        path: path.read_bytes()
        for path in (out, out.with_suffix(".tsv"), out.with_suffix(".json"))
    }

    monkeypatch.setattr(
        predict_mod.Predictor,
        "load",
        classmethod(lambda cls, cfg, run_dir: _StubPredictor(value=0.1)),
    )
    assert submit_mod.main() == 0
    for path, payload in before.items():
        assert path.read_bytes() != payload
    metadata = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["packaged_tsv_sha256"] == metadata["predictions_sha256"]
    assert not list(tmp_path.glob(".*.staging-*"))


def test_failed_prediction_preserves_stale_tsv_and_npy(tmp_path, stub_predictor):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    run = _make_run(tmp_path, thresholds="legacy")
    out = tmp_path / "pred.tsv"
    out.write_text("stale\n", encoding="utf-8")
    out.with_suffix(".npy").write_bytes(b"stale")

    with pytest.raises(IncompatibleThresholdArtifactError):
        predict_mod.run_prediction(run, participant, raw_dir, out)
    assert out.read_text(encoding="utf-8") == "stale\n"
    assert out.with_suffix(".npy").read_bytes() == b"stale"
    assert not list(tmp_path.glob(".*.tmp*"))


def test_from_tsv_packages_validated_bytes_without_inference(monkeypatch, tmp_path):
    participant = _write_participant(tmp_path / "participant.txt")
    tsv = tmp_path / "predictions.tsv"
    rows = read_participant(participant)
    write_predictions(rows, [[LABELS[3]] for _ in rows], tsv)
    out = tmp_path / "submission.zip"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06_make_submission.py",
            "--from-tsv",
            str(tsv),
            "--participant",
            str(participant),
            "--out",
            str(out),
        ],
    )
    assert submit_mod.main() == 0
    metadata = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["inference_rerun"] is False
    assert metadata["from_tsv"] == str(tsv)
    check_submission_zip(out)
    import zipfile

    with zipfile.ZipFile(out) as archive:
        assert archive.namelist() == ["predictions.tsv"]
        assert archive.read("predictions.tsv") == tsv.read_bytes()


def test_from_tsv_rejects_invalid_tsv(monkeypatch, tmp_path):
    participant = _write_participant(tmp_path / "participant.txt")
    tsv = tmp_path / "predictions.tsv"
    rows = read_participant(participant)[:-1]
    write_predictions(rows, [[] for _ in rows], tsv)
    out = tmp_path / "submission.zip"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06_make_submission.py",
            "--from-tsv",
            str(tsv),
            "--participant",
            str(participant),
            "--out",
            str(out),
        ],
    )
    with pytest.raises(AssertionError, match="Invalid submission"):
        submit_mod.main()
    assert not out.exists()
    # The caller's source TSV must never be deleted on failure.
    assert tsv.exists()


def test_from_tsv_rejects_inference_only_flags(monkeypatch, tmp_path):
    participant = _write_participant(tmp_path / "participant.txt")
    tsv = tmp_path / "predictions.tsv"
    rows = read_participant(participant)
    write_predictions(rows, [[LABELS[3]] for _ in rows], tsv)
    out = tmp_path / "submission.zip"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06_make_submission.py",
            "--from-tsv",
            str(tsv),
            "--run",
            str(tmp_path / "run"),
            "--participant",
            str(participant),
            "--out",
            str(out),
        ],
    )
    with pytest.raises(SystemExit):
        submit_mod.main()
    assert not out.exists()


def test_from_tsv_rejects_legacy_model_metadata_flag(monkeypatch, tmp_path):
    participant = _write_participant(tmp_path / "participant.txt")
    tsv = tmp_path / "predictions.tsv"
    rows = read_participant(participant)
    write_predictions(rows, [[LABELS[3]] for _ in rows], tsv)
    out = tmp_path / "submission.zip"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "06_make_submission.py",
            "--from-tsv",
            str(tsv),
            "--participant",
            str(participant),
            "--out",
            str(out),
            "--allow-legacy-model-metadata",
        ],
    )
    with pytest.raises(SystemExit):
        submit_mod.main()
    assert not out.exists()


def test_inference_config_is_preferred_over_run_config(tmp_path):
    run = _make_run(tmp_path)
    (run / "inference_config.json").write_text(
        json.dumps({"data": {"max_length": 384}, "context": {"mode": "title_neighbours"}}),
        encoding="utf-8",
    )
    cfg, path = predict_mod.load_inference_config(run)
    assert path.name == "inference_config.json"
    assert cfg["data"]["max_length"] == 384
    assert cfg["context"]["mode"] == "title_neighbours"


def test_inference_config_falls_back_to_run_config(tmp_path):
    run = _make_run(tmp_path)
    cfg, path = predict_mod.load_inference_config(run)
    assert path.name == "config.json"
    assert cfg["context"]["mode"] == "paragraph"


# ---------------------------------------------------------------------------
# Final-fit metadata verification
# ---------------------------------------------------------------------------


def test_metadata_verification_passes_for_matching_artifacts(tmp_path):
    run, artifact = _final_run(tmp_path)
    meta = _verify(run, artifact)
    assert meta["candidate"] == "e6_roberta_ctx"
    assert meta["max_length"] == 64


def test_missing_metadata_fails_in_strict_mode(tmp_path):
    run = _make_run(tmp_path)
    artifact = load_threshold_artifact(run, require_calibrated=True)
    with pytest.raises(MissingModelMetadataError, match="st1_meta.json"):
        _verify(run, artifact)


def test_missing_metadata_legacy_opt_out_is_explicit(tmp_path):
    run = _make_run(tmp_path)
    artifact = load_threshold_artifact(run, require_calibrated=True)
    assert _verify(run, artifact, require_model_metadata=False) is None


def test_malformed_metadata_fails_even_with_legacy_opt_out(tmp_path):
    run = _make_run(tmp_path)
    (run / "st1_meta.json").write_text("{not json", encoding="utf-8")
    artifact = load_threshold_artifact(run, require_calibrated=True)
    with pytest.raises(MalformedModelMetadataError):
        _verify(run, artifact, require_model_metadata=False)


@pytest.mark.parametrize(
    "meta_overrides, message",
    [
        ({"schema_version": "st1.nested.final.v0"}, "unsupported schema_version"),
        ({"model_artifact": "model.missing"}, "unsupported model artifact"),
        ({"model_artifact_id": "0" * 64}, "model artifact bytes do not match"),
        ({"context_mode": "title_neighbours"}, "context mode"),
        ({"candidate": "other_candidate"}, "inference candidate"),
        ({"max_length": 128}, "resolved max_length"),
        ({"inference_config": "config.json"}, "inference used"),
    ],
)
def test_metadata_mismatch_aborts_inference(tmp_path, meta_overrides, message):
    run, artifact = _final_run(tmp_path, **meta_overrides)
    with pytest.raises(IncompatibleModelArtifactError, match=message):
        _verify(run, artifact)


def test_threshold_run_id_mismatch_aborts_inference(tmp_path):
    run, _ = _final_run(tmp_path)
    other = _artifact(run_id="some_other_run")
    write_threshold_artifact(run / "thresholds.json", other)
    with pytest.raises(IncompatibleThresholdArtifactError, match="run_id"):
        _verify(run, other)


def test_threshold_hash_mismatch_aborts_inference(tmp_path):
    run, _ = _final_run(tmp_path)
    mutated = _artifact(run_id=run.name, thresholds=tuple(0.25 for _ in LABELS))
    with pytest.raises(IncompatibleThresholdArtifactError, match="threshold_artifact_id"):
        _verify(run, mutated)


def test_legacy_threshold_with_metadata_aborts_even_when_loader_would_accept(tmp_path):
    run, _ = _final_run(tmp_path)
    legacy = _artifact(run_id=run.name, calibrated_on="legacy")
    with pytest.raises(IncompatibleThresholdArtifactError, match="legacy provenance"):
        _verify(run, legacy)


def test_missing_threshold_artifact_with_metadata_aborts(tmp_path):
    run, _ = _final_run(tmp_path)
    with pytest.raises(IncompatibleThresholdArtifactError, match="no calibrated threshold"):
        _verify(run, None)


def test_default_thresholds_opt_in_still_verifies_model_identity(tmp_path):
    run, _ = _final_run(tmp_path)
    cfg = json.loads((run / "inference_config.json").read_text(encoding="utf-8"))
    predictor = _StubPredictor()
    predictor.artifact_path = run / "model.joblib"
    predictor.kind = "tfidf"
    meta = verify_inference_metadata(
        run,
        artifact=None,
        cfg=cfg,
        config_path=run / "inference_config.json",
        predictor=predictor,
        require_calibration=False,
        allow_missing_artifact=True,
    )
    assert meta["candidate"] == "e6_roberta_ctx"


def test_predictor_max_length_mismatch_aborts(tmp_path):
    run, artifact = _final_run(tmp_path)
    cfg = json.loads((run / "inference_config.json").read_text(encoding="utf-8"))
    bad_predictor = _StubPredictor()
    bad_predictor.max_length = 999
    bad_predictor.artifact_path = run / "model.joblib"
    bad_predictor.kind = "tfidf"
    with pytest.raises(IncompatibleModelArtifactError, match="predictor max_length"):
        verify_inference_metadata(
            run,
            artifact=artifact,
            cfg=cfg,
            config_path=run / "inference_config.json",
            predictor=bad_predictor,
            require_calibration=True,
        )


@pytest.mark.parametrize(
    "values, message",
    [
        (np.zeros((2, len(LABELS) - 1)), "shape"),
        (np.full((2, len(LABELS)), np.nan), "non-finite"),
        (np.full((2, len(LABELS)), 1.5), "outside"),
    ],
)
def test_predict_dataframe_rejects_invalid_model_output(tmp_path, values, message):
    participant = _write_participant(tmp_path / "participant.txt")
    raw_dir = tmp_path / "raw"
    _write_raw(raw_dir)
    frame = frame_from_participant(participant, raw_dir)
    frame = frame.iloc[:2]

    class BadPredictor(_StubPredictor):
        def predict_proba(self, texts):
            return values

    with pytest.raises(IncompatibleModelArtifactError, match=message):
        predict_dataframe(frame, {"context": {"mode": "paragraph"}}, BadPredictor())


# ---------------------------------------------------------------------------
# H2: the loaded model artifact is exactly the verified one
# ---------------------------------------------------------------------------


def test_encoder_directory_is_loaded_even_with_stale_model_joblib(tmp_path):
    run, artifact, cfg = _encoder_run(tmp_path, stale_joblib=True)
    predictor = Predictor.load(cfg, run)
    assert predictor.kind == "encoder"
    assert predictor.artifact_path == run / "model"
    meta = verify_inference_metadata(
        run,
        artifact=artifact,
        cfg=cfg,
        config_path=run / "inference_config.json",
        predictor=predictor,
        require_calibration=True,
    )
    assert meta["model_artifact"] == "model"


def test_metadata_selecting_missing_directory_fails(tmp_path):
    run, artifact, cfg = _encoder_run(tmp_path, stale_joblib=False)
    # Metadata names model/, but only model.joblib exists.
    import shutil

    shutil.rmtree(run / "model")
    (run / "model.joblib").write_bytes(b"tfidf")
    with pytest.raises(IncompatibleModelArtifactError, match="model artifact is missing"):
        Predictor.load(cfg, run)


def test_metadata_selecting_missing_joblib_fails(tmp_path):
    run, artifact, cfg = _encoder_run(tmp_path)
    # Metadata names model.joblib, but only model/ exists.
    meta = json.loads((run / "st1_meta.json").read_text(encoding="utf-8"))
    meta["model_artifact"] = "model.joblib"
    (run / "st1_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(IncompatibleModelArtifactError, match="model artifact is missing"):
        Predictor.load(cfg, run)


def test_ambiguous_legacy_model_artifacts_are_rejected(tmp_path):
    run, artifact, cfg = _encoder_run(tmp_path, stale_joblib=True)
    (run / "st1_meta.json").unlink()
    with pytest.raises(IncompatibleModelArtifactError, match="Ambiguous model artifacts"):
        Predictor.load(cfg, run)


def test_selected_encoder_artifact_hash_mismatch_fails(tmp_path):
    run, artifact, cfg = _encoder_run(tmp_path, model_artifact_id="0" * 64)
    predictor = Predictor.load(cfg, run)
    with pytest.raises(IncompatibleModelArtifactError, match="model artifact bytes"):
        verify_inference_metadata(
            run,
            artifact=artifact,
            cfg=cfg,
            config_path=run / "inference_config.json",
            predictor=predictor,
            require_calibration=True,
        )


def test_valid_tfidf_run_still_loads(tmp_path):
    run, _ = _final_run(tmp_path)
    cfg = json.loads((run / "inference_config.json").read_text(encoding="utf-8"))
    predictor = Predictor.load(cfg, run)
    assert predictor.kind == "tfidf"
    assert predictor.artifact_path == run / "model.joblib"


# ---------------------------------------------------------------------------
# H3/M5: canonical inference-config identity and metadata run id
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda cfg: cfg["context"].__setitem__("window", 2), "inference_config_id"),
        (lambda cfg: cfg["context"].__setitem__("mode", "title_neighbours"), "context mode"),
        (lambda cfg: cfg["data"].__setitem__("max_length", 128), "resolved max_length"),
        (lambda cfg: cfg.__setitem__("experiment", "other"), "inference candidate"),
        (lambda cfg: cfg["train"].__setitem__("lr", 1.0), "inference_config_id"),
    ],
)
def test_inference_config_changes_abort(tmp_path, mutate, message):
    run, artifact = _final_run(tmp_path)
    path = run / "inference_config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg.setdefault("train", {})["lr"] = 2e-5
    path.write_text(json.dumps(cfg), encoding="utf-8")
    # Re-align metadata with the seeded value so only the mutation differs.
    meta = json.loads((run / "st1_meta.json").read_text(encoding="utf-8"))
    meta["inference_config_id"] = inference_config_sha256(cfg)
    (run / "st1_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    mutate(cfg)
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(IncompatibleModelArtifactError, match=message):
        _verify(run, artifact)


def test_inference_config_reformatting_is_allowed(tmp_path):
    run, artifact = _final_run(tmp_path)
    path = run / "inference_config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(cfg, indent=4, sort_keys=True), encoding="utf-8")
    assert _verify(run, artifact)["candidate"] == "e6_roberta_ctx"


def test_missing_inference_config_aborts(tmp_path):
    run, artifact = _final_run(tmp_path)
    (run / "inference_config.json").unlink()
    with pytest.raises(IncompatibleModelArtifactError, match="inference used"):
        _verify(run, artifact)


def test_malformed_inference_config_aborts(tmp_path):
    run, artifact = _final_run(tmp_path)
    (run / "inference_config.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        _verify(run, artifact)


def test_metadata_run_id_mismatch_aborts(tmp_path):
    run, artifact = _final_run(tmp_path)
    meta = json.loads((run / "st1_meta.json").read_text(encoding="utf-8"))
    meta["run_id"] = "some_other_run"
    (run / "st1_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(IncompatibleModelArtifactError, match="run_id"):
        _verify(run, artifact)

