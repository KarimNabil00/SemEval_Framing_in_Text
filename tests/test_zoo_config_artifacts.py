"""Configuration, artifact, trainer and CLI tests for the Model Zoo experiment.

These tests use synthetic/fake model objects and never download pretrained
weights or touch competition data.
"""

from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from st1.constants import LABELS
from st1.train.artifacts import ArtifactMismatchError, load_json
from st1.train.nested import CandidateSpec, dataset_fingerprint
from st1.zoo import config as config_module
from st1.zoo import trainer as trainer_module
from st1.zoo.artifacts import (
    RUNTIME_COMPATIBILITY_FIELDS,
    RuntimeCompatibilityError,
    build_manifest,
    check_runtime_compatibility,
    collect_environment,
    create_unique_run_dir,
    package_artifacts,
    package_versions,
    verify_final_packaging,
    verify_run_manifest,
    write_checksums,
)
from st1.zoo.config import (
    CANONICAL_CANDIDATE_IDS,
    CANONICAL_MODEL_IDS,
    CANONICAL_MODEL_REVISIONS,
    REVISION_POLICY,
    ZOO_SOURCE_FILES,
    ModelRevisionError,
    detect_runtime,
    is_immutable_revision,
    load_experiment_config,
    missing_packages_for_training,
    preflight_candidate_packages,
    required_packages_for_model,
    resolve_model_revision,
    resolve_runtime_profile,
    resolved_training_config,
    zoo_source_fingerprint,
)
from st1.zoo.trainer import ZooModelHandle, ZooTrainer, ZooTrainingError

ROOT = Path(__file__).resolve().parents[1]
T4_RUNTIME = {
    "cuda": True,
    "gpu_count": 1,
    "gpu_names": ["Tesla T4"],
    "gpu_memory_gb": 15.0,
    "gpu_memory_gb_per_device": [15.0],
}
CPU_RUNTIME = {"cuda": False, "gpu_count": 0, "gpu_names": [], "gpu_memory_gb": None}


def default_experiment(runtime=None):
    return load_experiment_config(
        ROOT / "configs" / "experiment" / "model_zoo_ensemble.yaml",
        runtime=runtime or T4_RUNTIME,
    )


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------


def test_default_config_declares_six_unique_canonical_candidates():
    experiment = default_experiment()
    names = [candidate.name for candidate in experiment.candidates]
    assert names == list(CANONICAL_CANDIDATE_IDS)
    assert len(names) == len(set(names)) == 6
    assert [experiment.training_config(name)["model_id"] for name in names] == [
        CANONICAL_MODEL_IDS[name] for name in names
    ]
    training = experiment.training_config("e2_xlmr_para")
    assert training["model_id"] == "FacebookAI/xlm-roberta-base"
    assert training["input_format"] == "paragraph"
    assert experiment.training_config("e3_xlmr_title")["max_length"] == 320
    assert experiment.training_config("e6_roberta_ctx")["input_format"] == "title_neighbours"
    assert experiment.training_config("e6_roberta_ctx")["max_length"] == 384
    assert experiment.training_config("e7_deberta_v3_base")["model_id"] == "microsoft/deberta-v3-base"
    assert experiment.training_config("e8_roberta_large")["model_id"] == "FacebookAI/roberta-large"
    assert experiment.training_config("e9_electra_base")["model_id"] == "google/electra-base-discriminator"
    assert experiment.nested_settings.outer_folds == 5
    assert experiment.nested_settings.inner_folds == 3
    assert experiment.nested_settings.seeds == (42,)
    assert experiment.nested_settings.candidate_selection_metric == "micro_f1"
    assert experiment.ensemble_settings.selection_metric == "micro_f1"
    assert experiment.ensemble_settings.include_all_pairs is True
    assert experiment.ensemble_settings.include_all_triples is True
    assert experiment.artifacts_cfg["checkpoint_policy"] == "references_only"
    assert experiment.config_payload["label_order"] == list(LABELS)
    assert experiment.config_payload["official_leaderboard_objective"] == "UNVERIFIED"


def test_resource_profiles_are_selected_automatically_and_override_candidates():
    t4 = default_experiment(T4_RUNTIME)
    assert t4.resource_profile.name == "t4_16gb"
    e8 = t4.training_config("e8_roberta_large")
    assert e8["batch_size"] == 4
    assert e8["grad_accum"] == 4
    assert e8["effective_batch_size"] == 16
    assert e8["gradient_checkpointing"] is True
    assert e8["mixed_precision"] == "fp16"
    assert e8["lr"] == pytest.approx(1e-5)
    assert e8["dataloader_num_workers"] == 2
    e7 = t4.training_config("e7_deberta_v3_base")
    assert e7["gradient_checkpointing"] is True
    assert e7["batch_size"] == 4

    low_memory = default_experiment(
        {"cuda": True, "gpu_memory_gb": 8.0, "gpu_names": ["GTX 1070"]}
    )
    assert low_memory.resource_profile.name == "low_memory_gpu"
    assert low_memory.training_config("e8_roberta_large")["batch_size"] == 2
    assert low_memory.training_config("e8_roberta_large")["grad_accum"] == 8
    assert low_memory.training_config("e2_xlmr_para")["gradient_checkpointing"] is True

    cpu = default_experiment(CPU_RUNTIME)
    assert cpu.resource_profile.name == "cpu"
    e2_cpu = cpu.training_config("e2_xlmr_para")
    assert e2_cpu["batch_size"] == 2
    assert e2_cpu["grad_accum"] == 8
    assert e2_cpu["mixed_precision"] == "none"
    assert e2_cpu["fp16"] is False
    assert e2_cpu["dataloader_num_workers"] == 0

    large_gpu = default_experiment(
        {"cuda": True, "gpu_memory_gb": 24.0, "gpu_names": ["A10G"]}
    )
    assert large_gpu.resource_profile.name == "default"

    forced = load_experiment_config(
        ROOT / "configs" / "experiment" / "model_zoo_ensemble.yaml",
        runtime=T4_RUNTIME,
        profile_override="cpu",
    )
    assert forced.resource_profile.name == "cpu"
    assert forced.training_config("e8_roberta_large")["batch_size"] == 1
    with pytest.raises(ValueError, match="unknown resource profile"):
        load_experiment_config(
            ROOT / "configs" / "experiment" / "model_zoo_ensemble.yaml",
            runtime=T4_RUNTIME,
            profile_override="does_not_exist",
        )


def test_config_fingerprint_covers_result_affecting_source(monkeypatch):
    first = default_experiment(T4_RUNTIME)
    assert first.config_payload["source_fingerprint"] == zoo_source_fingerprint()
    monkeypatch.setattr(config_module, "zoo_source_fingerprint", lambda: "a" * 64)
    changed = default_experiment(T4_RUNTIME)
    assert changed.config_payload["source_fingerprint"] == "a" * 64
    assert changed.config_fingerprint != first.config_fingerprint


def test_config_fingerprint_is_stable_and_sensitive_to_runtime_subset_and_changes(tmp_path):
    first = default_experiment(T4_RUNTIME)
    second = default_experiment(T4_RUNTIME)
    assert first.config_fingerprint == second.config_fingerprint
    assert len(first.config_fingerprint) == 64

    cpu = default_experiment(CPU_RUNTIME)
    assert cpu.config_fingerprint != first.config_fingerprint

    subset = load_experiment_config(
        ROOT / "configs" / "experiment" / "model_zoo_ensemble.yaml",
        runtime=T4_RUNTIME,
        candidate_subset=["e2_xlmr_para", "e9_electra_base"],
    )
    assert [candidate.name for candidate in subset.candidates] == [
        "e2_xlmr_para",
        "e9_electra_base",
    ]
    assert subset.config_fingerprint != first.config_fingerprint

    original = (ROOT / "configs" / "experiment" / "model_zoo_ensemble.yaml").read_text(
        encoding="utf-8"
    )
    changed = tmp_path / "model_zoo_ensemble.yaml"
    changed.write_text(
        original.replace("max_combinations: 128", "max_combinations: 256"),
        encoding="utf-8",
    )
    changed_experiment = load_experiment_config(changed, runtime=T4_RUNTIME)
    assert changed_experiment.config_fingerprint != first.config_fingerprint


def test_default_config_rejects_duplicates_missing_canonical_and_model_mismatch(tmp_path):
    original = (ROOT / "configs" / "experiment" / "model_zoo_ensemble.yaml").read_text(
        encoding="utf-8"
    )
    duplicate = tmp_path / "model_zoo_ensemble.yaml"
    duplicate.write_text(
        original.replace("- id: e3_xlmr_title", "- id: e2_xlmr_para", 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate candidate identifier"):
        load_experiment_config(duplicate, runtime=T4_RUNTIME)

    missing = tmp_path / "model_zoo_ensemble.yaml"
    missing.write_text(
        original.replace("  - id: e9_electra_base\n    config: e9_electra_base\n", ""),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="canonical candidate"):
        load_experiment_config(missing, runtime=T4_RUNTIME)

    mismatch = tmp_path / "model_zoo_ensemble.yaml"
    mismatch.write_text(
        original.replace(
            "  - id: e2_xlmr_para\n    config: e2_xlmr_para",
            "  - id: e2_xlmr_para\n    config: e2_xlmr_para\n    overrides:\n"
            "      model:\n        name: roberta-base",
            1,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must use model"):
        load_experiment_config(mismatch, runtime=T4_RUNTIME)


def test_resolved_training_config_covers_all_configurable_knobs():
    cfg = {
        "model": {
            "type": "encoder",
            "name": "org/model",
            "tokenizer_name": "org/tokenizer",
            "revision": "abc123",
            "tokenizer_revision": "tok456",
            "trust_remote_code": True,
            "gradient_checkpointing": True,
        },
        "context": {"mode": "title_neighbours", "window": 2},
        "data": {"max_length": 384},
        "train": {
            "batch_size": 4,
            "grad_accum": 3,
            "epochs": 8,
            "min_epochs": 3,
            "lr": 2e-5,
            "head_lr": 1e-3,
            "weight_decay": 0.02,
            "warmup_ratio": 0.1,
            "scheduler": "cosine",
            "early_stopping_patience": 2,
            "checkpoint_threshold": 0.3,
            "seed": 7,
            "mixed_precision": "bf16",
            "dataloader_num_workers": 2,
            "eval_batch_size": 16,
            "pos_weight": True,
            "max_grad_norm": 0.5,
            "doc_aux_weight": 0.2,
        },
        "seed": 42,
    }
    resolved = resolved_training_config(cfg)
    assert resolved["model_id"] == "org/model"
    assert resolved["tokenizer_id"] == "org/tokenizer"
    assert resolved["revision"] == "abc123"
    assert resolved["tokenizer_revision"] == "tok456"
    assert resolved["trust_remote_code"] is True
    assert resolved["input_format"] == "title_neighbours"
    assert resolved["context_window"] == 2
    assert resolved["max_length"] == 384
    assert resolved["batch_size"] == 4
    assert resolved["grad_accum"] == 3
    assert resolved["effective_batch_size"] == 12
    assert resolved["epochs"] == 8
    assert resolved["min_epochs"] == 3
    assert resolved["lr"] == pytest.approx(2e-5)
    assert resolved["head_lr"] == pytest.approx(1e-3)
    assert resolved["weight_decay"] == pytest.approx(0.02)
    assert resolved["warmup_ratio"] == pytest.approx(0.1)
    assert resolved["scheduler"] == "cosine"
    assert resolved["early_stopping_patience"] == 2
    assert resolved["checkpoint_threshold"] == pytest.approx(0.3)
    assert resolved["seed"] == 7
    assert resolved["mixed_precision"] == "bf16"
    assert resolved["fp16"] is False
    assert resolved["gradient_checkpointing"] is True
    assert resolved["dataloader_num_workers"] == 2
    assert resolved["eval_batch_size"] == 16
    assert resolved["pos_weight"] is True
    assert resolved["max_grad_norm"] == pytest.approx(0.5)
    assert resolved["doc_aux_weight"] == pytest.approx(0.2)

    # tokenizer revision defaults to model revision, and tokenizer id defaults to model id.
    minimal = resolved_training_config(
        {
            "model": {"type": "encoder", "name": "org/model", "revision": "rev"},
            "context": {"mode": "paragraph"},
        }
    )
    assert minimal["tokenizer_id"] == "org/model"
    assert minimal["tokenizer_revision"] == "rev"
    assert minimal["scheduler"] == "linear"
    assert minimal["mixed_precision"] == "fp16"


@pytest.mark.parametrize(
    "mutation, match",
    [
        (lambda c: c["model"].update(type="tfidf"), "model.type='encoder'"),
        (lambda c: c["model"].pop("name"), "model.name"),
        (lambda c: c["train"].update(epochs=0), "epochs"),
        (lambda c: c["train"].update(min_epochs=9), "min_epochs"),
        (lambda c: c["train"].update(lr=0.0), "lr"),
        (lambda c: c["train"].update(scheduler="exponential"), "scheduler"),
        (lambda c: c["train"].update(mixed_precision="fp8"), "mixed_precision"),
        (lambda c: c["train"].update(dataloader_num_workers=-1), "dataloader_num_workers"),
        (lambda c: c["train"].update(gradient_checkpointing="yes"), "gradient_checkpointing"),
        (lambda c: c["train"].update(warmup_ratio=1.0), "warmup_ratio"),
        (lambda c: c["train"].update(weight_decay=-0.1), "weight_decay"),
        (lambda c: c["train"].update(early_stopping_patience=-1), "early_stopping_patience"),
        (lambda c: c["train"].update(batch_size=0), "batch_size"),
        (lambda c: c["train"].update(grad_accum=0), "grad_accum"),
    ],
)
def test_resolved_training_config_rejects_invalid_values(mutation, match):
    def base():
        return {
            "model": {"type": "encoder", "name": "org/model"},
            "context": {"mode": "paragraph"},
            "train": {
                "batch_size": 4,
                "grad_accum": 1,
                "epochs": 4,
                "min_epochs": 2,
                "lr": 2e-5,
            },
        }

    cfg = base()
    mutation(cfg)
    with pytest.raises(ValueError, match=match):
        resolved_training_config(cfg)


def test_zoo_source_fingerprint_is_deterministic_and_content_addressed(tmp_path):
    tree = tmp_path / "tree"
    for relative in ZOO_SOURCE_FILES:
        path = tree / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"content for {relative}\n", encoding="utf-8")
    first = zoo_source_fingerprint(tree)
    second = zoo_source_fingerprint(tree)
    assert first == second
    assert len(first) == 64
    target = tree / ZOO_SOURCE_FILES[0]
    target.write_text(target.read_text(encoding="utf-8") + "changed\n", encoding="utf-8")
    assert zoo_source_fingerprint(tree) != first
    with pytest.raises(FileNotFoundError):
        zoo_source_fingerprint(tmp_path / "missing")


def test_detect_runtime_and_profile_resolution_on_unknown_runtime():
    runtime = detect_runtime()
    assert isinstance(runtime, dict)
    assert "cuda" in runtime and isinstance(runtime["cuda"], bool)
    profile = resolve_runtime_profile(
        {"profiles": {"p": {"when": {"cuda": True, "min_gpu_memory_gb": 12}}}},
        runtime=CPU_RUNTIME,
    )
    assert profile.name == "default"
    assert profile.overrides == {}
    with pytest.raises(ValueError, match="candidate_overrides"):
        resolve_runtime_profile(
            {"profiles": {"p": {"candidate_overrides": "bad"}}},
            runtime=CPU_RUNTIME,
            profile_override="p",
        )


# ---------------------------------------------------------------------------
# Artifacts, manifests, environment and packaging
# ---------------------------------------------------------------------------


def test_unique_run_dirs_never_overwrite_and_reject_unsafe_ids(tmp_path):
    root = tmp_path / "runs"
    first = create_unique_run_dir(root)
    second = create_unique_run_dir(root)
    assert first != second
    assert first.is_dir() and second.is_dir()
    explicit = create_unique_run_dir(root, run_id="zoo-fixed-id")
    assert explicit.name == "zoo-fixed-id"
    with pytest.raises(FileExistsError):
        create_unique_run_dir(root, run_id="zoo-fixed-id")
    for bad in ("../escape", "a/b", "a\\b", "..", "  "):
        with pytest.raises(ValueError):
            create_unique_run_dir(root, run_id=bad)


def test_environment_capture_contains_provenance_and_no_secret_material(tmp_path):
    experiment = default_experiment(T4_RUNTIME)
    environment = collect_environment(
        run_id="zoo-env-test",
        experiment=experiment,
        trainer_kind="FakeTrainer",
        source_fingerprint="source-hash",
    )
    assert environment["run_id"] == "zoo-env-test"
    assert environment["config_fingerprint"] == experiment.config_fingerprint
    assert environment["source_fingerprint"] == "source-hash"
    assert environment["label_order"] == list(LABELS)
    assert environment["git_sha"]
    assert environment["trainer_kind"] == "FakeTrainer"
    assert set(environment["packages"]) >= {"numpy", "pandas", "torch", "transformers"}
    assert len(environment["models"]) == 6
    text = json.dumps(environment).lower()
    for marker in ("ghp_", "github_pat_", "github_token", "authorization", "bearer "):
        assert marker not in text
    versions = package_versions()
    assert versions["numpy"] is not None


def _finalize_packaged_run_dir(tmp_path: Path, experiment, files: dict[str, str] | None = None):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    payloads = files or {"a.txt": "alpha\n", "nested/b.txt": "beta\n"}
    for relative, content in payloads.items():
        path = run_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    pending = build_manifest(
        run_dir,
        run_id="zoo-package",
        experiment=experiment,
        source_fingerprint="source",
        dataset={"sha256": "dataset", "n_rows": 3},
        status="complete",
        extra={"headline_metrics": {"micro_f1": 0.5}, "packaging_status": "pending"},
    )
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(pending, indent=2), encoding="utf-8")
    write_checksums(run_dir)
    packaged = package_artifacts(run_dir)
    packaging = {
        "status": "PACKAGED",
        "zip_name": packaged["zip_name"],
        "zip_sha256": packaged["sha256"],
        "n_files": packaged["n_files"],
    }
    (run_dir / "packaging.json").write_text(
        json.dumps(packaging, indent=2), encoding="utf-8"
    )
    final = build_manifest(
        run_dir,
        run_id="zoo-package",
        experiment=experiment,
        source_fingerprint="source",
        dataset={"sha256": "dataset", "n_rows": 3},
        status="complete",
        extra={
            "headline_metrics": {"micro_f1": 0.5},
            "packaging_status": packaging["status"],
            "packaging": packaging,
        },
    )
    manifest_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    write_checksums(run_dir)
    return run_dir, final, packaging, packaged


def test_manifest_checksums_and_zip_packaging_detects_tampering(tmp_path):
    experiment = default_experiment(CPU_RUNTIME)
    run_dir, _, packaging, packaged = _finalize_packaged_run_dir(tmp_path, experiment)
    assert packaged["n_files"] >= 4
    with zipfile.ZipFile(run_dir / "artifacts.zip") as archive:
        names = set(archive.namelist())
    assert {"manifest.json", "checksums.sha256", "a.txt", "nested/b.txt"} <= names
    assert "artifacts.zip" not in names
    assert "packaging.json" not in names

    loaded = verify_run_manifest(run_dir)
    assert loaded["run_id"] == "zoo-package"
    assert loaded["status"] == "complete"
    assert loaded["official_leaderboard_objective"] == "UNVERIFIED"
    assert loaded["packaging_status"] == "PACKAGED"
    assert loaded["packaging"]["zip_sha256"] == packaging["zip_sha256"]
    listed = {entry["path"] for entry in loaded["artifacts"]}
    assert {"a.txt", "nested/b.txt", "artifacts.zip", "packaging.json"} <= listed

    (run_dir / "a.txt").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ArtifactMismatchError):
        verify_run_manifest(run_dir)


@pytest.mark.parametrize(
    "damage, match",
    [
        (lambda run_dir: (run_dir / "a.txt").unlink(), "missing"),
        (
            lambda run_dir: (run_dir / "a.txt").write_text("tampered\n", encoding="utf-8"),
            "hash mismatch",
        ),
        (
            lambda run_dir: (run_dir / "unexpected.txt").write_text(
                "extra\n", encoding="utf-8"
            ),
            "unexpected file is not listed in manifest.json",
        ),
        (
            lambda run_dir: (run_dir / "orphan.tmp").write_text(
                "stale temp\n", encoding="utf-8"
            ),
            "unexpected file is not listed in manifest.json",
        ),
        (
            lambda run_dir: (
                (run_dir / "__pycache__").mkdir(exist_ok=True),
                (run_dir / "__pycache__" / "stale.pyc").write_bytes(b"cache"),
            ),
            "unexpected file is not listed in manifest.json",
        ),
        (
            lambda run_dir: (run_dir / "nested" / "extra.txt").write_text(
                "extra\n", encoding="utf-8"
            ),
            "unexpected file is not listed in manifest.json",
        ),
        (
            lambda run_dir: (run_dir / "checksums.sha256").unlink(),
            "checksums.sha256 is missing",
        ),
        (
            lambda run_dir: (run_dir / "artifacts.zip").write_bytes(b"not a zip"),
            "hash mismatch",
        ),
    ],
)
def test_verify_run_manifest_rejects_missing_changed_and_unexpected_artifacts(
    tmp_path, damage, match
):
    experiment = default_experiment(CPU_RUNTIME)
    run_dir, _, _, _ = _finalize_packaged_run_dir(tmp_path, experiment)
    verify_run_manifest(run_dir)
    damage(run_dir)
    with pytest.raises(ArtifactMismatchError, match=match):
        verify_run_manifest(run_dir)


def test_verify_run_manifest_rejects_checksum_mismatch_with_manifest_list(tmp_path):
    experiment = default_experiment(CPU_RUNTIME)
    run_dir, _, _, _ = _finalize_packaged_run_dir(tmp_path, experiment)
    checksum_path = run_dir / "checksums.sha256"
    lines = checksum_path.read_text(encoding="utf-8").splitlines()
    checksum_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ArtifactMismatchError, match="checksums.sha256 does not match"):
        verify_run_manifest(run_dir)


def _finalize_complete_packaged_run_dir(tmp_path: Path, experiment):
    run_dir = tmp_path / "complete_package"
    run_dir.mkdir()
    files = {
        "experiment_config.json": "{}\n",
        "environment.json": "{}\n",
        "model_results.csv": "candidate\n",
        "per_label_metrics.csv": "label\n",
        "ensemble_results.csv": "scope\n",
        "fold_metrics.json": "[]\n",
        "run_summary.json": "{}\n",
        "ensemble_oof.parquet": "placeholder\n",
        "report.md": "# report\n",
        "state.json": "{}\n",
        "outer/outer_00/decision.json": "{}\n",
    }
    for relative, content in files.items():
        path = run_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    base_extra = {
        "headline_metrics": {"micro_f1": 0.5},
        "packaging_status": "pending",
    }
    pending = build_manifest(
        run_dir,
        run_id="zoo-package",
        experiment=experiment,
        source_fingerprint="source",
        dataset={"sha256": "dataset", "n_rows": 3},
        status="complete",
        extra=base_extra,
    )
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(pending, indent=2), encoding="utf-8")
    write_checksums(run_dir)
    packaged = package_artifacts(run_dir)
    packaging = {
        "status": "PACKAGED",
        "zip_name": packaged["zip_name"],
        "zip_sha256": packaged["sha256"],
        "n_files": packaged["n_files"],
    }
    (run_dir / "packaging.json").write_text(
        json.dumps(packaging, indent=2), encoding="utf-8"
    )
    summary = {
        "status": "complete",
        "packaging_status": packaging["status"],
        "packaging": packaging,
    }
    state = {
        "status": "complete",
        "packaging_status": packaging["status"],
        "artifacts_zip_sha256": packaging["zip_sha256"],
    }
    (run_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (run_dir / "state.json").write_text(
        json.dumps(state, indent=2), encoding="utf-8"
    )
    final = build_manifest(
        run_dir,
        run_id="zoo-package",
        experiment=experiment,
        source_fingerprint="source",
        dataset={"sha256": "dataset", "n_rows": 3},
        status="complete",
        extra={
            **base_extra,
            "packaging_status": packaging["status"],
            "packaging": packaging,
        },
    )
    manifest_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    write_checksums(run_dir)
    return run_dir, final, packaging


def test_verify_final_packaging_accepts_complete_package(tmp_path):
    experiment = default_experiment(CPU_RUNTIME)
    run_dir, _, packaging = _finalize_complete_packaged_run_dir(tmp_path, experiment)

    manifest = verify_run_manifest(run_dir)
    verify_final_packaging(run_dir, manifest)

    assert manifest["packaging_status"] == "PACKAGED"
    assert manifest["packaging"] == packaging


@pytest.mark.parametrize(
    "damage, match",
    [
        (
            lambda run_dir: (run_dir / "report.md").unlink(),
            "artifact is missing: report.md",
        ),
        (
            lambda run_dir: (run_dir / "model_results.csv").write_text(
                "tampered\n", encoding="utf-8"
            ),
            "artifact hash mismatch for model_results.csv",
        ),
    ],
)
def test_verify_final_packaging_rejects_missing_or_modified_artifacts(
    tmp_path, damage, match
):
    experiment = default_experiment(CPU_RUNTIME)
    run_dir, _, _ = _finalize_complete_packaged_run_dir(tmp_path, experiment)
    verify_final_packaging(run_dir, verify_run_manifest(run_dir))

    damage(run_dir)
    with pytest.raises(ArtifactMismatchError, match=match):
        verify_final_packaging(run_dir, verify_run_manifest(run_dir))


def test_verify_final_packaging_rejects_zip_digest_mismatch(tmp_path):
    experiment = default_experiment(CPU_RUNTIME)
    run_dir, _, packaging = _finalize_complete_packaged_run_dir(tmp_path, experiment)

    # Replace the archive and refresh the manifest/checksum record so only the
    # external ZIP digest relation in the final packaging chain is broken.
    (run_dir / "artifacts.zip").write_bytes(b"replacement archive bytes")
    rebuilt = build_manifest(
        run_dir,
        run_id="zoo-package",
        experiment=experiment,
        source_fingerprint="source",
        dataset={"sha256": "dataset", "n_rows": 3},
        status="complete",
        extra={
            "headline_metrics": {"micro_f1": 0.5},
            "packaging_status": packaging["status"],
            "packaging": packaging,
        },
    )
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(rebuilt, indent=2), encoding="utf-8")
    write_checksums(run_dir)

    manifest = verify_run_manifest(run_dir)
    with pytest.raises(ArtifactMismatchError, match="artifacts.zip SHA-256 mismatch"):
        verify_final_packaging(run_dir, manifest)


@pytest.mark.parametrize(
    "mutate, match",
    [
        (
            lambda run_dir, packaging: (
                (run_dir / "packaging.json").write_text(
                    json.dumps({**packaging, "status": "pending"}), encoding="utf-8"
                )
            ),
            "artifact hash mismatch for packaging.json",
        ),
        (
            lambda run_dir, packaging: (
                (run_dir / "run_summary.json").unlink()
            ),
            "artifact is missing: run_summary.json",
        ),
        (
            lambda run_dir, packaging: (
                (run_dir / "__pycache__").mkdir(exist_ok=True),
                (run_dir / "__pycache__" / "extra.pyc").write_bytes(b"cache"),
            ),
            "unexpected file is not listed in manifest.json",
        ),
    ],
)
def test_verify_final_packaging_rejects_broken_package_records(
    tmp_path, mutate, match
):
    experiment = default_experiment(CPU_RUNTIME)
    run_dir, _, packaging = _finalize_complete_packaged_run_dir(tmp_path, experiment)

    mutate(run_dir, packaging)
    with pytest.raises(ArtifactMismatchError, match=match):
        verify_final_packaging(run_dir, verify_run_manifest(run_dir))


# ---------------------------------------------------------------------------
# Trainer failure capture and checkpoint/reference policy
# ---------------------------------------------------------------------------


def test_zoo_trainer_candidate_config_and_invalid_epochs_fail_fast(tmp_path):
    trainer = ZooTrainer()
    candidate = CandidateSpec(
        name="tiny",
        config={
            "model": {"type": "encoder", "name": "org/model"},
            "context": {"mode": "paragraph"},
            "train": {"batch_size": 2, "grad_accum": 1, "epochs": 2, "min_epochs": 1},
        },
    )
    assert trainer.is_epoch_based(candidate) is True
    with pytest.raises(ValueError, match="epochs"):
        trainer.fit_fixed(candidate, pd.DataFrame(), 0, tmp_path / "out")
    with pytest.raises(ValueError, match="epochs"):
        trainer.fit_fixed(candidate, pd.DataFrame(), True, tmp_path / "out")


def test_tokenizer_and_model_load_failures_record_exact_reason(monkeypatch):
    import transformers

    def raise_load(*args, **kwargs):
        raise RuntimeError("network disabled in test")

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", staticmethod(raise_load)
    )
    with pytest.raises(ZooTrainingError) as tokenizer_error:
        trainer_module._load_tokenizer(
            {
                "tokenizer_id": "org/tokenizer",
                "tokenizer_revision": "rev-tok",
                "trust_remote_code": False,
            }
        )
    message = str(tokenizer_error.value)
    assert "failed to load tokenizer" in message
    assert "org/tokenizer" in message
    assert "rev-tok" in message
    assert "RuntimeError: network disabled in test" in message

    monkeypatch.setattr(
        transformers.AutoModelForSequenceClassification,
        "from_pretrained",
        staticmethod(raise_load),
    )
    with pytest.raises(ZooTrainingError) as model_error:
        trainer_module._load_model(
            {
                "model_id": "org/model",
                "revision": "rev-model",
                "trust_remote_code": False,
            },
            num_labels=len(LABELS),
        )
    message = str(model_error.value)
    assert "failed to load model" in message
    assert "org/model" in message
    assert "rev-model" in message
    assert "RuntimeError: network disabled in test" in message


class _DummyModel:
    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "config.json").write_text("{}", encoding="utf-8")


class _DummyTokenizer:
    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def _patch_fake_training(monkeypatch, trainer):
    calls = []

    def fake_train(candidate, train_df, val_df, *, epochs, output_dir):
        calls.append({"candidate": candidate.name, "epochs": epochs, "val_df": val_df})
        history = [{"epoch": epoch, "train_loss": 0.5} for epoch in range(1, epochs + 1)]
        metadata = {
            "model_id": "org/model",
            "tokenizer_id": "org/model",
            "revision": None,
            "model_class": "_DummyModel",
        }
        return (
            _DummyModel(),
            _DummyTokenizer(),
            None,
            epochs,
            history,
            None,
            metadata,
        )

    monkeypatch.setattr(trainer, "_train", fake_train)
    return calls


def _tiny_candidate() -> CandidateSpec:
    return CandidateSpec(
        name="tiny",
        config={
            "model": {"type": "encoder", "name": "org/model"},
            "context": {"mode": "paragraph"},
            "data": {"max_length": 64},
            "train": {
                "batch_size": 2,
                "grad_accum": 1,
                "epochs": 2,
                "min_epochs": 1,
                "mixed_precision": "none",
                "fp16": False,
            },
        },
    )


def test_fit_fixed_reference_mode_does_not_save_weights(tmp_path, monkeypatch):
    trainer = ZooTrainer(save_checkpoints=False)
    calls = _patch_fake_training(monkeypatch, trainer)
    output_dir = tmp_path / "outer_fit"
    handle = trainer.fit_fixed(_tiny_candidate(), pd.DataFrame(), 3, output_dir)
    assert calls == [{"candidate": "tiny", "epochs": 3, "val_df": None}]
    assert isinstance(handle, ZooModelHandle)
    assert handle.kind == "encoder_reference"
    assert handle.saved_checkpoint is False
    assert handle.path == output_dir / "model_reference"
    assert not (output_dir / "model").exists()
    reference_meta = load_json(output_dir / "model_reference" / "zoo_checkpoint_meta.json")
    assert reference_meta["saved_checkpoint"] is False
    assert reference_meta["label_order"] == list(LABELS)
    assert reference_meta["epochs"] == 3
    assert reference_meta["reference_id"]
    history = load_json(output_dir / "fit_history.json")
    assert history["epochs"] == 3
    assert len(history["history"]) == 3
    assert history["training_config"]["model_id"] == "org/model"
    assert handle.metadata["label_order"] == list(LABELS)
    assert handle.metadata["saved_checkpoint"] is False


def test_fit_fixed_checkpoint_mode_saves_compatible_checkpoint_metadata(tmp_path, monkeypatch):
    trainer = ZooTrainer(save_checkpoints=True)
    calls = _patch_fake_training(monkeypatch, trainer)
    output_dir = tmp_path / "outer_fit"
    handle = trainer.fit_fixed(_tiny_candidate(), pd.DataFrame(), 2, output_dir)
    assert len(calls) == 1
    assert handle.kind == "encoder_checkpoint"
    assert handle.saved_checkpoint is True
    checkpoint_dir = output_dir / "model"
    assert handle.path == checkpoint_dir
    assert not (output_dir / "model_reference").exists()
    assert (checkpoint_dir / "config.json").is_file()
    assert (checkpoint_dir / "tokenizer_config.json").is_file()
    meta = load_json(checkpoint_dir / "zoo_checkpoint_meta.json")
    assert meta["saved_checkpoint"] is True
    assert meta["label_order"] == list(LABELS)
    assert meta["training_config"]["model_id"] == "org/model"
    assert meta["training_config"]["max_length"] == 64
    assert meta["epochs"] == 2


# ---------------------------------------------------------------------------
# CLI contract (configuration only, no dataset or model download)
# ---------------------------------------------------------------------------


def test_cli_list_config_and_invalid_profile_exit_codes():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "09_zoo_ensemble.py"), "--list-config"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert [entry["id"] for entry in payload["candidates"]] == list(
        CANONICAL_CANDIDATE_IDS
    )
    assert payload["config_fingerprint"]

    subset = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "09_zoo_ensemble.py"),
            "--candidate",
            "e2_xlmr_para",
            "--candidate",
            "e9_electra_base",
            "--list-config",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert subset.returncode == 0, subset.stderr
    subset_payload = json.loads(subset.stdout)
    assert [entry["id"] for entry in subset_payload["candidates"]] == [
        "e2_xlmr_para",
        "e9_electra_base",
    ]

    bad_profile = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "09_zoo_ensemble.py"),
            "--profile",
            "no_such_profile",
            "--list-config",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert bad_profile.returncode == 3
    combined = (bad_profile.stdout + bad_profile.stderr).lower()
    assert "configuration error" in combined
    assert "no_such_profile" in combined


# ---------------------------------------------------------------------------
# Revision pinning, package preflight, runtime metadata and data fingerprint
# ---------------------------------------------------------------------------


def test_default_model_revisions_are_pinned_immutable_and_persisted():
    assert set(CANONICAL_MODEL_REVISIONS) == set(CANONICAL_CANDIDATE_IDS)
    for candidate_id, revisions in CANONICAL_MODEL_REVISIONS.items():
        assert set(revisions) == {"model", "tokenizer"}
        assert is_immutable_revision(revisions["model"]), candidate_id
        assert is_immutable_revision(revisions["tokenizer"]), candidate_id

    experiment = load_experiment_config(
        ROOT / "configs" / "experiment" / "model_zoo_ensemble.yaml",
        runtime=T4_RUNTIME,
        allow_network_revisions=False,
    )
    assert experiment.config_payload["revision_policy"] == REVISION_POLICY
    assert REVISION_POLICY == "immutable_hf_commit"
    payload_by_id = {
        entry["id"]: entry for entry in experiment.config_payload["candidates"]
    }
    for candidate_id, revisions in CANONICAL_MODEL_REVISIONS.items():
        training = experiment.training_config(candidate_id)
        assert training["revision"] == revisions["model"]
        assert training["tokenizer_revision"] == revisions["tokenizer"]
        assert payload_by_id[candidate_id]["revision"] == revisions["model"]
        assert (
            payload_by_id[candidate_id]["training_config"]["revision"]
            == revisions["model"]
        )
        candidate_cfg = experiment.candidate_config(candidate_id)
        assert candidate_cfg["model"]["revision"] == revisions["model"]
        assert (
            candidate_cfg["model"]["tokenizer_revision"] == revisions["tokenizer"]
        )
        assert candidate_cfg["model"]["name"] == CANONICAL_MODEL_IDS[candidate_id]

    environment = collect_environment(
        run_id="zoo-revision-test",
        experiment=experiment,
        trainer_kind="FakeTrainer",
        source_fingerprint="source-hash",
    )
    for model in environment["models"]:
        revisions = CANONICAL_MODEL_REVISIONS[model["candidate"]]
        assert model["revision"] == revisions["model"]
        assert model["tokenizer_revision"] == revisions["tokenizer"]
        assert is_immutable_revision(model["revision"])


def test_resolve_model_revision_accepts_pinned_and_fails_clearly(monkeypatch):
    sha = "a" * 40
    assert is_immutable_revision(sha)
    for invalid in ("", "main", "A" * 40, "a" * 39, "g" * 40, sha + "\n"):
        assert not is_immutable_revision(invalid)
    assert (
        resolve_model_revision("org/model", sha, candidate_id="c", allow_network=False)
        == sha
    )
    for unresolved in (None, "", "main", "v1.0"):
        with pytest.raises(ModelRevisionError) as excinfo:
            resolve_model_revision(
                "org/model", unresolved, candidate_id="c", allow_network=False
            )
        message = str(excinfo.value)
        assert "candidate 'c'" in message
        assert "org/model" in message
        assert "huggingface.co" in message
        assert "preflight requires network access" in message
    with pytest.raises(ModelRevisionError, match="surrounding whitespace"):
        resolve_model_revision(
            "org/model", f" {sha}", candidate_id="c", allow_network=True
        )

    calls: list[tuple[str, str | None, str | None]] = []

    class FakeApi:
        response: object = SimpleNamespace(sha="b" * 40)
        error: Exception | None = None

        def model_info(self, *, repo_id, revision, token):
            calls.append((repo_id, revision, token))
            if self.error is not None:
                raise self.error
            return self.response

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    resolved = resolve_model_revision(
        "org/model", "main", candidate_id="c", allow_network=True
    )
    assert resolved == "b" * 40
    assert calls == [("org/model", "main", None)]

    FakeApi.response = SimpleNamespace(sha="not-a-commit")
    with pytest.raises(ModelRevisionError, match="no immutable commit hash"):
        resolve_model_revision("org/model", "main", candidate_id="c")

    FakeApi.response = SimpleNamespace(sha="b" * 40)
    FakeApi.error = RuntimeError("network down")
    with pytest.raises(ModelRevisionError) as excinfo:
        resolve_model_revision("org/model", "main", candidate_id="c")
    message = str(excinfo.value)
    assert "candidate 'c'" in message
    assert "preflight requires network access" in message
    assert "network down" in message


def test_source_fingerprint_covers_data_validation_and_runtime_files(tmp_path):
    required = {
        "configs/base.yaml",
        "configs/experiment/model_zoo_ensemble.yaml",
        "scripts/01_audit_data.py",
        "scripts/02_build_dataset.py",
        "scripts/09_zoo_ensemble.py",
        "src/st1/data/articles.py",
        "src/st1/data/build.py",
        "src/st1/data/identity.py",
        "src/st1/data/readers.py",
        "src/st1/data/splits.py",
        "src/st1/data/validate.py",
        "src/st1/eval/calibration.py",
        "src/st1/eval/metrics.py",
        "src/st1/eval/reporting.py",
        "src/st1/ensemble/selection.py",
        "src/st1/ensemble/voting.py",
        "src/st1/models/context.py",
        "src/st1/models/encoder.py",
        "src/st1/train/nested.py",
        "src/st1/zoo/artifacts.py",
        "src/st1/zoo/config.py",
        "src/st1/zoo/data_audit.py",
        "src/st1/zoo/paths.py",
        "src/st1/zoo/protocol.py",
        "src/st1/zoo/records.py",
        "src/st1/zoo/report.py",
        "src/st1/zoo/stages.py",
        "src/st1/zoo/trainer.py",
        "src/st1/utils/config.py",
        "src/st1/kaggle_io.py",
    }
    assert required <= set(ZOO_SOURCE_FILES)
    assert len(ZOO_SOURCE_FILES) == len(set(ZOO_SOURCE_FILES))
    for relative in ZOO_SOURCE_FILES:
        assert (ROOT / relative).is_file(), relative

    tree = tmp_path / "tree"
    for relative in ZOO_SOURCE_FILES:
        path = tree / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"content for {relative}\n", encoding="utf-8")
    baseline = zoo_source_fingerprint(tree)
    target = tree / "src" / "st1" / "data" / "validate.py"
    target.write_text(target.read_text(encoding="utf-8") + "# changed\n", encoding="utf-8")
    assert zoo_source_fingerprint(tree) != baseline


@pytest.mark.parametrize(
    "missing_import, expected_package",
    [("sentencepiece", "sentencepiece"), ("google.protobuf", "protobuf")],
)
def test_missing_package_preflight_names_candidate_and_package(
    monkeypatch, missing_import, expected_package
):
    experiment = default_experiment(T4_RUNTIME)
    training = experiment.training_config("e7_deberta_v3_base")
    assert {"sentencepiece", "protobuf"} <= set(
        required_packages_for_model("microsoft/deberta-v3-base")
    )
    assert {"sentencepiece", "protobuf"} <= set(
        required_packages_for_model("FacebookAI/xlm-roberta-base")
    )
    assert required_packages_for_model("roberta-base") == ()

    real_find_spec = config_module.importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name == missing_import:
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(config_module.importlib.util, "find_spec", fake_find_spec)
    assert missing_packages_for_training(training) == [expected_package]
    with pytest.raises(ValueError) as excinfo:
        preflight_candidate_packages("e7_deberta_v3_base", training)
    message = str(excinfo.value)
    assert "e7_deberta_v3_base" in message
    assert "microsoft/deberta-v3-base" in message
    assert expected_package in message
    assert "never silently skipped" in message


def test_default_config_preflight_fails_for_missing_sentencepiece(monkeypatch):
    real_find_spec = config_module.importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name == "sentencepiece":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(config_module.importlib.util, "find_spec", fake_find_spec)
    with pytest.raises(ValueError) as excinfo:
        load_experiment_config(
            ROOT / "configs" / "experiment" / "model_zoo_ensemble.yaml",
            runtime=T4_RUNTIME,
            candidate_subset=["e2_xlmr_para"],
            allow_network_revisions=False,
        )
    message = str(excinfo.value)
    assert "e2_xlmr_para" in message
    assert "sentencepiece" in message
    assert "never silently skipped" in message


def test_training_extras_declare_sentencepiece_and_protobuf():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    requirements = (ROOT / "requirements-train.txt").read_text(encoding="utf-8")
    for text in (pyproject, requirements):
        assert "sentencepiece>=0.1.99" in text
        assert "protobuf>=4.25" in text
    train_section = pyproject.split("train = [", 1)[1].split("]", 1)[0]
    assert "sentencepiece>=0.1.99" in train_section
    assert "protobuf>=4.25" in train_section


def test_runtime_metadata_is_recorded_but_excluded_from_deterministic_fingerprint():
    first = load_experiment_config(
        ROOT / "configs" / "experiment" / "model_zoo_ensemble.yaml",
        runtime=T4_RUNTIME,
        allow_network_revisions=False,
    )
    altered_runtime = {
        **T4_RUNTIME,
        "python_version": "9.9.9-test",
        "torch_version": "9.9.9-test",
        "cuda_version": "9.9-test",
        "transformers_version": "9.9.9-test",
    }
    second = load_experiment_config(
        ROOT / "configs" / "experiment" / "model_zoo_ensemble.yaml",
        runtime=altered_runtime,
        allow_network_revisions=False,
    )
    assert second.config_fingerprint == first.config_fingerprint
    assert second.resource_profile.name == first.resource_profile.name == "t4_16gb"
    assert second.runtime_metadata != first.runtime_metadata
    assert second.runtime_metadata["torch_version"] == "9.9.9-test"
    assert "9.9.9-test" not in json.dumps(second.config_payload, sort_keys=True)

    environment = collect_environment(
        run_id="zoo-runtime-test",
        experiment=second,
        trainer_kind="FakeTrainer",
        source_fingerprint="source-hash",
    )
    runtime = environment["runtime"]
    for field in RUNTIME_COMPATIBILITY_FIELDS:
        assert field in runtime, field
    for field in (
        "python_version",
        "torch_version",
        "cuda_version",
        "transformers_version",
        "gpu_names",
        "gpu_memory_gb_per_device",
    ):
        assert field in runtime, field


def test_runtime_compatibility_check_names_failed_condition_and_preserves_policy():
    recorded = {
        "python_version": "3.11.9",
        "torch_version": "2.5.1+cu121",
        "cuda_version": "12.1",
        "cuda": True,
        "gpu_names": ["Tesla T4"],
        "gpu_memory_gb_per_device": [15.0],
        "transformers_version": "4.46.0",
    }
    check_runtime_compatibility(recorded, dict(recorded))
    check_runtime_compatibility(
        recorded, {**recorded, "gpu_memory_gb_per_device": [15.0004]}
    )

    changed_cases = [
        ("python_version", "3.12.0"),
        ("torch_version", "2.6.0"),
        ("cuda_version", "12.4"),
        ("cuda", False),
        ("gpu_names", ["Tesla P100-PCIE-16GB"]),
        ("gpu_memory_gb_per_device", [16.0]),
        ("transformers_version", "5.0.0"),
    ]
    for field, value in changed_cases:
        with pytest.raises(RuntimeCompatibilityError) as excinfo:
            check_runtime_compatibility(recorded, {**recorded, field: value})
        message = str(excinfo.value)
        assert f"{field} changed" in message
        assert "preserved" in message
        assert "start a new run directory" in message

    missing = dict(recorded)
    missing.pop("torch_version")
    with pytest.raises(RuntimeCompatibilityError, match="missing field 'torch_version'"):
        check_runtime_compatibility(missing, recorded)
    with pytest.raises(RuntimeCompatibilityError, match="missing or malformed"):
        check_runtime_compatibility(None, recorded)
    with pytest.raises(RuntimeCompatibilityError, match="missing or malformed"):
        check_runtime_compatibility(recorded, "not-a-dict")


def _labeled_frame():
    return pd.DataFrame(
        [
            {
                "row_id": "doc_00:p0",
                "doc_id": "doc_00",
                "para_idx": 0,
                "start": 0,
                "end": 20,
                "text": "First paragraph text about health.",
                "title": "Title zero",
                "labels": ["Health"],
                "n_labels": 1,
                "source": "train",
                "split": "train",
                "is_labeled": True,
                "offset_ok": True,
                "text_sha1": "abc123",
            },
            {
                "row_id": "doc_01:p0",
                "doc_id": "doc_01",
                "para_idx": 0,
                "start": 0,
                "end": 20,
                "text": "Second paragraph text about economy.",
                "title": "Title one",
                "labels": ["Economy"],
                "n_labels": 1,
                "source": "train",
                "split": "train",
                "is_labeled": True,
                "offset_ok": True,
                "text_sha1": "def456",
            },
        ]
    )


def test_dataset_fingerprint_covers_title_text_labels_ids_and_is_deterministic():
    baseline_frame = _labeled_frame()
    baseline = dataset_fingerprint(baseline_frame)
    assert len(baseline) == 64
    assert dataset_fingerprint(_labeled_frame()) == baseline

    for column, value in (
        ("title", "Changed title"),
        ("text", "Changed paragraph text entirely."),
        ("labels", ["Economy", "Health"]),
        ("n_labels", 2),
        ("doc_id", "doc_99"),
        ("row_id", "doc_99:p0"),
        ("para_idx", 3),
        ("start", 5),
        ("end", 25),
        ("split", "dev"),
        ("source", "other"),
    ):
        changed = _labeled_frame()
        changed = changed.astype({column: object})
        changed.at[0, column] = value
        assert dataset_fingerprint(changed) != baseline, column

    # Row order is part of the id-level dataset fingerprint.
    reordered = baseline_frame.iloc[::-1].reset_index(drop=True)
    assert dataset_fingerprint(reordered) != baseline
