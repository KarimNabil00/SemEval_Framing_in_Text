"""Run identity, environment capture, manifests, checksums and ZIP packaging."""

from __future__ import annotations

import datetime as _dt
import importlib.metadata as metadata
import os
import platform
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import Any

from st1.constants import LABELS
from st1.train.artifacts import (
    ArtifactMismatchError,
    load_json,
    make_manifest,
    sha256_file,
    write_text_atomic,
)
from st1.utils.config import git_sha
from st1.zoo.config import ZooExperiment, detect_runtime

MANIFEST_SCHEMA_VERSION = "st1.zoo.manifest.v1"
STATE_SCHEMA_VERSION = "st1.zoo.state.v1"
ENVIRONMENT_SCHEMA_VERSION = "st1.zoo.environment.v1"

_REQUIRED_PACKAGED_ZIP_MEMBERS = (
    "manifest.json",
    "checksums.sha256",
    "run_summary.json",
    "report.md",
    "experiment_config.json",
    "environment.json",
    "model_results.csv",
    "per_label_metrics.csv",
    "ensemble_results.csv",
    "fold_metrics.json",
    "ensemble_oof.parquet",
    "outer/outer_00/decision.json",
)

_PACKAGE_NAMES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "pyarrow",
    "PyYAML",
    "torch",
    "transformers",
    "sentencepiece",
    "protobuf",
    "tokenizers",
    "huggingface-hub",
)


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def full_git_sha() -> str:
    value = git_sha(short=False)
    return str(value)


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in _PACKAGE_NAMES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def collect_environment(
    *,
    run_id: str,
    experiment: ZooExperiment,
    trainer_kind: str,
    source_fingerprint: str,
) -> dict:
    runtime = detect_runtime()
    model_info = []
    for candidate in experiment.candidates:
        training = experiment.training_config(candidate.name)
        model_info.append(
            {
                "candidate": candidate.name,
                "model_id": training["model_id"],
                "tokenizer_id": training["tokenizer_id"],
                "revision": training["revision"],
                "tokenizer_revision": training["tokenizer_revision"],
                "input_format": training["input_format"],
                "max_length": training["max_length"],
                "mixed_precision": training["mixed_precision"],
                "gradient_checkpointing": training["gradient_checkpointing"],
                "dataloader_num_workers": training["dataloader_num_workers"],
            }
        )
    return {
        "schema_version": ENVIRONMENT_SCHEMA_VERSION,
        "run_id": run_id,
        "created_at_utc": utc_now(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "git_sha": full_git_sha(),
        "source_fingerprint": source_fingerprint,
        "config_fingerprint": experiment.config_fingerprint,
        "seed": experiment.config_payload["seed"],
        "seeds": list(experiment.nested_settings.seeds),
        "label_order": list(LABELS),
        "packages": package_versions(),
        "runtime": runtime,
        "resource_profile": {
            "name": experiment.resource_profile.name,
            "runtime": experiment.resource_profile.runtime,
        },
        "models": model_info,
        "trainer_kind": trainer_kind,
        "environment_notes": [
            "No credentials or tokens are recorded here.",
            "Bit-identical transformer weights are not guaranteed across hardware or libraries.",
        ],
    }


class RuntimeCompatibilityError(ArtifactMismatchError):
    """Raised when a resumed run would mix incompatible runtime environments."""


RUNTIME_COMPATIBILITY_FIELDS: tuple[str, ...] = (
    "python_version",
    "torch_version",
    "cuda_version",
    "cuda",
    "gpu_names",
    "gpu_memory_gb_per_device",
    "transformers_version",
)


def _runtime_comparison_value(field: str, value: Any) -> Any:
    if field == "gpu_names":
        return [str(item) for item in (value or [])]
    if field == "gpu_memory_gb_per_device":
        return [round(float(item), 3) for item in (value or [])]
    if field == "cuda":
        return bool(value)
    return value


def check_runtime_compatibility(recorded: Any, current: Any) -> None:
    """Fail explicitly when a resume would mix incompatible runtime metadata.

    Existing artifacts are never deleted here.  The message names the first
    failed condition and both values so the operator can either reproduce the
    original environment or start a new run directory deliberately.
    """
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        raise RuntimeCompatibilityError(
            "runtime compatibility check failed: environment.json runtime metadata "
            "is missing or malformed; existing artifacts are preserved"
        )
    for field in RUNTIME_COMPATIBILITY_FIELDS:
        if field not in recorded:
            raise RuntimeCompatibilityError(
                "runtime compatibility check failed: recorded runtime metadata is "
                f"missing field {field!r}; existing artifacts are preserved. Resume "
                "requires matching runtime provenance or a new run directory."
            )
        if field not in current:
            raise RuntimeCompatibilityError(
                "runtime compatibility check failed: current runtime metadata is "
                f"missing field {field!r}; existing artifacts are preserved."
            )
        left = _runtime_comparison_value(field, recorded.get(field))
        right = _runtime_comparison_value(field, current.get(field))
        if left != right:
            raise RuntimeCompatibilityError(
                "runtime compatibility check failed: "
                f"{field} changed (run={left!r}, current={right!r}). Existing run "
                "artifacts are preserved; resume with the original environment or "
                "start a new run directory. Runtime changes are never allowed to "
                "silently create a fresh run or reuse incompatible artifacts."
            )


def create_unique_run_dir(out_root: str | Path, *, run_id: str | None = None) -> Path:
    """Create a fresh, non-overwriting run directory."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    if run_id is not None:
        candidate_id = str(run_id).strip()
        if not candidate_id or any(sep in candidate_id for sep in ("/", "\\", "..")):
            raise ValueError(f"invalid run_id: {run_id!r}")
        run_dir = out_root / candidate_id
        if run_dir.exists():
            raise FileExistsError(
                f"run directory already exists and is never overwritten: {run_dir}"
            )
        run_dir.mkdir(parents=True, exist_ok=False)
        return run_dir
    for _ in range(20):
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
        candidate = out_root / f"zoo-{stamp}-{uuid.uuid4().hex[:8]}"
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            continue
    raise RuntimeError("could not allocate a unique run directory")


def write_checksums(run_dir: str | Path, *, exclude: set[str] | None = None) -> Path:
    run_dir = Path(run_dir)
    excluded = {"checksums.sha256", *(exclude or set())}
    lines = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(run_dir).as_posix()
        if relative in excluded or relative.endswith(".tmp") or "/__pycache__/" in relative:
            continue
        lines.append(f"{sha256_file(path)}  {relative}")
    return write_text_atomic(run_dir / "checksums.sha256", "\n".join(lines) + "\n")


def package_artifacts(run_dir: str | Path, zip_path: str | Path | None = None) -> dict:
    """Create a deterministic ZIP containing artifacts, manifest and checksums."""
    run_dir = Path(run_dir)
    zip_path = Path(zip_path) if zip_path is not None else run_dir / "artifacts.zip"
    excluded_names = {"artifacts.zip", "packaging.json"}
    entries: list[tuple[Path, str]] = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(run_dir).as_posix()
        if relative in excluded_names or relative.endswith(".tmp"):
            continue
        if "__pycache__" in Path(relative).parts:
            continue
        entries.append((path, relative))
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    temp = zip_path.with_name(zip_path.name + ".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, relative in entries:
            archive.write(path, arcname=relative)
    os.replace(temp, zip_path)
    return {
        "zip_path": str(zip_path),
        "zip_name": zip_path.name,
        "sha256": sha256_file(zip_path),
        "n_files": len(entries),
        "entries": [relative for _, relative in entries],
    }


def build_manifest(
    run_dir: str | Path,
    *,
    run_id: str,
    experiment: ZooExperiment,
    source_fingerprint: str,
    dataset: dict,
    status: str,
    extra: dict | None = None,
) -> dict:
    run_dir = Path(run_dir)
    excluded = {"manifest.json", "checksums.sha256"}
    artifacts = []
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(run_dir).as_posix()
        if relative in excluded or relative.endswith(".tmp"):
            continue
        if "__pycache__" in Path(relative).parts:
            continue
        artifacts.append({"path": relative, "sha256": sha256_file(path)})
    manifest = make_manifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        run_id=run_id,
        created_at_utc=utc_now(),
        git_sha=full_git_sha(),
        config_fingerprint=experiment.config_fingerprint,
        source_fingerprint=source_fingerprint,
        python_version=platform.python_version(),
        packages=package_versions(),
        seed=experiment.config_payload["seed"],
        seeds=list(experiment.nested_settings.seeds),
        dataset=dict(dataset),
        candidates=[candidate.name for candidate in experiment.candidates],
        resource_profile=experiment.resource_profile.name,
        artifacts=artifacts,
        status=status,
        official_leaderboard_objective="UNVERIFIED",
    )
    if extra:
        manifest.update(extra)
    return manifest


def verify_run_manifest(run_dir: str | Path) -> dict:
    from st1.train.artifacts import verify_artifact_hashes

    run_dir = Path(run_dir)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ArtifactMismatchError(f"manifest not found: {manifest_path}")
    manifest = load_json(manifest_path)
    verify_artifact_hashes(manifest, run_dir)
    listed = {
        str(item.get("path"))
        for item in (manifest.get("artifacts") or [])
        if isinstance(item, dict)
    }
    checksum_path = run_dir / "checksums.sha256"
    if not checksum_path.is_file():
        if manifest.get("status") != "dry_run":
            raise ArtifactMismatchError(
                f"checksums.sha256 is missing from run directory: {run_dir}"
            )
    else:
        lines = [
            line.strip()
            for line in checksum_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        checksummed: set[str] = set()
        for line in lines:
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ArtifactMismatchError(f"malformed checksums line: {line!r}")
            digest, relative = parts[0], parts[1].strip()
            if relative in checksummed:
                raise ArtifactMismatchError(f"duplicate checksum entry: {relative}")
            checksummed.add(relative)
            path = run_dir / relative
            if not path.is_file():
                raise ArtifactMismatchError(f"checksummed artifact is missing: {relative}")
            if sha256_file(path) != digest:
                raise ArtifactMismatchError(f"checksum mismatch for {relative}")
        expected_checksummed = listed | {"manifest.json"}
        if checksummed != expected_checksummed:
            missing = sorted(expected_checksummed - checksummed)
            unexpected = sorted(checksummed - expected_checksummed)
            raise ArtifactMismatchError(
                "checksums.sha256 does not match manifest artifact list: "
                f"missing={missing}, unexpected={unexpected}"
            )

    # Only manifest.json and checksums.sha256 are structural files outside the
    # artifact list.  packaging.json and artifacts.zip must be listed in the
    # final manifest (and their hashes verified) once packaging has completed.
    # Any other file on disk, including stale ``.tmp`` files or caches, is
    # unlisted and rejected rather than silently ignored.
    generated = {"manifest.json", "checksums.sha256"}
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(run_dir).as_posix()
        if relative in generated or relative in listed:
            continue
        raise ArtifactMismatchError(
            f"unexpected file is not listed in manifest.json: {relative}"
        )
    return manifest


def _load_final_json(run_dir: Path, name: str) -> dict[str, Any]:
    path = run_dir / name
    if not path.is_file():
        raise ArtifactMismatchError(f"final package is missing {name}")
    try:
        payload = load_json(path)
    except (OSError, ValueError) as exc:
        raise ArtifactMismatchError(f"final package {name} is unreadable: {exc}") from exc
    if not isinstance(payload, dict):
        raise ArtifactMismatchError(
            f"final package {name} must contain a JSON object, got {type(payload).__name__}"
        )
    return payload


def verify_final_packaging(run_dir: str | Path, manifest: dict[str, Any]) -> None:
    """Verify the final packaging chain after manifest/checksum writes finish.

    ``verify_run_manifest`` first validates artifact hashes and the checksum
    record.  This second pass cross-checks ``packaging.json``, ``run_summary.json``,
    ``state.json``, the final manifest, and the archive's external digest and
    required members without modifying or self-referencing the archive.
    """
    run_dir = Path(run_dir)
    packaging = _load_final_json(run_dir, "packaging.json")
    summary = _load_final_json(run_dir, "run_summary.json")
    state = _load_final_json(run_dir, "state.json")

    status = packaging.get("status")
    if status != "PACKAGED":
        raise ArtifactMismatchError(
            f"final package packaging.json status must be 'PACKAGED', got {status!r}"
        )
    zip_name = packaging.get("zip_name")
    if zip_name != "artifacts.zip":
        raise ArtifactMismatchError(
            f"final package packaging.json zip_name must be 'artifacts.zip', got {zip_name!r}"
        )
    zip_sha256 = packaging.get("zip_sha256")
    if not isinstance(zip_sha256, str) or not zip_sha256:
        raise ArtifactMismatchError(
            "final package packaging.json zip_sha256 must be a non-empty string"
        )

    if summary.get("status") != manifest.get("status"):
        raise ArtifactMismatchError(
            "final package status mismatch: run_summary.json has "
            f"{summary.get('status')!r}, manifest.json has {manifest.get('status')!r}"
        )
    if summary.get("packaging_status") != status:
        raise ArtifactMismatchError(
            "final package run_summary.json packaging_status does not match "
            f"packaging.json ({summary.get('packaging_status')!r} != {status!r})"
        )
    if summary.get("packaging") != packaging:
        raise ArtifactMismatchError(
            "final package run_summary.json packaging record does not match packaging.json"
        )
    if manifest.get("packaging_status") != status:
        raise ArtifactMismatchError(
            "final package manifest.json packaging_status does not match "
            f"packaging.json ({manifest.get('packaging_status')!r} != {status!r})"
        )
    if manifest.get("packaging") != packaging:
        raise ArtifactMismatchError(
            "final package manifest.json packaging record does not match packaging.json"
        )
    if state.get("packaging_status") != status:
        raise ArtifactMismatchError(
            "final package state.json packaging_status does not match "
            f"packaging.json ({state.get('packaging_status')!r} != {status!r})"
        )
    if state.get("artifacts_zip_sha256") != zip_sha256:
        raise ArtifactMismatchError(
            "final package state.json artifacts_zip_sha256 does not match packaging.json"
        )

    zip_path = run_dir / zip_name
    if not zip_path.is_file():
        raise ArtifactMismatchError(f"final package ZIP is missing: {zip_path}")
    actual_sha256 = sha256_file(zip_path)
    if actual_sha256 != zip_sha256:
        raise ArtifactMismatchError(
            "final package artifacts.zip SHA-256 mismatch: packaging.json has "
            f"{zip_sha256}, actual ZIP is {actual_sha256}"
        )
    try:
        with zipfile.ZipFile(zip_path) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ArtifactMismatchError(
                    f"final package artifacts.zip has a corrupt member: {bad_member}"
                )
            member_names = archive.namelist()
    except (OSError, zipfile.BadZipFile) as exc:
        raise ArtifactMismatchError(
            f"final package artifacts.zip is unreadable: {exc}"
        ) from exc
    if len(member_names) != len(set(member_names)):
        raise ArtifactMismatchError(
            "final package artifacts.zip contains duplicate member names"
        )
    n_files = packaging.get("n_files")
    if isinstance(n_files, bool) or not isinstance(n_files, int):
        raise ArtifactMismatchError(
            f"final package packaging.json n_files must be an integer, got {n_files!r}"
        )
    if n_files != len(member_names):
        raise ArtifactMismatchError(
            f"final package packaging.json n_files={n_files} does not match "
            f"artifacts.zip member count {len(member_names)}"
        )
    missing_members = sorted(
        set(_REQUIRED_PACKAGED_ZIP_MEMBERS) - set(member_names)
    )
    if missing_members:
        raise ArtifactMismatchError(
            f"final package artifacts.zip is missing required member(s): {missing_members}"
        )


def free_run_dir(run_dir: str | Path) -> None:
    """Remove an incomplete fold directory before regenerating it."""
    path = Path(run_dir)
    if path.exists():
        shutil.rmtree(path)


__all__ = [
    "ENVIRONMENT_SCHEMA_VERSION",
    "MANIFEST_SCHEMA_VERSION",
    "RUNTIME_COMPATIBILITY_FIELDS",
    "RuntimeCompatibilityError",
    "STATE_SCHEMA_VERSION",
    "build_manifest",
    "check_runtime_compatibility",
    "collect_environment",
    "create_unique_run_dir",
    "free_run_dir",
    "full_git_sha",
    "package_artifacts",
    "package_versions",
    "utc_now",
    "verify_final_packaging",
    "verify_run_manifest",
    "write_checksums",
]
