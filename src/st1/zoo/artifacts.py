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

_PACKAGE_NAMES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "pyarrow",
    "PyYAML",
    "torch",
    "transformers",
    "sentencepiece",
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
    excluded = {"checksums.sha256", "artifacts.zip", "packaging.json", *(exclude or set())}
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
    excluded = {"manifest.json", "checksums.sha256", "artifacts.zip", "packaging.json"}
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
    checksum_path = run_dir / "checksums.sha256"
    if checksum_path.is_file():
        lines = [
            line.strip()
            for line in checksum_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for line in lines:
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ArtifactMismatchError(f"malformed checksums line: {line!r}")
            digest, relative = parts[0], parts[1].strip()
            path = run_dir / relative
            if not path.is_file():
                raise ArtifactMismatchError(f"checksummed artifact is missing: {relative}")
            if sha256_file(path) != digest:
                raise ArtifactMismatchError(f"checksum mismatch for {relative}")
    return manifest


def free_run_dir(run_dir: str | Path) -> None:
    """Remove an incomplete fold directory before regenerating it."""
    path = Path(run_dir)
    if path.exists():
        shutil.rmtree(path)


__all__ = [
    "ENVIRONMENT_SCHEMA_VERSION",
    "MANIFEST_SCHEMA_VERSION",
    "STATE_SCHEMA_VERSION",
    "build_manifest",
    "collect_environment",
    "create_unique_run_dir",
    "free_run_dir",
    "full_git_sha",
    "package_artifacts",
    "package_versions",
    "utc_now",
    "verify_run_manifest",
    "write_checksums",
]
