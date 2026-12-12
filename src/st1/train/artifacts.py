"""Atomic, checksummed artifact helpers for nested runs.

Every JSON or parquet artifact is written through a temporary file and moved
into place with ``os.replace`` so an interrupted run never leaves a partially
written file that later looks complete.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path

import pandas as pd


class ArtifactMismatchError(RuntimeError):
    """Raised when a resumed run finds a changed input or corrupt artifact."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def sha256_json(payload) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_text(canonical)


def sha256_path(path: str | Path) -> str:
    """Hash a file, or a directory as a deterministic tree of file hashes."""
    path = Path(path)
    if path.is_file():
        return sha256_file(path)
    if path.is_dir():
        digest = hashlib.sha256()
        for child in sorted(path.rglob("*")):
            if child.is_file():
                # POSIX-normalised labels keep the digest identical when the
                # same directory is copied between Windows and Linux.
                digest.update(child.relative_to(path).as_posix().encode("utf-8"))
                digest.update(b"\0")
                digest.update(bytes.fromhex(sha256_file(child)))
        return digest.hexdigest()
    return sha256_text(str(path))


def sha256_files(
    paths: Sequence[str | Path],
    *,
    root: str | Path | None = None,
) -> str:
    """Deterministic fingerprint of a set of source/config files.

    The fingerprint includes each file's path label and content hash. It never
    consults Git, so it also works in an unversioned workspace. ``root`` is used
    to derive stable relative labels; files outside ``root`` fall back to their
    basename. Missing/unreadable files fail closed instead of being skipped.
    """
    root_path = Path(root).resolve() if root is not None else None
    entries: list[dict[str, str]] = []
    for raw_path in sorted(Path(path) for path in paths):
        resolved = raw_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        if root_path is not None:
            try:
                label = str(resolved.relative_to(root_path)).replace("\\", "/")
            except ValueError:
                label = resolved.name
        else:
            label = resolved.name
        entries.append({"path": label, "sha256": sha256_file(resolved)})
    return sha256_json(entries)


def _replace_atomic(temp: Path, final: Path) -> Path:
    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temp, final)
    return final


def write_json_atomic(path: str | Path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return _replace_atomic(temp, path)


def write_text_atomic(path: str | Path, text: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    return _replace_atomic(temp, path)


def write_parquet_atomic(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    df.to_parquet(temp, index=False)
    return _replace_atomic(temp, path)


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_manifest(*, schema_version: str, **fields) -> dict:
    manifest = {"schema_version": schema_version}
    manifest.update(fields)
    return manifest


def verify_artifact_hashes(manifest: dict, root: str | Path) -> None:
    """Verify every ``{path, sha256}`` entry recorded in a manifest."""
    root = Path(root)
    for entry in manifest.get("artifacts", []):
        relative = entry.get("path")
        expected = entry.get("sha256")
        if relative is None or expected is None:
            raise ArtifactMismatchError("manifest artifact entry is missing path or sha256")
        path = root / relative
        if not path.exists():
            raise ArtifactMismatchError(f"artifact is missing: {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise ArtifactMismatchError(
                f"artifact hash mismatch for {relative}: expected {expected}, got {actual}"
            )
