"""Packaging a prediction file into the Codabench zip format."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path


def make_submission_zip(
    prediction_path: str | Path,
    zip_path: str | Path,
    *,
    arcname: str | None = None,
) -> Path:
    """Zip with the prediction file at the ROOT (no enclosing folder)."""
    prediction_path = Path(prediction_path)
    zip_path = Path(zip_path)
    if not prediction_path.exists():
        raise FileNotFoundError(prediction_path)

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(prediction_path, arcname=arcname or prediction_path.name)

    check_submission_zip(zip_path)
    return zip_path


def check_submission_zip(zip_path: str | Path) -> dict:
    zip_path = Path(zip_path)
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        raise ValueError("Zip is missing or empty")

    with zipfile.ZipFile(zip_path) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        if len(names) != 1:
            raise ValueError(f"Expected exactly one file in the zip, found {names}")
        name = names[0]
        if "/" in name or "\\" in name:
            raise ValueError(f"The prediction file must be at the zip root, found {name!r}")
        if archive.getinfo(name).file_size == 0:
            raise ValueError("The prediction file inside the zip is empty")

    return {"zip": str(zip_path), "file": name, "size_bytes": zip_path.stat().st_size}


def verify_submission_zip(
    zip_path: str | Path,
    *,
    expected_name: str,
    expected_bytes: bytes | None = None,
) -> dict:
    """Assert the ZIP holds exactly one member with the expected name/bytes."""
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        if names != [expected_name]:
            raise ValueError(
                f"Expected exactly one member named {expected_name!r}, found {names}"
            )
        payload = archive.read(expected_name)
    if expected_bytes is not None and payload != expected_bytes:
        raise ValueError(
            "Packaged predictions differ from the validated TSV bytes"
        )
    return {
        "file": expected_name,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }
