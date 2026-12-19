"""Safe path handling for writable Model Zoo outputs.

The Kaggle notebook, the experiment CLI and local tooling must never write into
the read-only ``/kaggle/input`` mount or escape the writable working tree through
absolute paths, ``..`` segments or symlinks.  This module centralises the
policy so it can be unit-tested without a Kaggle runtime.
"""

from __future__ import annotations

import os
from pathlib import Path

KAGGLE_WORKING = Path("/kaggle/working")
KAGGLE_INPUT = Path("/kaggle/input")


def running_on_kaggle() -> bool:
    """Return True when the process appears to run inside a Kaggle kernel."""
    if Path("/kaggle/working").is_dir():
        return True
    if Path("/kaggle/input").is_dir():
        return True
    return bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE"))


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _looks_like_kaggle_input(path: Path) -> bool:
    text = path.as_posix()
    return text == "/kaggle/input" or text.startswith("/kaggle/input/")


def ensure_writable_output(
    path: str | Path,
    *,
    label: str = "output path",
    on_kaggle: bool | None = None,
    kaggle_working: str | Path | None = None,
    kaggle_input: str | Path | None = None,
    must_be_dir: bool = True,
) -> Path:
    """Validate and resolve a writable output directory path.

    Policy
    ------
    * Empty paths and paths containing ``..`` segments are rejected before
      resolution.
    * ``/kaggle/input`` is always read-only and rejected.
    * On Kaggle every writable output must resolve inside ``/kaggle/working``;
      symlinks that escape the working tree are rejected because ``resolve()``
      follows them and the resolved target is checked.
    * Locally, absolute and relative paths are both supported (relative paths
      resolve against the current working directory).  The filesystem root and
      existing non-directory targets are rejected.  This is the explicit local
      safe policy that keeps ordinary local workflows (for example runs under
      the repository or a temporary directory) working.
    """
    if path is None or not str(path).strip():
        raise ValueError(f"{label} must not be empty")
    raw = Path(str(path)).expanduser()
    if ".." in raw.parts:
        raise ValueError(f"{label} must not contain '..' path segments: {raw}")

    if kaggle_input is None:
        kaggle_input_path = KAGGLE_INPUT
    else:
        kaggle_input_path = Path(kaggle_input).expanduser()
    if _looks_like_kaggle_input(raw) or _looks_like_kaggle_input(raw.resolve(strict=False)):
        raise ValueError(f"{label} must not point into the read-only /kaggle/input tree: {raw}")

    resolved = raw.resolve(strict=False)
    input_resolved = kaggle_input_path.resolve(strict=False)
    if _is_relative_to(resolved, input_resolved) or _looks_like_kaggle_input(resolved):
        raise ValueError(f"{label} must not point into the read-only /kaggle/input tree: {raw}")

    if on_kaggle is None:
        on_kaggle = running_on_kaggle()
    if on_kaggle:
        working = (
            KAGGLE_WORKING if kaggle_working is None else Path(kaggle_working).expanduser()
        ).resolve(strict=False)
        if not _is_relative_to(resolved, working):
            raise ValueError(
                f"{label} must stay inside the writable Kaggle working directory "
                f"{working}: {raw} resolved to {resolved}"
            )
    else:
        if resolved == Path(resolved.anchor):
            raise ValueError(f"{label} must not be a filesystem root: {raw}")
        if resolved == Path.home().resolve(strict=False):
            raise ValueError(f"{label} must not be the home directory itself: {raw}")

    if resolved.exists() and not resolved.is_dir() and must_be_dir:
        raise ValueError(f"{label} exists and is not a directory: {resolved}")
    return resolved


def validate_run_tag(tag: str | None) -> str | None:
    """Validate an optional run-directory tag (used as ``zoo-<tag>``)."""
    if tag is None:
        return None
    value = str(tag)
    if not value.strip():
        raise ValueError("run tag must not be empty")
    if value in {".", ".."} or any(sep in value for sep in ("/", "\\", "..")):
        raise ValueError(f"run tag contains unsafe path characters: {tag!r}")
    if any(char in value for char in (":", "\0")):
        raise ValueError(f"run tag contains unsafe characters: {tag!r}")
    return value


__all__ = [
    "KAGGLE_INPUT",
    "KAGGLE_WORKING",
    "ensure_writable_output",
    "running_on_kaggle",
    "validate_run_tag",
]
