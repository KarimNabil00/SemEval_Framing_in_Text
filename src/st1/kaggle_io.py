"""Discovery and staging helpers for the Kaggle submission notebook.

The notebook must not clone a remote branch: the Phase 1.2 implementation can be
uncommitted, so the only trustworthy source is an explicit snapshot supplied as
a Kaggle Dataset (a directory or a ZIP). This module discovers candidate
snapshots and data releases under ``/kaggle/input``, validates the expected
Phase 1.2 files, and copies the chosen snapshot into a writable work directory.

Nothing here downloads code, data or models, and nothing writes to the mounted
input tree. All functions are pure path/filesystem operations so they can be
exercised by the synthetic smoke test.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

TRAIN_ANNOTATIONS = "subtask-1-annotations-with-paragraphs.txt"
PARTICIPANT_FILE = "subtask-1-participant.txt"
RAW_DIR = "raw-documents"

# Files that must exist for a snapshot to be usable by the notebook. This is
# the union of the CLI entry points and every file in
# ``st1.train.nested.NESTED_SOURCE_FILES``; the fingerprint fails closed on a
# missing file, so a snapshot missing any of them must be rejected up front.
REQUIRED_REPO_FILES: tuple[str, ...] = (
    "README.md",
    "pyproject.toml",
    "configs/base.yaml",
    "configs/labels.txt",
    "scripts/_bootstrap.py",
    "scripts/01_audit_data.py",
    "scripts/02_build_dataset.py",
    "scripts/04_predict.py",
    "scripts/06_make_submission.py",
    "scripts/08_nested_eval.py",
    "src/st1/__init__.py",
    "src/st1/constants.py",
    "src/st1/kaggle_io.py",
    "src/st1/redact.py",
    "src/st1/data/__init__.py",
    "src/st1/data/articles.py",
    "src/st1/data/build.py",
    "src/st1/data/identity.py",
    "src/st1/data/readers.py",
    "src/st1/data/splits.py",
    "src/st1/data/validate.py",
    "src/st1/eval/__init__.py",
    "src/st1/eval/calibration.py",
    "src/st1/eval/metrics.py",
    "src/st1/eval/official.py",
    "src/st1/eval/reporting.py",
    "src/st1/infer/__init__.py",
    "src/st1/infer/predict.py",
    "src/st1/models/__init__.py",
    "src/st1/models/context.py",
    "src/st1/models/encoder.py",
    "src/st1/models/linear.py",
    "src/st1/submit/__init__.py",
    "src/st1/submit/package.py",
    "src/st1/submit/writer.py",
    "src/st1/train/__init__.py",
    "src/st1/train/artifacts.py",
    "src/st1/train/loop.py",
    "src/st1/train/nested.py",
    "src/st1/train/thresholds.py",
    "src/st1/utils/__init__.py",
    "src/st1/utils/config.py",
    "src/st1/utils/logging.py",
    "src/st1/utils/seed.py",
)

# Symbols introduced by the Phase 1.2 fixes. Their absence means the snapshot
# predates the hardened pipeline (for example the older public ``main``), which
# must not be silently used as a replacement.
PHASE12_MARKERS: dict[str, tuple[str, ...]] = {
    "src/st1/kaggle_io.py": (
        "def discover_repo_dirs",
        "def stage_source",
        "def tree_sha256",
    ),
    "src/st1/infer/predict.py": (
        "def inference_config_sha256",
        "def resolve_model_artifact",
        "def verify_inference_metadata",
    ),
    "src/st1/train/nested.py": (
        "def _candidate_consistent_epochs",
        "def _publish_staged",
        "def _invalidate_final_artifacts",
    ),
    "scripts/04_predict.py": ("def _publish_outputs",),
    "scripts/06_make_submission.py": ("def _publish_outputs",),
}

_WALK_SKIP = {
    ".git",
    "__pycache__",
    ".ipynb_checkpoints",
    "node_modules",
}
# Directories that are never part of a repository source snapshot. They are
# only skipped at the snapshot root so that a legitimate package such as
# ``src/st1/data`` is always copied.
_STAGE_SKIP = _WALK_SKIP | {
    "data",
    "runs",
    "results",
    "submissions",
}
_DEPTH_LIMIT = 5


def _walk_dirs(search_root: Path, *, max_depth: int = _DEPTH_LIMIT):
    """Yield directories under ``search_root`` with a bounded depth."""
    search_root = Path(search_root)
    if not search_root.is_dir():
        return
    base_depth = len(search_root.parts)
    for dirpath, dirnames, _ in os.walk(search_root):
        path = Path(dirpath)
        depth = len(path.parts) - base_depth
        dirnames[:] = [
            name
            for name in dirnames
            if name not in _WALK_SKIP and not name.startswith(".")
        ]
        if depth >= max_depth:
            dirnames[:] = []
            continue
        yield path


def repo_root_errors(root: str | Path) -> list[str]:
    """Return a list of reasons why ``root`` is not a supported snapshot."""
    root = Path(root)
    if not root.is_dir():
        return [f"not a directory: {root}"]
    errors: list[str] = []
    missing = [rel for rel in REQUIRED_REPO_FILES if not (root / rel).is_file()]
    if missing:
        errors.append("missing required files: " + ", ".join(missing))
    for relative, markers in PHASE12_MARKERS.items():
        path = root / relative
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        absent = [marker for marker in markers if marker not in text]
        if absent:
            errors.append(f"{relative} lacks Phase 1.2 markers: {absent}")
    return errors


def require_repo_root(root: str | Path) -> Path:
    """Raise a descriptive error unless ``root`` is a supported snapshot."""
    errors = repo_root_errors(root)
    if errors:
        raise ValueError(
            "not a supported Phase 1.2 source snapshot:\n - " + "\n - ".join(errors)
        )
    return Path(root)


def discover_repo_dirs(search_root: str | Path) -> list[Path]:
    """Find complete repository snapshots stored as plain directories."""
    hits = []
    for path in _walk_dirs(Path(search_root)):
        if all((path / rel).is_file() for rel in REQUIRED_REPO_FILES):
            hits.append(path.resolve())
    return sorted(set(hits))


def _zip_names(zip_path: Path) -> set[str]:
    with zipfile.ZipFile(zip_path) as archive:
        return {
            name.replace("\\", "/")
            for name in archive.namelist()
            if not name.endswith("/")
        }


def zip_repo_prefix(zip_path: str | Path) -> str | None:
    """Return the single top-level prefix of a repo ZIP, or ``None``.

    A ZIP may contain the repository at its root (``prefix == ""``) or under one
    enclosing folder. Multiple valid prefixes are ambiguous and rejected.
    """
    names = _zip_names(Path(zip_path))
    prefixes: set[str] = set()
    for name in names:
        for relative in REQUIRED_REPO_FILES:
            if name == relative:
                prefixes.add("")
            elif name.endswith("/" + relative):
                prefixes.add(name[: -(len(relative) + 1)])
    valid = []
    for prefix in prefixes:
        if all(
            ((prefix + "/" + relative) if prefix else relative) in names
            for relative in REQUIRED_REPO_FILES
        ):
            valid.append(prefix)
    return valid[0] if len(valid) == 1 else None


def discover_repo_zips(search_root: str | Path) -> list[Path]:
    """Find ZIP snapshots that contain one complete repository root."""
    hits = []
    for path in _walk_dirs(Path(search_root)):
        try:
            children = list(path.glob("*.zip"))
        except OSError:
            continue
        for child in children:
            try:
                if zip_repo_prefix(child) is not None:
                    hits.append(child.resolve())
            except (OSError, zipfile.BadZipFile):
                continue
    return sorted(set(hits))


def safe_extract_repo_zip(
    zip_path: str | Path, destination: str | Path, *, prefix: str | None = None
) -> Path:
    """Extract one repository snapshot, rejecting path-traversal entries."""
    zip_path = Path(zip_path)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    prefix = zip_repo_prefix(zip_path) if prefix is None else prefix
    if prefix is None:
        raise ValueError(f"ZIP does not contain one complete repository root: {zip_path}")
    root = destination
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            if info.is_dir():
                continue
            if prefix:
                if not name.startswith(prefix + "/"):
                    continue
                relative = name[len(prefix) + 1 :]
            else:
                relative = name
            if not relative:
                continue
            parts = relative.split("/")
            if any(part in _WALK_SKIP for part in parts):
                continue
            if parts[0] in _STAGE_SKIP:
                continue
            target = (destination / relative).resolve()
            if destination.resolve() not in target.parents:
                raise ValueError(f"ZIP entry escapes destination: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, target.open("wb") as handle:
                shutil.copyfileobj(source, handle)
    return root


def _copy_ignore(root: Path):
    """Ignore VCS/cache dirs everywhere and bulky output dirs at the root only."""

    def ignore(src_dir: str, names: list[str]) -> set[str]:
        here = Path(src_dir).resolve()
        ignored = {name for name in names if name in _WALK_SKIP}
        if here == root.resolve():
            ignored |= {name for name in names if name in _STAGE_SKIP}
        return ignored

    return ignore


def stage_source(source: str | Path, destination: str | Path) -> Path:
    """Copy a directory snapshot or extract a ZIP into a writable destination."""
    source = Path(source)
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"staging destination is not empty: {destination}")
    if source.is_dir():
        shutil.copytree(source, destination, ignore=_copy_ignore(source))
        return require_repo_root(destination)
    if source.is_file() and source.suffix.lower() == ".zip":
        safe_extract_repo_zip(source, destination)
        return require_repo_root(destination)
    raise FileNotFoundError(f"source snapshot is neither a directory nor a ZIP: {source}")


def discover_train_releases(search_root: str | Path) -> list[Path]:
    """Find ``<release>/EN`` folders with the authoritative training annotations."""
    hits = []
    for path in _walk_dirs(Path(search_root)):
        en = path / "EN"
        if (en / TRAIN_ANNOTATIONS).is_file() and (en / RAW_DIR).is_dir():
            hits.append(path.resolve())
    return sorted(set(hits))


def discover_participant_releases(search_root: str | Path) -> list[Path]:
    """Find ``<release>/EN`` folders with a participant file and raw documents."""
    hits = []
    for path in _walk_dirs(Path(search_root)):
        if (path / PARTICIPANT_FILE).is_file() and (path / RAW_DIR).is_dir():
            hits.append(path.resolve())
        en = path / "EN"
        if (en / PARTICIPANT_FILE).is_file() and (en / RAW_DIR).is_dir():
            hits.append(en.resolve())
    return sorted(set(hits))


def participant_paths(participant_dir: str | Path) -> tuple[Path, Path]:
    """Return ``(participant_file, raw_dir)`` after checking both exist."""
    participant_dir = Path(participant_dir)
    participant = participant_dir / PARTICIPANT_FILE
    raw_dir = participant_dir / RAW_DIR
    if not participant.is_file():
        raise FileNotFoundError(f"missing participant file: {participant}")
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"missing raw-documents directory: {raw_dir}")
    return participant, raw_dir


def participant_summary(participant_dir: str | Path) -> dict:
    """Validate a participant file against its raw documents.

    Offsets are parsed as integers and must be non-negative and ordered. Every
    referenced document must exist. This is a structural pre-check; the
    authoritative offset slicing is still done by ``st1.data.build``.
    """
    participant, raw_dir = participant_paths(participant_dir)
    rows = 0
    doc_ids: set[str] = set()
    for line_no, raw_line in enumerate(
        participant.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        if not raw_line.strip():
            continue
        fields = [field.strip() for field in raw_line.split("\t")]
        if len(fields) < 3 or not all(fields[:3]):
            raise ValueError(f"{participant}:{line_no}: expected doc_id/start/end, got {fields!r}")
        doc_id, start_text, end_text = fields[:3]
        try:
            start, end = int(start_text), int(end_text)
        except ValueError as exc:
            raise ValueError(f"{participant}:{line_no}: non-integer offsets") from exc
        if start < 0 or end < start:
            raise ValueError(f"{participant}:{line_no}: invalid offsets {start}..{end}")
        rows += 1
        doc_ids.add(doc_id)
    if rows == 0:
        raise ValueError(f"participant file is empty: {participant}")
    missing = sorted(doc for doc in doc_ids if not (raw_dir / doc).is_file())
    if missing:
        raise ValueError(
            f"participant file references {len(missing)} missing document(s) under "
            f"{raw_dir}: {missing[:5]}"
        )
    return {
        "participant": str(participant),
        "raw_dir": str(raw_dir),
        "rows": rows,
        "documents": len(doc_ids),
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(root: str | Path) -> str:
    """Hash a directory as a POSIX-normalised tree of file hashes.

    This mirrors ``st1.train.artifacts.sha256_path`` but has no ``st1`` import,
    so the notebook can hash a snapshot before the snapshot is importable.
    """
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(root)
    digest = hashlib.sha256()
    for child in sorted(root.rglob("*")):
        if child.is_file():
            digest.update(child.relative_to(root).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(bytes.fromhex(sha256_file(child)))
    return digest.hexdigest()


def discover_prefix_releases(search_root: str | Path, prefix: str) -> list[Path]:
    """Find direct ``<search_root>/<prefix>*`` release folders."""
    root = Path(search_root)
    if not root.is_dir():
        return []
    return sorted(
        path.resolve()
        for path in root.iterdir()
        if path.is_dir() and path.name.startswith(prefix)
    )


def _git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def source_identity(root: str | Path) -> dict:
    """Return provenance for a staged snapshot (never a token or remote URL)."""
    root = Path(root)
    from st1.train.nested import nested_source_fingerprint

    identity: dict = {
        "root": str(root),
        "fingerprint": nested_source_fingerprint(root),
        "tree_sha256": tree_sha256(root),
        "git": None,
    }
    if (root / ".git").exists():
        identity["git"] = {
            "head": _git(root, "rev-parse", "HEAD"),
            "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(_git(root, "status", "--porcelain")),
        }
    return identity


def find_single(candidates: list[Path], *, what: str, override: str | Path | None) -> Path:
    """Resolve exactly one candidate; never guess between several."""
    if override:
        path = Path(override)
        if not path.exists():
            raise FileNotFoundError(f"{what} override does not exist: {path}")
        return path
    if not candidates:
        raise FileNotFoundError(f"no {what} found under /kaggle/input")
    if len(candidates) > 1:
        names = [str(path) for path in candidates]
        raise ValueError(
            f"multiple {what} candidates found; set an explicit override: {names}"
        )
    return candidates[0]
