"""Kaggle source/dataset discovery used by the submission notebook.

These tests build tiny synthetic snapshot trees: no competition data, model
weights, network access or Kaggle runtime is involved.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from st1 import kaggle_io
from st1.kaggle_io import (
    PHASE12_MARKERS,
    REQUIRED_REPO_FILES,
    discover_participant_releases,
    discover_repo_dirs,
    discover_repo_zips,
    discover_train_releases,
    find_single,
    repo_root_errors,
    require_repo_root,
    safe_extract_repo_zip,
    source_identity,
    stage_source,
    zip_repo_prefix,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_repo(root: Path, *, markers: bool = True) -> Path:
    for relative in REQUIRED_REPO_FILES:
        _write(root / relative, "# placeholder\n")
    if markers:
        for relative, names in PHASE12_MARKERS.items():
            body = "\n".join(names) + "\n"
            _write(root / relative, body)
    return root


def _make_zip(zip_path: Path, prefix: str, *, top_level: bool = True) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    contents = {relative: "# placeholder\n" for relative in REQUIRED_REPO_FILES}
    contents.update(
        {relative: "\n".join(names) + "\n" for relative, names in PHASE12_MARKERS.items()}
    )
    with zipfile.ZipFile(zip_path, "w") as archive:
        for relative, body in contents.items():
            name = f"{prefix}/{relative}" if prefix else relative
            archive.writestr(name, body)
        if top_level:
            archive.writestr("NOTES.md", "extra\n")
    return zip_path


def test_complete_snapshot_has_no_errors(tmp_path):
    root = _make_repo(tmp_path / "repo")
    assert repo_root_errors(root) == []
    assert require_repo_root(root) == root


def test_missing_files_are_reported(tmp_path):
    root = tmp_path / "partial"
    _write(root / "configs/base.yaml", "seed: 42\n")
    errors = repo_root_errors(root)
    assert any("missing required files" in error for error in errors)
    with pytest.raises(ValueError, match="not a supported Phase 1.2 source snapshot"):
        require_repo_root(root)


def test_snapshot_without_phase12_markers_is_rejected(tmp_path):
    """A pre-Phase-1.2 tree (such as old ``main``) must not pass silently."""
    root = _make_repo(tmp_path / "legacy", markers=False)
    errors = repo_root_errors(root)
    assert errors
    assert any("Phase 1.2 markers" in error for error in errors)
    with pytest.raises(ValueError, match="Phase 1.2 markers"):
        require_repo_root(root)


def test_discover_repo_dirs_finds_only_complete_trees(tmp_path):
    good = _make_repo(tmp_path / "a" / "repo")
    _write(tmp_path / "b" / "repo" / "configs" / "base.yaml", "seed: 42\n")
    hits = discover_repo_dirs(tmp_path)
    assert hits == [good.resolve()]


def test_discover_repo_dirs_reports_every_complete_tree_and_never_guesses(tmp_path):
    """A copy nested inside another snapshot is still discovered; ambiguity is
    then rejected explicitly instead of silently picking one."""
    outer = _make_repo(tmp_path / "input" / "repo")
    inner = _make_repo(outer / "results" / "nested")
    hits = discover_repo_dirs(tmp_path)
    assert outer.resolve() in hits
    assert inner.resolve() in hits
    with pytest.raises(ValueError, match="multiple source snapshot"):
        find_single(hits, what="source snapshot", override=None)


def test_zip_prefix_is_detected_for_root_and_single_folder(tmp_path):
    flat = _make_zip(tmp_path / "flat.zip", "")
    nested = _make_zip(tmp_path / "nested.zip", "repo-main")
    assert zip_repo_prefix(flat) == ""
    assert zip_repo_prefix(nested) == "repo-main"


def test_zip_with_two_repository_roots_is_ambiguous(tmp_path):
    zip_path = tmp_path / "ambiguous.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for prefix in ("one", "two"):
            for relative in REQUIRED_REPO_FILES:
                archive.writestr(f"{prefix}/{relative}", "# placeholder\n")
    assert zip_repo_prefix(zip_path) is None
    with pytest.raises(ValueError, match="one complete repository root"):
        safe_extract_repo_zip(zip_path, tmp_path / "out")


def test_zip_without_repository_is_not_discovered(tmp_path):
    zip_path = tmp_path / "random.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("notes.txt", "hello\n")
    assert zip_repo_prefix(zip_path) is None
    assert discover_repo_zips(tmp_path) == []


def test_safe_extract_strips_prefix_and_rejects_traversal(tmp_path):
    good = _make_zip(tmp_path / "good.zip", "snapshot")
    root = safe_extract_repo_zip(good, tmp_path / "out")
    assert (root / "configs" / "base.yaml").is_file()

    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as archive:
        for relative in REQUIRED_REPO_FILES:
            archive.writestr(f"snapshot/{relative}", "# placeholder\n")
        archive.writestr("snapshot/src/st1/__pycache__/cached.pyc", "junk\n")
        archive.writestr("snapshot/../../escape.txt", "nope\n")
    with pytest.raises(ValueError, match="escapes destination"):
        safe_extract_repo_zip(evil, tmp_path / "evil-out")

    clean = _make_zip(tmp_path / "clean.zip", "snapshot")
    with zipfile.ZipFile(clean, "a") as archive:
        archive.writestr("snapshot/src/st1/__pycache__/cached.pyc", "junk\n")
    extracted = safe_extract_repo_zip(clean, tmp_path / "clean-out")
    assert not (extracted / "src" / "st1" / "__pycache__").exists()


def test_stage_source_copies_directory_and_requires_complete_tree(tmp_path):
    source = _make_repo(tmp_path / "src" / "repo")
    staged = stage_source(source, tmp_path / "work" / "repo")
    assert staged == tmp_path / "work" / "repo"
    assert (staged / "src" / "st1" / "kaggle_io.py").is_file()

    with pytest.raises(FileExistsError, match="not empty"):
        stage_source(source, staged)

    incomplete = tmp_path / "src" / "incomplete"
    _write(incomplete / "README.md", "x\n")
    with pytest.raises(ValueError, match="not a supported Phase 1.2 source snapshot"):
        stage_source(incomplete, tmp_path / "work" / "incomplete")


def test_stage_source_extracts_zip(tmp_path):
    archive = _make_zip(tmp_path / "in" / "snapshot.zip", "repo-main")
    staged = stage_source(archive, tmp_path / "work" / "from-zip")
    assert (staged / "configs" / "labels.txt").is_file()


def test_stage_source_rejects_unknown_source(tmp_path):
    plain = tmp_path / "in" / "notes.txt"
    _write(plain, "hello\n")
    with pytest.raises(FileNotFoundError, match="neither a directory nor a ZIP"):
        stage_source(plain, tmp_path / "work" / "nope")


def test_discover_train_release_needs_authoritative_annotations(tmp_path):
    release = tmp_path / "input" / "data" / "2_training" / "EN"
    _write(release / kaggle_io.TRAIN_ANNOTATIONS, "doc\t0\t1\t-\n")
    (release / kaggle_io.RAW_DIR).mkdir(parents=True)
    assert discover_train_releases(tmp_path) == [release.parent.resolve()]

    other = tmp_path / "input" / "other" / "EN"
    _write(other / kaggle_io.TRAIN_ANNOTATIONS, "doc\t0\t1\t-\n")
    assert discover_train_releases(tmp_path) == [release.parent.resolve()]


def test_discover_participant_release_accepts_release_and_en_folder(tmp_path):
    en = tmp_path / "input" / "data" / "4_test" / "EN"
    _write(en / kaggle_io.PARTICIPANT_FILE, "doc\t0\t1\n")
    (en / kaggle_io.RAW_DIR).mkdir(parents=True)
    hits = discover_participant_releases(tmp_path)
    assert en.resolve() in hits


def test_discover_prefix_releases_is_sorted_and_direct_only(tmp_path):
    (tmp_path / "2_b").mkdir()
    (tmp_path / "2_a").mkdir()
    (tmp_path / "3_x").mkdir()
    (tmp_path / "2_a" / "2_nested").mkdir()
    hits = kaggle_io.discover_prefix_releases(tmp_path, "2_")
    assert [path.name for path in hits] == ["2_a", "2_b"]


def test_tree_sha256_is_deterministic_and_content_sensitive(tmp_path):
    root = _make_repo(tmp_path / "repo")
    first = kaggle_io.tree_sha256(root)
    assert first == kaggle_io.tree_sha256(root)
    _write(root / "notes.txt", "changed\n")
    assert kaggle_io.tree_sha256(root) != first
    with pytest.raises(NotADirectoryError):
        kaggle_io.tree_sha256(tmp_path / "missing")


def test_participant_summary_checks_offsets_and_documents(tmp_path):
    en = tmp_path / "release" / "EN"
    (en / kaggle_io.RAW_DIR).mkdir(parents=True)
    _write(en / kaggle_io.RAW_DIR / "doc1", "hello\n")
    _write(en / kaggle_io.PARTICIPANT_FILE, "doc1\t0\t5\ndoc1\t0\t5\n")
    summary = kaggle_io.participant_summary(en)
    assert summary["rows"] == 2
    assert summary["documents"] == 1

    _write(en / kaggle_io.PARTICIPANT_FILE, "doc2\t0\t5\n")
    with pytest.raises(ValueError, match="missing document"):
        kaggle_io.participant_summary(en)

    _write(en / kaggle_io.PARTICIPANT_FILE, "doc1\t5\t1\n")
    with pytest.raises(ValueError, match="invalid offsets"):
        kaggle_io.participant_summary(en)

    _write(en / kaggle_io.PARTICIPANT_FILE, "doc1\ta\t1\n")
    with pytest.raises(ValueError, match="non-integer offsets"):
        kaggle_io.participant_summary(en)


def test_find_single_never_guesses(tmp_path):
    with pytest.raises(FileNotFoundError, match="no release"):
        find_single([], what="release", override=None)

    a = tmp_path / "a" / "x.txt"
    b = tmp_path / "b" / "x.txt"
    _write(a, "x")
    _write(b, "x")
    with pytest.raises(ValueError, match="multiple release"):
        find_single([a, b], what="release", override=None)

    assert find_single([a, b], what="release", override=b) == b
    assert find_single([a, b], what="release", override=str(b)) == b
    with pytest.raises(FileNotFoundError, match="override does not exist"):
        find_single([a], what="release", override=tmp_path / "missing")


def test_source_identity_has_no_git_and_is_deterministic(tmp_path):
    root = _make_repo(tmp_path / "repo")
    first = source_identity(root)
    second = source_identity(root)
    assert first["git"] is None
    assert first["fingerprint"] == second["fingerprint"]
    assert first["tree_sha256"] == second["tree_sha256"]
    assert len(first["tree_sha256"]) == 64


def test_source_identity_fingerprint_changes_with_content(tmp_path):
    root = _make_repo(tmp_path / "repo")
    before = source_identity(root)["fingerprint"]
    _write(root / "src" / "st1" / "train" / "nested.py", "\n".join(
        PHASE12_MARKERS["src/st1/train/nested.py"]
    ) + "\n# changed\n")
    after = source_identity(root)["fingerprint"]
    assert before != after
