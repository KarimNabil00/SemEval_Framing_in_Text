from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from st1.utils import config as config_mod


@pytest.fixture()
def run_root():
    base = Path(tempfile.gettempdir()) / "opencode"
    base.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(dir=base))
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_short_sha_executes_expected_argument_list(monkeypatch):
    calls = []

    def fake_check_output(args, **kwargs):
        calls.append(args)
        return "abc123\n"

    monkeypatch.setattr(config_mod.subprocess, "check_output", fake_check_output)

    assert config_mod.git_sha(short=True) == "abc123"
    assert calls == [["git", "rev-parse", "--short", "HEAD"]]


def test_full_sha_executes_expected_argument_list(monkeypatch):
    calls = []

    def fake_check_output(args, **kwargs):
        calls.append(args)
        return "abc123\n"

    monkeypatch.setattr(config_mod.subprocess, "check_output", fake_check_output)

    assert config_mod.git_sha(short=False) == "abc123"
    assert calls == [["git", "rev-parse", "HEAD"]]


def test_exactly_one_head_argument(monkeypatch):
    calls = []

    def fake_check_output(args, **kwargs):
        calls.append(args)
        return "abc123\n"

    monkeypatch.setattr(config_mod.subprocess, "check_output", fake_check_output)

    config_mod.git_sha(short=True)
    config_mod.git_sha(short=False)

    for args in calls:
        assert args.count("HEAD") == 1


def test_git_failure_returns_unknown(monkeypatch):
    def boom(args, **kwargs):
        raise subprocess.CalledProcessError(128, "git")

    monkeypatch.setattr(config_mod.subprocess, "check_output", boom)

    assert config_mod.git_sha(short=True) == "unknown"
    assert config_mod.git_sha(short=False) == "unknown"


def test_missing_git_executable_returns_unknown(monkeypatch):
    def missing(args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(config_mod.subprocess, "check_output", missing)

    assert config_mod.git_sha(short=False) == "unknown"


def test_new_run_dir_writes_resolved_sha(monkeypatch, run_root):
    monkeypatch.setattr(config_mod, "git_sha", lambda short=True: "abc123")

    run_dir = config_mod.new_run_dir({"paths": {"runs": str(run_root)}}, tag="unit")

    sha_path = run_dir / "git_sha.txt"
    assert sha_path.read_text(encoding="utf-8") == "abc123\n"
