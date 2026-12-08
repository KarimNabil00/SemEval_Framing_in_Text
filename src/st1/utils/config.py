"""YAML configuration loading, merging and run-directory management."""

from __future__ import annotations

import copy
import datetime as _dt
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import yaml

from st1.constants import DEFAULT_DATA_ROOT, REPO_ROOT

CONFIG_DIR = REPO_ROOT / "configs"


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Config file must contain a mapping: {path}")
    return data


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(
    experiment: str | Path | None = None,
    *,
    base_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load ``configs/base.yaml`` merged with an experiment config.

    ``experiment`` may be a name (``e2_xlmr_para``), a path to a YAML file,
    or ``None`` to use only the base config.
    """
    base_file = Path(base_path) if base_path else CONFIG_DIR / "base.yaml"
    cfg = _read_yaml(base_file)

    if experiment is not None:
        exp_path = Path(experiment)
        if not exp_path.suffix:
            exp_path = CONFIG_DIR / "exp" / f"{experiment}.yaml"
        if not exp_path.exists():
            raise FileNotFoundError(f"Experiment config not found: {exp_path}")
        cfg = deep_merge(cfg, _read_yaml(exp_path))

    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def resolve_path(value: str | Path | None, default: Path) -> Path:
    if value is None:
        return default
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def resolve_data_root(cfg: dict[str, Any], cli_value: str | None = None) -> Path:
    """Resolve the corpus root: CLI flag > $ST1_DATA_ROOT > config > data/raw."""
    if cli_value:
        return Path(cli_value).expanduser().resolve()
    env_value = os.environ.get("ST1_DATA_ROOT")
    if env_value:
        return Path(env_value).expanduser().resolve()
    configured = (cfg.get("paths") or {}).get("data_root")
    if configured:
        return resolve_path(configured, DEFAULT_DATA_ROOT)
    return DEFAULT_DATA_ROOT


def git_sha(short: bool = True) -> str:
    args = ["git", "rev-parse"]
    if short:
        args.append("--short")
    args.append("HEAD")
    try:
        out = subprocess.check_output(
            args,
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except (subprocess.SubprocessError, OSError):
        return "unknown"


def new_run_dir(cfg: dict[str, Any], tag: str | None = None) -> Path:
    """Create ``runs/<timestamp>_<experiment>`` and persist the resolved config."""
    experiment = tag or cfg.get("experiment") or "run"
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    runs_dir = resolve_path((cfg.get("paths") or {}).get("runs"), REPO_ROOT / "runs")
    run_dir = runs_dir / f"{stamp}_{experiment}"
    run_dir.mkdir(parents=True, exist_ok=False)

    (run_dir / "config.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (run_dir / "git_sha.txt").write_text(git_sha(short=False) + "\n", encoding="utf-8")
    return run_dir
