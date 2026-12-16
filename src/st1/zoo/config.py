"""Configuration, candidate registry and resource profiles for the zoo experiment."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from st1.constants import LABELS
from st1.ensemble.selection import EnsembleSettings, load_ensemble_settings
from st1.models.encoder import resolved_max_length
from st1.train.artifacts import sha256_files, sha256_json
from st1.train.nested import (
    CandidateSpec,
    NestedSettings,
    load_nested_settings,
)
from st1.utils.config import deep_merge, load_config

CANONICAL_CANDIDATE_IDS: tuple[str, ...] = (
    "e2_xlmr_para",
    "e3_xlmr_title",
    "e6_roberta_ctx",
    "e7_deberta_v3_base",
    "e8_roberta_large",
    "e9_electra_base",
)

CANONICAL_MODEL_IDS: dict[str, str] = {
    "e2_xlmr_para": "FacebookAI/xlm-roberta-base",
    "e3_xlmr_title": "FacebookAI/xlm-roberta-base",
    "e6_roberta_ctx": "roberta-base",
    "e7_deberta_v3_base": "microsoft/deberta-v3-base",
    "e8_roberta_large": "FacebookAI/roberta-large",
    "e9_electra_base": "google/electra-base-discriminator",
}

DEFAULT_EXPERIMENT_CONFIG = "configs/experiment/model_zoo_ensemble.yaml"

# Files whose contents can change experiment results. Kept independent of Git so
# it also works from an exported snapshot.
ZOO_SOURCE_FILES: tuple[str, ...] = (
    "configs/base.yaml",
    "configs/exp/e2_xlmr_para.yaml",
    "configs/exp/e3_xlmr_title.yaml",
    "configs/exp/e6_roberta_ctx.yaml",
    "configs/exp/e7_deberta_v3_base.yaml",
    "configs/exp/e8_roberta_large.yaml",
    "configs/exp/e9_electra_base.yaml",
    "configs/experiment/model_zoo_ensemble.yaml",
    "scripts/09_zoo_ensemble.py",
    "scripts/_bootstrap.py",
    "src/st1/constants.py",
    "src/st1/data/build.py",
    "src/st1/data/identity.py",
    "src/st1/data/splits.py",
    "src/st1/ensemble/alignment.py",
    "src/st1/ensemble/diagnostics.py",
    "src/st1/ensemble/selection.py",
    "src/st1/ensemble/voting.py",
    "src/st1/eval/calibration.py",
    "src/st1/eval/metrics.py",
    "src/st1/eval/reporting.py",
    "src/st1/infer/predict.py",
    "src/st1/models/context.py",
    "src/st1/models/encoder.py",
    "src/st1/redact.py",
    "src/st1/train/artifacts.py",
    "src/st1/train/loop.py",
    "src/st1/train/nested.py",
    "src/st1/utils/config.py",
    "src/st1/utils/logging.py",
    "src/st1/zoo/__init__.py",
    "src/st1/zoo/aggregate.py",
    "src/st1/zoo/artifacts.py",
    "src/st1/zoo/config.py",
    "src/st1/zoo/protocol.py",
    "src/st1/zoo/records.py",
    "src/st1/zoo/report.py",
    "src/st1/zoo/stages.py",
    "src/st1/zoo/trainer.py",
)

_SCHEDULERS = ("linear", "cosine", "constant", "constant_with_warmup")
_MIXED_PRECISION = ("fp16", "bf16", "none")


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def zoo_source_fingerprint(root: str | Path | None = None) -> str:
    """Content fingerprint of the experiment implementation and configs."""
    base = Path(root).resolve() if root is not None else project_root()
    return sha256_files([base / relative for relative in ZOO_SOURCE_FILES], root=base)


def _require_bool(value: Any, path: str, default: bool) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise ValueError(f"{path} must be a boolean")
    return value


def _require_positive_int(value: Any, path: str, default: int, *, minimum: int = 1) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{path} must be an integer")
    if value < minimum:
        raise ValueError(f"{path} must be >= {minimum}")
    return value


def _require_positive_float(
    value: Any, path: str, default: float, *, low: float = 0.0, high: float | None = None
) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{path} must be a real number")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{path} must be finite")
    if number < low or (low == 0.0 and number <= 0.0):
        raise ValueError(f"{path} must be > 0" if low == 0.0 else f"{path} must be >= {low}")
    if high is not None and number > high:
        raise ValueError(f"{path} must be <= {high}")
    return number


def resolved_training_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve every configurable per-candidate training knob with validation."""
    if not isinstance(cfg, Mapping):
        raise ValueError("candidate config must be a mapping")
    model_cfg = cfg.get("model") or {}
    train_cfg = cfg.get("train") or {}
    context_cfg = cfg.get("context") or {}
    data_cfg = cfg.get("data") or {}
    if not isinstance(model_cfg, Mapping):
        raise ValueError("model must be a mapping")
    if not isinstance(train_cfg, Mapping):
        raise ValueError("train must be a mapping")
    if not isinstance(context_cfg, Mapping):
        raise ValueError("context must be a mapping")
    if not isinstance(data_cfg, Mapping):
        raise ValueError("data must be a mapping")

    model_type = str(model_cfg.get("type", "encoder"))
    if model_type != "encoder":
        raise ValueError(
            f"zoo candidates currently support model.type='encoder', got {model_type!r}"
        )
    model_id = model_cfg.get("name")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model.name must be a non-empty string")
    tokenizer_raw = model_cfg.get("tokenizer_name")
    tokenizer_id = model_id if tokenizer_raw in (None, "") else str(tokenizer_raw)
    if not tokenizer_id.strip():
        raise ValueError("model.tokenizer_name must be a non-empty string or null")
    revision = model_cfg.get("revision")
    tokenizer_revision = model_cfg.get("tokenizer_revision")
    if revision is not None and not isinstance(revision, str):
        raise ValueError("model.revision must be a string or null")
    if tokenizer_revision is not None and not isinstance(tokenizer_revision, str):
        raise ValueError("model.tokenizer_revision must be a string or null")
    if not revision:
        revision = None
    if not tokenizer_revision:
        tokenizer_revision = revision
    trust_remote_code = _require_bool(
        model_cfg.get("trust_remote_code"), "model.trust_remote_code", False
    )

    max_length = resolved_max_length(dict(cfg))
    if isinstance(max_length, bool) or max_length < 1:
        raise ValueError("data.max_length must be a positive integer")
    batch_size = _require_positive_int(
        train_cfg.get("batch_size"), "train.batch_size", 8
    )
    grad_accum = _require_positive_int(
        train_cfg.get("grad_accum"), "train.grad_accum", 1
    )
    epochs = _require_positive_int(train_cfg.get("epochs"), "train.epochs", 8)
    min_epochs = _require_positive_int(train_cfg.get("min_epochs"), "train.min_epochs", 4)
    if min_epochs > epochs:
        raise ValueError("train.min_epochs must be <= train.epochs")
    lr = _require_positive_float(train_cfg.get("lr"), "train.lr", 3e-5)
    head_lr = _require_positive_float(train_cfg.get("head_lr"), "train.head_lr", 1e-3)
    weight_decay_default = 0.01
    wd = train_cfg.get("weight_decay", weight_decay_default)
    if isinstance(wd, bool) or not isinstance(wd, (int, float)) or not np.isfinite(float(wd)):
        raise ValueError("train.weight_decay must be a finite real number")
    if float(wd) < 0.0:
        raise ValueError("train.weight_decay must be >= 0")
    warmup_ratio = train_cfg.get("warmup_ratio", 0.1)
    if (
        isinstance(warmup_ratio, bool)
        or not isinstance(warmup_ratio, (int, float))
        or not np.isfinite(float(warmup_ratio))
        or not 0.0 <= float(warmup_ratio) < 1.0
    ):
        raise ValueError("train.warmup_ratio must lie in [0, 1)")
    scheduler = str(train_cfg.get("scheduler", "linear"))
    if scheduler not in _SCHEDULERS:
        raise ValueError(f"train.scheduler must be one of {_SCHEDULERS}")

    patience_value = train_cfg.get("early_stopping_patience")
    if patience_value is None:
        patience_value = train_cfg.get("patience")
    if patience_value is None:
        patience_value = 4
    if isinstance(patience_value, bool) or not isinstance(patience_value, int) or patience_value < 0:
        raise ValueError("train.early_stopping_patience must be an integer >= 0")

    checkpoint_threshold = train_cfg.get("checkpoint_threshold", 0.25)
    if (
        isinstance(checkpoint_threshold, bool)
        or not isinstance(checkpoint_threshold, (int, float))
        or not np.isfinite(float(checkpoint_threshold))
        or not 0.0 < float(checkpoint_threshold) <= 1.0
    ):
        raise ValueError("train.checkpoint_threshold must satisfy 0 < threshold <= 1")

    seed = cfg.get("seed", 42)
    if "seed" in train_cfg and train_cfg.get("seed") is not None:
        seed = train_cfg.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    mixed_raw = train_cfg.get("mixed_precision")
    if mixed_raw is None:
        fp16 = train_cfg.get("fp16", True)
        if not isinstance(fp16, bool):
            raise ValueError("train.fp16 must be a boolean")
        mixed_precision = "fp16" if fp16 else "none"
    else:
        mixed_precision = str(mixed_raw).lower()
        if mixed_precision not in _MIXED_PRECISION:
            raise ValueError(f"train.mixed_precision must be one of {_MIXED_PRECISION}")
        fp16 = mixed_precision == "fp16"
    gradient_checkpointing = _require_bool(
        train_cfg.get("gradient_checkpointing"),
        "train.gradient_checkpointing",
        bool(model_cfg.get("gradient_checkpointing", False)),
    )
    dataloader_num_workers = _require_positive_int(
        train_cfg.get("dataloader_num_workers"),
        "train.dataloader_num_workers",
        0,
        minimum=0,
    )
    eval_batch_size = _require_positive_int(
        train_cfg.get("eval_batch_size"), "train.eval_batch_size", 16
    )

    power = train_cfg.get("pos_weight_power")
    max_weight = train_cfg.get("pos_weight_max")
    override = train_cfg.get("pos_weight")
    if override is not None:
        if not isinstance(override, bool):
            raise ValueError("train.pos_weight must be a boolean or null")
        pos_weight = override
    else:
        pos_weight = power is not None or max_weight is not None
    pos_weight_power = 0.5 if power is None else float(power)
    pos_weight_max = 4.0 if max_weight is None else float(max_weight)
    if pos_weight_power < 0 or not np.isfinite(pos_weight_power):
        raise ValueError("train.pos_weight_power must be >= 0")
    if pos_weight_max < 1 or not np.isfinite(pos_weight_max):
        raise ValueError("train.pos_weight_max must be >= 1")

    context_mode = str(context_cfg.get("mode", "paragraph"))
    window = _require_positive_int(context_cfg.get("window"), "context.window", 1)
    doc_aux = _require_bool(
        model_cfg.get("doc_aux"), "model.doc_aux", False
    )
    doc_aux_weight_raw = train_cfg.get("doc_aux_weight", 0.3)
    if (
        isinstance(doc_aux_weight_raw, bool)
        or not isinstance(doc_aux_weight_raw, (int, float))
        or not np.isfinite(float(doc_aux_weight_raw))
        or float(doc_aux_weight_raw) < 0.0
    ):
        raise ValueError("train.doc_aux_weight must be a finite number >= 0")
    max_grad_norm_raw = train_cfg.get("max_grad_norm", 1.0)
    if (
        isinstance(max_grad_norm_raw, bool)
        or not isinstance(max_grad_norm_raw, (int, float))
        or not np.isfinite(float(max_grad_norm_raw))
        or float(max_grad_norm_raw) <= 0.0
    ):
        raise ValueError("train.max_grad_norm must be a finite number > 0")

    return {
        "model_id": model_id,
        "tokenizer_id": tokenizer_id,
        "revision": revision,
        "tokenizer_revision": tokenizer_revision,
        "trust_remote_code": trust_remote_code,
        "input_format": context_mode,
        "context_mode": context_mode,
        "context_window": window,
        "max_length": int(max_length),
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
        "effective_batch_size": int(batch_size * grad_accum),
        "eval_batch_size": int(eval_batch_size),
        "lr": float(lr),
        "head_lr": float(head_lr),
        "weight_decay": float(wd),
        "epochs": int(epochs),
        "min_epochs": int(min_epochs),
        "warmup_ratio": float(warmup_ratio),
        "scheduler": scheduler,
        "early_stopping_patience": int(patience_value),
        "checkpoint_threshold": float(checkpoint_threshold),
        "seed": int(seed),
        "mixed_precision": mixed_precision,
        "fp16": bool(fp16),
        "gradient_checkpointing": bool(gradient_checkpointing),
        "dataloader_num_workers": int(dataloader_num_workers),
        "pos_weight": bool(pos_weight),
        "pos_weight_power": float(pos_weight_power),
        "pos_weight_max": float(pos_weight_max),
        "doc_aux": bool(doc_aux),
        "doc_aux_weight": float(doc_aux_weight_raw),
        "max_grad_norm": float(max_grad_norm_raw),
    }


@dataclass(frozen=True)
class RuntimeProfile:
    name: str
    overrides: dict[str, dict]
    runtime: dict[str, Any]
    raw_profile: dict[str, Any]


@dataclass
class ZooExperiment:
    config_path: str
    cfg: dict
    nested_settings: NestedSettings
    ensemble_settings: EnsembleSettings
    candidates: list[CandidateSpec]
    candidate_raw_configs: dict[str, dict]
    candidate_training_configs: dict[str, dict]
    resource_profile: RuntimeProfile
    artifacts_cfg: dict
    config_payload: dict
    config_fingerprint: str

    def candidate_config(self, candidate_id: str) -> dict:
        for candidate in self.candidates:
            if candidate.name == candidate_id:
                return candidate.config
        raise KeyError(candidate_id)

    def training_config(self, candidate_id: str) -> dict:
        if candidate_id not in self.candidate_training_configs:
            raise KeyError(candidate_id)
        return self.candidate_training_configs[candidate_id]


def detect_runtime() -> dict[str, Any]:
    """Best-effort runtime/GPU description; never raises on CPU-only hosts."""
    runtime: dict[str, Any] = {
        "cuda": False,
        "gpu_count": 0,
        "gpu_names": [],
        "gpu_memory_gb": None,
        "gpu_memory_gb_per_device": [],
    }
    try:
        import torch

        runtime["torch_version"] = getattr(torch, "__version__", None)
        runtime["cuda_version"] = getattr(torch.version, "cuda", None)
        available = bool(torch.cuda.is_available())
        runtime["cuda"] = available
        if available:
            count = int(torch.cuda.device_count())
            runtime["gpu_count"] = count
            names: list[str] = []
            memories: list[float] = []
            for index in range(count):
                props = torch.cuda.get_device_properties(index)
                names.append(str(getattr(props, "name", f"cuda:{index}")))
                memories.append(
                    round(float(getattr(props, "total_memory", 0)) / (1024 ** 3), 3)
                )
            runtime["gpu_names"] = names
            runtime["gpu_memory_gb_per_device"] = memories
            if memories:
                runtime["gpu_memory_gb"] = max(memories)
    except Exception as exc:  # noqa: BLE001 - environment inspection is best effort
        runtime["torch_error"] = f"{type(exc).__name__}: {exc}"
    return runtime


def _profile_matches(when: Mapping[str, Any], runtime: Mapping[str, Any]) -> bool:
    if not isinstance(when, Mapping):
        return False
    if "cuda" in when:
        expected = bool(when["cuda"])
        if bool(runtime.get("cuda", False)) != expected:
            return False
        if not expected and len(when) == 1:
            return True
    memory = runtime.get("gpu_memory_gb")
    if "min_gpu_memory_gb" in when:
        if memory is None or float(memory) < float(when["min_gpu_memory_gb"]):
            return False
    if "max_gpu_memory_gb" in when:
        if memory is None or float(memory) > float(when["max_gpu_memory_gb"]):
            return False
    if "gpu_name_contains" in when:
        needle = str(when["gpu_name_contains"]).lower()
        names = [str(name).lower() for name in runtime.get("gpu_names", [])]
        if not any(needle in name for name in names):
            return False
    return True


def resolve_runtime_profile(
    resources_cfg: Mapping[str, Any] | None,
    *,
    runtime: Mapping[str, Any] | None = None,
    profile_override: str | None = None,
) -> RuntimeProfile:
    raw_runtime = dict(runtime or {})
    profiles = (resources_cfg or {}).get("profiles") or {}
    if not isinstance(profiles, Mapping):
        raise ValueError("resources.profiles must be a mapping")
    if profile_override is not None:
        if profile_override not in profiles:
            raise ValueError(
                f"unknown resource profile {profile_override!r}; available: {sorted(profiles)}"
            )
        chosen_name = str(profile_override)
        profile_cfg = profiles[chosen_name] or {}
    else:
        chosen_name = "default"
        profile_cfg = {}
        for name, candidate_profile in profiles.items():
            if not isinstance(candidate_profile, Mapping):
                raise ValueError(f"resources.profiles.{name} must be a mapping")
            when = candidate_profile.get("when")
            if when is not None and _profile_matches(when, raw_runtime):
                chosen_name = str(name)
                profile_cfg = candidate_profile
                break
    if not isinstance(profile_cfg, Mapping):
        raise ValueError(f"resources.profiles.{chosen_name} must be a mapping")
    overrides = profile_cfg.get("candidate_overrides") or {}
    if not isinstance(overrides, Mapping):
        raise ValueError(
            f"resources.profiles.{chosen_name}.candidate_overrides must be a mapping"
        )
    normalized_overrides = {
        str(candidate_id): copy.deepcopy(dict(override or {}))
        for candidate_id, override in overrides.items()
    }
    return RuntimeProfile(
        name=chosen_name,
        overrides=normalized_overrides,
        runtime=raw_runtime,
        raw_profile=copy.deepcopy(dict(profile_cfg)),
    )


def _deep_merge_mapping(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict:
    return deep_merge(copy.deepcopy(dict(base)), copy.deepcopy(dict(override)))


def load_experiment_config(
    config_path: str | Path = DEFAULT_EXPERIMENT_CONFIG,
    *,
    runtime: Mapping[str, Any] | None = None,
    profile_override: str | None = None,
    candidate_subset: Sequence[str] | None = None,
    validate_models: bool = True,
) -> ZooExperiment:
    """Load and validate the resolved zoo experiment configuration."""
    path = Path(config_path)
    if not path.suffix:
        path = project_root() / "configs" / "experiment" / f"{path}.yaml"
    if not path.is_absolute():
        path = project_root() / path
    if not path.is_file():
        raise FileNotFoundError(f"experiment config not found: {path}")
    cfg = load_config(path)

    nested_settings = load_nested_settings(cfg)
    ensemble_settings = load_ensemble_settings(cfg)

    raw_candidates = cfg.get("candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError("experiment config must declare a non-empty candidates list")
    ids: list[str] = []
    seen_config_names: set[str] = set()
    declared: list[dict[str, Any]] = []
    for index, entry in enumerate(raw_candidates):
        if not isinstance(entry, Mapping):
            raise ValueError(f"candidates[{index}] must be a mapping")
        candidate_id = entry.get("id")
        config_name = entry.get("config")
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError(f"candidates[{index}].id must be a non-empty string")
        if candidate_id in ids:
            raise ValueError(f"duplicate candidate identifier: {candidate_id!r}")
        if not isinstance(config_name, str) or not config_name.strip():
            raise ValueError(f"candidates[{index}].config must be a non-empty string")
        if config_name in seen_config_names and candidate_id not in CANONICAL_CANDIDATE_IDS:
            # Reusing an existing config under a new identifier is allowed only
            # if it is not a new duplicate of an existing experiment identifier.
            seen_config_names.add(config_name)
        else:
            seen_config_names.add(config_name)
        overrides = entry.get("overrides") or {}
        if not isinstance(overrides, Mapping):
            raise ValueError(f"candidates[{index}].overrides must be a mapping")
        ids.append(candidate_id)
        declared.append(
            {
                "id": candidate_id,
                "config": config_name,
                "overrides": copy.deepcopy(dict(overrides)),
            }
        )

    canonical_missing = [cid for cid in CANONICAL_CANDIDATE_IDS if cid not in ids]
    if path.name == "model_zoo_ensemble.yaml" and canonical_missing:
        raise ValueError(
            "default experiment config must declare every canonical candidate exactly once; "
            f"missing={canonical_missing}"
        )

    selected_ids = list(ids if candidate_subset is None else candidate_subset)
    if candidate_subset is not None:
        missing_subset = [cid for cid in selected_ids if cid not in ids]
        if missing_subset:
            raise ValueError(f"unknown candidate(s) requested: {missing_subset}")
        if len(set(selected_ids)) != len(selected_ids):
            raise ValueError("candidate subset contains duplicates")
        if not selected_ids:
            raise ValueError("candidate subset must not be empty")
    selected_set = set(selected_ids)

    resources_cfg = cfg.get("resources") or {}
    if not isinstance(resources_cfg, Mapping):
        raise ValueError("resources must be a mapping")
    profile = resolve_runtime_profile(
        resources_cfg, runtime=runtime, profile_override=profile_override
    )

    candidates: list[CandidateSpec] = []
    candidate_raw_configs: dict[str, dict] = {}
    candidate_training_configs: dict[str, dict] = {}
    candidate_payloads: list[dict] = []
    for entry in declared:
        candidate_id = entry["id"]
        if candidate_id not in selected_set:
            continue
        base_candidate_cfg = load_config(entry["config"])
        merged_cfg = _deep_merge_mapping(base_candidate_cfg, entry["overrides"])
        if candidate_id in profile.overrides:
            merged_cfg = _deep_merge_mapping(
                merged_cfg, profile.overrides[candidate_id]
            )
        training = resolved_training_config(merged_cfg)
        if validate_models and candidate_id in CANONICAL_MODEL_IDS:
            expected = CANONICAL_MODEL_IDS[candidate_id]
            if training["model_id"] != expected:
                raise ValueError(
                    f"candidate {candidate_id!r} must use model {expected!r}, "
                    f"got {training['model_id']!r}"
                )
        candidate_full_cfg = copy.deepcopy(merged_cfg)
        candidate_full_cfg["experiment"] = candidate_id
        candidate_full_cfg["candidate_id"] = candidate_id
        candidates.append(CandidateSpec(name=candidate_id, config=candidate_full_cfg))
        candidate_raw_configs[candidate_id] = copy.deepcopy(merged_cfg)
        candidate_training_configs[candidate_id] = training
        candidate_payloads.append(
            {
                "id": candidate_id,
                "config_name": entry["config"],
                "overrides": entry["overrides"],
                "profile_overrides": profile.overrides.get(candidate_id, {}),
                "model_id": training["model_id"],
                "tokenizer_id": training["tokenizer_id"],
                "revision": training["revision"],
                "tokenizer_revision": training["tokenizer_revision"],
                "context_mode": training["context_mode"],
                "max_length": training["max_length"],
                "training_config": training,
                "resolved_config": candidate_full_cfg,
            }
        )

    artifacts_cfg_raw = cfg.get("artifacts") or {}
    if not isinstance(artifacts_cfg_raw, Mapping):
        raise ValueError("artifacts must be a mapping")
    artifacts_cfg = {
        "save_checkpoints": _require_bool(
            artifacts_cfg_raw.get("save_checkpoints"),
            "artifacts.save_checkpoints",
            False,
        ),
        "checkpoint_policy": (
            "saved" if bool(artifacts_cfg_raw.get("save_checkpoints", False)) else "references_only"
        ),
        "write_markdown_report": _require_bool(
            artifacts_cfg_raw.get("write_markdown_report"),
            "artifacts.write_markdown_report",
            True,
        ),
        "package_zip": _require_bool(
            artifacts_cfg_raw.get("package_zip"), "artifacts.package_zip", True
        ),
    }
    if artifacts_cfg["checkpoint_policy"] != str(
        artifacts_cfg_raw.get("checkpoint_policy", artifacts_cfg["checkpoint_policy"])
    ):
        artifacts_cfg["checkpoint_policy"] = (
            "saved" if artifacts_cfg["save_checkpoints"] else "references_only"
        )
    if not artifacts_cfg["write_markdown_report"]:
        raise ValueError(
            "artifacts.write_markdown_report must be true: report.md is a required artifact"
        )
    if not artifacts_cfg["package_zip"]:
        raise ValueError(
            "artifacts.package_zip must be true: artifacts.zip is a required artifact"
        )

    seed = cfg.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    payload: dict[str, Any] = {
        "schema_version": "st1.zoo.experiment_config.v1",
        "experiment": str(cfg.get("experiment", "model_zoo_ensemble")),
        "seed": int(seed),
        "label_order": list(LABELS),
        "protocol": {
            "nested": dataclasses.asdict(nested_settings),
            "raw_nested": copy.deepcopy(cfg.get("nested") or {}),
        },
        "ensemble": {
            "settings": dataclasses.asdict(ensemble_settings),
            "raw": copy.deepcopy(cfg.get("ensemble") or {}),
        },
        "candidates": candidate_payloads,
        "resource_profile": {
            "name": profile.name,
            "runtime": profile.runtime,
            "raw_profile": profile.raw_profile,
        },
        "artifacts": artifacts_cfg,
        "official_leaderboard_objective": "UNVERIFIED",
        "evaluation_stage": "outer_nested_ensemble",
    }
    payload["config_fingerprint"] = sha256_json(payload)
    return ZooExperiment(
        config_path=str(path),
        cfg=cfg,
        nested_settings=nested_settings,
        ensemble_settings=ensemble_settings,
        candidates=candidates,
        candidate_raw_configs=candidate_raw_configs,
        candidate_training_configs=candidate_training_configs,
        resource_profile=profile,
        artifacts_cfg=artifacts_cfg,
        config_payload=payload,
        config_fingerprint=payload["config_fingerprint"],
    )


__all__ = [
    "CANONICAL_CANDIDATE_IDS",
    "CANONICAL_MODEL_IDS",
    "DEFAULT_EXPERIMENT_CONFIG",
    "RuntimeProfile",
    "ZOO_SOURCE_FILES",
    "ZooExperiment",
    "detect_runtime",
    "load_experiment_config",
    "project_root",
    "resolve_runtime_profile",
    "resolved_training_config",
    "zoo_source_fingerprint",
]
