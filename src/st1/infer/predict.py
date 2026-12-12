"""Inference: turn a trained run directory back into paragraph probabilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from st1.constants import LABELS
from st1.eval.calibration import (
    ThresholdArtifact,
)
from st1.eval.calibration import (
    load_threshold_artifact as _load_artifact,
)
from st1.models.context import build_texts
from st1.models.encoder import resolved_max_length
from st1.train.artifacts import sha256_json, sha256_path
from st1.utils.logging import get_logger

log = get_logger("st1.infer")

FINAL_META_SCHEMA = "st1.nested.final.v1"
INFERENCE_CONFIG_HASH_SCHEMA = "st1.inference_config.sha256.v1"
SUPPORTED_MODEL_ARTIFACTS = ("model", "model.joblib")


class MissingThresholdArtifactError(FileNotFoundError):
    """Raised when a calibrated run has no ``thresholds.json``."""


class IncompatibleThresholdArtifactError(ValueError):
    """Raised when a threshold artifact is malformed or has the wrong labels."""


class IncompatibleModelArtifactError(FileNotFoundError):
    """Raised when a run directory has no loadable model artifact."""


class MissingModelMetadataError(FileNotFoundError):
    """Raised in strict mode when a run has no ``st1_meta.json``."""


class MalformedModelMetadataError(ValueError):
    """Raised when ``st1_meta.json`` exists but is not valid JSON metadata."""


def canonical_inference_config(cfg: dict) -> dict:
    """Return the canonical representation used for inference-config identity.

    Hashing contract:

    * the config must be a JSON object containing JSON-native values;
    * mapping key order and whitespace are irrelevant;
    * the digest is SHA-256 over
      ``json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False)``
      (the same canonical form used by :func:`st1.train.artifacts.sha256_json`);
    * runtime-only objects (``Path``, numpy scalars, callables, ...) are rejected
      instead of being silently stringified.

    Because the hash is canonical, reformatting ``inference_config.json`` is
    allowed, while changing any value (``context.window``, ``context.mode``,
    ``data.max_length``, ``experiment``, ...) is not.
    """

    if not isinstance(cfg, dict):
        raise IncompatibleModelArtifactError(
            f"inference config must be a JSON object, got {type(cfg).__name__}"
        )
    try:
        json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise IncompatibleModelArtifactError(
            "inference config must contain only JSON-serializable values"
        ) from exc
    return cfg


def inference_config_sha256(cfg: dict) -> str:
    """Deterministic SHA-256 of the canonical inference config."""

    return sha256_json(canonical_inference_config(cfg))


@dataclass(frozen=True)
class ModelArtifact:
    """The exact model artifact selected for loading and verification."""

    path: Path
    name: str
    kind: str


def _model_artifact_from_name(run_dir: Path, name: str) -> ModelArtifact:
    if name not in SUPPORTED_MODEL_ARTIFACTS:
        raise IncompatibleModelArtifactError(
            f"st1_meta.json names unsupported model artifact {name!r}; "
            f"expected one of {SUPPORTED_MODEL_ARTIFACTS}"
        )
    path = run_dir / name
    if not path.exists():
        raise IncompatibleModelArtifactError(f"model artifact is missing: {path}")
    if name == "model":
        if not path.is_dir():
            raise IncompatibleModelArtifactError(
                f"model artifact {path} must be a directory for an encoder run"
            )
        return ModelArtifact(path=path, name=name, kind="encoder")
    if not path.is_file():
        raise IncompatibleModelArtifactError(
            f"model artifact {path} must be a file for a TF-IDF run"
        )
    return ModelArtifact(path=path, name=name, kind="tfidf")


def resolve_model_artifact(
    run_dir: str | Path, meta: dict | None = None
) -> ModelArtifact:
    """Resolve exactly one model artifact.

    When metadata is available, its ``model_artifact`` selection is
    authoritative. Without metadata (legacy/opt-in mode), a run must contain
    exactly one of ``model/`` and ``model.joblib``; an ambiguous directory is
    rejected rather than silently preferring one type.
    """

    run_dir = Path(run_dir)
    if meta is not None:
        name = meta.get("model_artifact")
        if not name:
            raise IncompatibleModelArtifactError(
                "st1_meta.json is missing model_artifact"
            )
        return _model_artifact_from_name(run_dir, str(name))

    present = [
        name for name in SUPPORTED_MODEL_ARTIFACTS if (run_dir / name).exists()
    ]
    if not present:
        raise IncompatibleModelArtifactError(
            f"No model found in {run_dir} (expected model.joblib or model/)"
        )
    if len(present) > 1:
        raise IncompatibleModelArtifactError(
            f"Ambiguous model artifacts in {run_dir}: {present}. Add st1_meta.json "
            "with model_artifact or remove the stale artifact."
        )
    return _model_artifact_from_name(run_dir, present[0])


def _load_metadata(path: str | Path) -> dict | None:
    path = Path(path)
    if not path.exists():
        return None
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MalformedModelMetadataError(
            f"{path} is not valid JSON metadata: {exc}"
        ) from exc
    if not isinstance(meta, dict):
        raise MalformedModelMetadataError(
            f"{path} must contain a JSON object, got {type(meta).__name__}"
        )
    return meta


class Predictor:
    """Uniform interface over the TF-IDF and transformer artefacts."""

    def __init__(
        self,
        kind: str,
        obj,
        max_length: int = 256,
        *,
        artifact_path: str | Path | None = None,
    ) -> None:
        self.kind = kind
        self.obj = obj
        self.max_length = max_length
        self.artifact_path = Path(artifact_path) if artifact_path is not None else None

    @classmethod
    def load(cls, cfg: dict, run_dir: str | Path) -> Predictor:
        """Load exactly the artifact selected by metadata (or the sole legacy one)."""

        run_dir = Path(run_dir)
        meta = _load_metadata(run_dir / "st1_meta.json")
        artifact = resolve_model_artifact(run_dir, meta)
        max_length = resolved_max_length(cfg)
        if artifact.kind == "tfidf":
            import joblib

            return cls(
                "tfidf",
                joblib.load(artifact.path),
                max_length,
                artifact_path=artifact.path,
            )
        return cls(
            "encoder",
            artifact.path,
            max_length,
            artifact_path=artifact.path,
        )

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        if self.kind == "tfidf":
            return self.obj.predict_proba(texts)
        from st1.models.encoder import predict_texts

        return predict_texts(self.obj, texts, max_length=self.max_length)


def predict_dataframe(df: pd.DataFrame, cfg: dict, predictor: Predictor) -> np.ndarray:
    context = cfg.get("context", {})
    texts = build_texts(
        df,
        mode=context.get("mode", "paragraph"),
        window=int(context.get("window", 1)),
    )
    values = np.asarray(predictor.predict_proba(texts), dtype=float)
    expected = (len(df), len(LABELS))
    if values.shape != expected:
        raise IncompatibleModelArtifactError(
            f"model returned probabilities of shape {values.shape}, expected {expected}"
        )
    if not np.isfinite(values).all():
        raise IncompatibleModelArtifactError("model returned non-finite probabilities")
    if ((values < 0.0) | (values > 1.0)).any():
        raise IncompatibleModelArtifactError("model probabilities are outside [0, 1]")
    return values


def verify_inference_metadata(
    run_dir: str | Path,
    *,
    artifact: ThresholdArtifact | None,
    cfg: dict,
    config_path: str | Path,
    predictor: Predictor,
    require_calibration: bool = False,
    allow_missing_artifact: bool = False,
    require_model_metadata: bool = True,
) -> dict | None:
    """Cross-check ``st1_meta.json`` against the artifacts inference will use.

    ``require_model_metadata`` is independent of threshold strictness. In the
    default strict mode a missing metadata file is a hard error; historical runs
    may opt out explicitly. ``allow_missing_artifact`` remains restricted to the
    ``--allow-default-thresholds`` diagnostic path; model identity is still
    verified in that mode.
    """

    run_dir = Path(run_dir)
    meta_path = run_dir / "st1_meta.json"
    meta = _load_metadata(meta_path)
    if meta is None:
        if require_model_metadata:
            raise MissingModelMetadataError(
                f"{meta_path} is absent. Strict model identity requires final-fit "
                "metadata; pass --allow-legacy-model-metadata only for historical "
                "runs that predate final-fit metadata."
            )
        log.warning(
            "legacy model metadata: %s is absent, so model identity cannot be "
            "verified against final-fit metadata",
            meta_path,
        )
        return None

    if meta.get("schema_version") != FINAL_META_SCHEMA:
        raise IncompatibleModelArtifactError(
            f"{meta_path} has unsupported schema_version {meta.get('schema_version')!r}"
        )
    if str(meta.get("run_id")) != run_dir.name:
        raise IncompatibleModelArtifactError(
            f"st1_meta.json run_id {meta.get('run_id')!r} does not match run "
            f"{run_dir.name!r}"
        )
    if artifact is None and not allow_missing_artifact:
        raise IncompatibleThresholdArtifactError(
            "run has final-fit metadata but no calibrated threshold artifact was loaded"
        )
    if artifact is None:
        log.warning(
            "final-fit metadata exists but default thresholds were explicitly "
            "requested; threshold artifact identity is not verified"
        )
    if artifact is not None:
        if artifact.calibrated_on == "legacy":
            raise IncompatibleThresholdArtifactError(
                "run has final-fit metadata but the threshold artifact has legacy provenance"
            )
        if artifact.run_id != run_dir.name:
            raise IncompatibleThresholdArtifactError(
                f"threshold artifact run_id {artifact.run_id!r} does not match run "
                f"{run_dir.name!r}"
            )
        if sha256_json(artifact.to_json()) != meta.get("threshold_artifact_id"):
            raise IncompatibleThresholdArtifactError(
                "threshold artifact bytes do not match st1_meta.json threshold_artifact_id"
            )
        if artifact.labels != tuple(LABELS):
            raise IncompatibleThresholdArtifactError(
                "threshold artifact label order does not match the canonical LABELS"
            )

    expected_artifact = resolve_model_artifact(run_dir, meta)
    loaded_path = getattr(predictor, "artifact_path", None)
    if loaded_path is None:
        raise IncompatibleModelArtifactError(
            "predictor does not expose the loaded model artifact path; refusing to "
            "verify a model it may not have loaded"
        )
    if Path(loaded_path).resolve() != expected_artifact.path.resolve():
        raise IncompatibleModelArtifactError(
            f"predictor loaded {Path(loaded_path)} but st1_meta.json selects "
            f"{expected_artifact.path}"
        )
    if getattr(predictor, "kind", None) != expected_artifact.kind:
        raise IncompatibleModelArtifactError(
            f"predictor kind {getattr(predictor, 'kind', None)!r} does not match "
            f"st1_meta.json model_artifact kind {expected_artifact.kind!r}"
        )
    if sha256_path(expected_artifact.path) != meta.get("model_artifact_id"):
        raise IncompatibleModelArtifactError(
            "model artifact bytes do not match st1_meta.json model_artifact_id"
        )

    expected_config = meta.get("inference_config")
    if expected_config and Path(str(expected_config)).name != Path(config_path).name:
        raise IncompatibleModelArtifactError(
            f"inference used {Path(config_path).name!r} but st1_meta.json requires "
            f"{Path(str(expected_config)).name!r}"
        )

    context_mode = (cfg.get("context") or {}).get("mode", "paragraph")
    if context_mode != meta.get("context_mode"):
        raise IncompatibleModelArtifactError(
            f"inference context mode {context_mode!r} does not match st1_meta.json "
            f"{meta.get('context_mode')!r}"
        )

    candidate = cfg.get("experiment")
    if candidate is None:
        raise IncompatibleModelArtifactError(
            "inference config does not record the candidate experiment name"
        )
    if str(candidate) != meta.get("candidate"):
        raise IncompatibleModelArtifactError(
            f"inference candidate {candidate!r} does not match st1_meta.json "
            f"{meta.get('candidate')!r}"
        )

    max_length = resolved_max_length(cfg)
    if max_length != int(meta.get("max_length", -1)):
        raise IncompatibleModelArtifactError(
            f"resolved max_length {max_length} does not match st1_meta.json "
            f"{meta.get('max_length')!r}"
        )
    if int(getattr(predictor, "max_length", -1)) != max_length:
        raise IncompatibleModelArtifactError(
            f"predictor max_length {getattr(predictor, 'max_length', None)!r} does not "
            f"match resolved max_length {max_length}"
        )

    expected_config_id = meta.get("inference_config_id")
    if not expected_config_id:
        raise IncompatibleModelArtifactError(
            "st1_meta.json is missing inference_config_id; refusing to infer with "
            "unverified inference settings"
        )
    actual_config_id = inference_config_sha256(cfg)
    if actual_config_id != expected_config_id:
        raise IncompatibleModelArtifactError(
            "inference config does not match st1_meta.json inference_config_id "
            "(context.window, context.mode, data.max_length, experiment or another "
            "inference-relevant value changed)"
        )

    log.info(
        "inference metadata verified: candidate=%s context=%s max_length=%d config=%s",
        meta.get("candidate"),
        meta.get("context_mode"),
        max_length,
        actual_config_id[:12],
    )
    return meta


def load_thresholds(run_dir: str | Path) -> list[float]:
    """Legacy loader kept for historical E2-E6 artifacts.

    New inference code must call :func:`load_threshold_artifact`; this helper
    still defaults to 0.5 when no file exists so old scripts keep working.
    """
    path = Path(run_dir) / "thresholds.json"
    if not path.exists():
        return [0.5] * len(LABELS)
    data = json.loads(path.read_text(encoding="utf-8"))
    thresholds = data["thresholds"] if isinstance(data, dict) else data
    if len(thresholds) != len(LABELS):
        raise ValueError(f"Expected {len(LABELS)} thresholds, got {len(thresholds)}")
    return [float(value) for value in thresholds]


def load_threshold_artifact(
    run_dir: str | Path,
    *,
    require_calibrated: bool = False,
) -> ThresholdArtifact:
    """Load a validated threshold artifact, never silently defaulting to 0.5."""
    path = Path(run_dir) / "thresholds.json"
    if not path.exists():
        raise MissingThresholdArtifactError(
            f"No calibration artifact found at {path}. Run nested evaluation with "
            "--fit-final, or pass --allow-default-thresholds to accept 0.5 explicitly."
        )
    try:
        return _load_artifact(path, require_calibrated=require_calibrated)
    except ValueError as exc:
        raise IncompatibleThresholdArtifactError(str(exc)) from exc
