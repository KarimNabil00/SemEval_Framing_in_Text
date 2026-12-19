"""Runtime settings, read from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _get(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # --- Model source (leave empty until the final model is on Hugging Face) ---
    model_repo_id: str = ""        # e.g. "your-org/semeval2027-task9-st1"
    model_revision: str = ""       # optional git revision / tag / commit of the HF repo
    model_subfolder: str = ""      # e.g. "model" if weights live in a subfolder of the repo
    model_local_dir: str = ""      # load from disk instead of HF (useful for tests)
    hf_token: str = ""             # only needed for a private HF repo
    # --- Optional fallback model: a joblib TF-IDF pipeline with predict_proba ---
    fallback_model_path: str = ""
    # --- Inference behaviour ---
    max_length: int = 256          # overridden by st1_meta.json / inference_config.json if present
    context_mode: str = ""         # overridden the same way; paragraph|title|neighbours|title_neighbours
    context_window: int = 1
    default_threshold: float = 0.5 # used only if thresholds.json is missing
    batch_size: int = 16
    inference_workers: int = 2
    model_timeout_s: float = 20.0  # past this, the request is answered by the fallback
    cache_size: int = 512
    # --- Request limits ---
    max_chars: int = 20000
    max_paragraphs: int = 60
    # --- Web ---
    cors_origins: str = "*"        # comma separated list, or "*"
    admin_token: str = ""          # enables /api/admin/* (used for failure tests); empty = disabled
    frontend_dir: str = ""         # defaults to ../frontend relative to the repo root

    @property
    def model_configured(self) -> bool:
        return bool(self.model_repo_id or self.model_local_dir)


def load_settings() -> Settings:
    return Settings(
        model_repo_id=_get("MODEL_REPO_ID"),
        model_revision=_get("MODEL_REVISION"),
        model_subfolder=_get("MODEL_SUBFOLDER"),
        model_local_dir=_get("MODEL_LOCAL_DIR"),
        hf_token=_get("HF_TOKEN"),
        fallback_model_path=_get("FALLBACK_MODEL_PATH"),
        max_length=int(_get("MAX_LENGTH", "256")),
        context_mode=_get("CONTEXT_MODE"),
        context_window=int(_get("CONTEXT_WINDOW", "1")),
        default_threshold=float(_get("DEFAULT_THRESHOLD", "0.5")),
        batch_size=int(_get("BATCH_SIZE", "16")),
        inference_workers=int(_get("INFERENCE_WORKERS", "2")),
        model_timeout_s=float(_get("MODEL_TIMEOUT_S", "20")),
        cache_size=int(_get("CACHE_SIZE", "512")),
        max_chars=int(_get("MAX_CHARS", "20000")),
        max_paragraphs=int(_get("MAX_PARAGRAPHS", "60")),
        cors_origins=_get("CORS_ORIGINS", "*"),
        admin_token=_get("ADMIN_TOKEN"),
        frontend_dir=_get("FRONTEND_DIR"),
    )
