"""Inference engines.

Three engines share one interface (``predict(texts) -> (n, 14) probabilities``):

* TransformerEngine - the real model (Hugging Face repo or local dir). Primary.
* TfidfEngine       - optional joblib TF-IDF baseline. First fallback.
* LexiconEngine     - tiny keyword heuristic, no dependencies. Demo mode when no model is
                      configured yet, and last-resort fallback so the API never returns a 5xx
                      just because the model is unavailable.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np

from .config import Settings
from .labels import LABELS

log = logging.getLogger("framing.engines")
N = len(LABELS)


# --------------------------------------------------------------------------- lexicon
_LEXICON: dict[str, list[str]] = {
    "Capacity_and_resources": ["shortage", "funding", "resources", "capacity", "staff", "supply", "lack of", "budget", "infrastructure"],
    "Crime_and_punishment": ["arrest", "police", "crime", "convicted", "sentence", "prison", "charged", "illegal", "trial", "guilty"],
    "Cultural_identity": ["culture", "tradition", "heritage", "identity", "community", "values", "immigrant", "language", "ethnic"],
    "Economic": ["economy", "tax", "jobs", "inflation", "cost", "price", "market", "billion", "million", "wages", "trade", "tariff"],
    "External_regulation_and_reputation": ["international", "foreign", "treaty", "sanction", "allies", "diplomatic", "united nations", "abroad", "reputation"],
    "Fairness_and_equality": ["equal", "discriminat", "rights", "unfair", "inequality", "justice", "bias", "equity", "minorit"],
    "Health_and_safety": ["health", "hospital", "disease", "virus", "safety", "medical", "patients", "vaccine", "outbreak", "doctors"],
    "Legality_Constitutionality_and_jurisprudence": ["court", "constitution", "ruling", "judge", "lawsuit", "supreme court", "legal", "statute", "amendment", "unconstitutional"],
    "Morality": ["moral", "ethic", "religio", "sin", "faith", "wrong", "conscience", "sacred", "church"],
    "Policy_prescription_and_evaluation": ["policy", "proposal", "bill", "legislation", "reform", "plan", "measure", "program", "regulation", "would require"],
    "Political": ["republican", "democrat", "election", "campaign", "senator", "congress", "party", "president", "vote", "governor", "partisan"],
    "Public_opinion": ["poll", "survey", "residents said", "opinion", "voters", "support for", "percent of", "public"],
    "Quality_of_life": ["quality of life", "families", "neighborhood", "daily life", "housing", "everyday", "well-being", "commute", "living conditions"],
    "Security_and_defense": ["military", "security", "defense", "troops", "terror", "border", "attack", "weapons", "war", "threat"],
}


class LexiconEngine:
    name = "lexicon"

    def __init__(self) -> None:
        self._pats = [
            re.compile("|".join(re.escape(k) for k in _LEXICON[label]), re.IGNORECASE)
            for label in LABELS
        ]
        self.thresholds = np.full(N, 0.35)  # one keyword hit (0.40) is enough to flag a frame
        self.model_id = "keyword-heuristic"

    def predict(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), N))
        for i, t in enumerate(texts):
            for j, pat in enumerate(self._pats):
                hits = len(pat.findall(t))
                out[i, j] = min(0.9, 0.08 + 0.32 * hits) if hits else 0.03
        return out


# --------------------------------------------------------------------------- tfidf
class TfidfEngine:
    name = "tfidf"

    def __init__(self, path: str, thresholds: np.ndarray | None = None) -> None:
        import joblib

        self.obj = joblib.load(path)
        self.thresholds = thresholds if thresholds is not None else np.full(N, 0.3)
        self.model_id = Path(path).name

    def predict(self, texts: list[str]) -> np.ndarray:
        probs = np.asarray(self.obj.predict_proba(texts), dtype=float)
        if probs.shape != (len(texts), N):
            raise RuntimeError(f"TF-IDF model returned {probs.shape}, expected {(len(texts), N)}")
        return probs


# --------------------------------------------------------------------------- helpers
def _read_json_from(settings: Settings, filename: str) -> dict | list | None:
    """Look for a small metadata file next to the model (repo root first, then subfolder)."""
    candidates = [filename]
    if settings.model_subfolder:
        candidates.append(f"{settings.model_subfolder.strip('/')}/{filename}")
    if settings.model_local_dir:
        for rel in candidates:
            p = Path(settings.model_local_dir) / rel
            if p.is_file():
                return json.loads(p.read_text(encoding="utf-8"))
        return None
    from huggingface_hub import hf_hub_download

    for rel in candidates:
        try:
            p = hf_hub_download(
                settings.model_repo_id, rel,
                revision=settings.model_revision or None,
                token=settings.hf_token or None,
            )
            return json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:  # file not in the repo / network hiccup -> try next
            continue
    return None


def parse_thresholds(payload, default: float) -> tuple[np.ndarray, str]:
    """Accept the pipeline's ThresholdArtifact JSON (or a bare list of 14 numbers)."""
    if payload is None:
        return np.full(N, default), "default"
    if isinstance(payload, dict):
        raw = payload.get("thresholds", payload.get("values"))
        labels = payload.get("labels")
    else:
        raw, labels = payload, None
    if not isinstance(raw, (list, tuple)) or len(raw) != N:
        raise ValueError(f"thresholds.json must hold {N} values")
    arr = np.asarray([float(v) for v in raw])
    if labels is not None:
        if sorted(labels) != sorted(LABELS):
            raise ValueError("thresholds.json labels do not match the 14 task labels")
        arr = np.asarray([arr[list(labels).index(l)] for l in LABELS])
    if not np.isfinite(arr).all() or ((arr <= 0) | (arr > 1)).any():
        raise ValueError("thresholds must satisfy 0 < t <= 1")
    return arr, "thresholds.json"


# --------------------------------------------------------------------------- transformer
class TransformerEngine:
    name = "transformer"

    def __init__(self, settings: Settings) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        src = settings.model_local_dir or settings.model_repo_id
        kw: dict = {}
        if settings.model_subfolder:
            kw["subfolder"] = settings.model_subfolder
        if not settings.model_local_dir:
            if settings.model_revision:
                kw["revision"] = settings.model_revision
            if settings.hf_token:
                kw["token"] = settings.hf_token
        log.info("loading transformer from %s %s", src, kw)
        self._torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(src, **kw)
        self.model = AutoModelForSequenceClassification.from_pretrained(src, **kw).to(self.device).eval()
        if self.model.config.num_labels != N:
            raise RuntimeError(f"model has {self.model.config.num_labels} outputs, expected {N}")
        self.model_id = settings.model_repo_id or settings.model_local_dir
        self.batch_size = settings.batch_size

        # Inference settings: st1_meta.json (written by --fit-final) > inference_config.json > env.
        meta = _read_json_from(settings, "st1_meta.json") or {}
        icfg = _read_json_from(settings, "inference_config.json") or {}
        ctx = icfg.get("context", {}) if isinstance(icfg, dict) else {}
        self.max_length = int(meta.get("max_length") or (icfg.get("data", {}) or {}).get("max_length") or settings.max_length)
        self.context_mode = meta.get("context_mode") or ctx.get("mode") or settings.context_mode or "paragraph"
        self.context_window = int(ctx.get("window", settings.context_window))
        self.candidate = meta.get("candidate") or icfg.get("experiment") or ""
        self.thresholds, self.thresholds_source = parse_thresholds(
            _read_json_from(settings, "thresholds.json"), settings.default_threshold
        )
        if self.thresholds_source == "default":
            log.warning("thresholds.json not found next to the model; using %.2f for every label", settings.default_threshold)
        if self.device == "cpu":
            torch.set_num_threads(max(1, torch.get_num_threads()))

    def predict(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        order = np.argsort([len(t) for t in texts])  # length-sorted batches pad less
        res = np.zeros((len(texts), N))
        with torch.inference_mode():
            for s in range(0, len(texts), self.batch_size):
                idx = order[s:s + self.batch_size]
                enc = self.tok([texts[i] for i in idx], truncation=True, max_length=self.max_length,
                               padding=True, return_tensors="pt").to(self.device)
                logits = self.model(**enc).logits.float()
                res[idx] = torch.sigmoid(logits).cpu().numpy()
        return res
