"""Inference service: engine selection, caching, timeouts and graceful fallback."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .config import Settings
from .engines import N, LexiconEngine, TfidfEngine, TransformerEngine
from .labels import LABELS
from .textproc import build_texts, split_paragraphs

log = logging.getLogger("framing.service")


class Service:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.primary: TransformerEngine | None = None
        self.tfidf: TfidfEngine | None = None
        self.lexicon = LexiconEngine()
        self.load_error: str = ""
        self.state = "loading" if settings.model_configured else "demo"
        self.model_enabled = True  # flipped by /api/admin/model for failure tests
        self.executor = ThreadPoolExecutor(max_workers=max(1, settings.inference_workers))
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self.stats = {"requests": 0, "cache_hits": 0, "fallbacks": 0, "errors": 0}

    # ------------------------------------------------------------------ loading
    def load(self) -> None:
        """Blocking; run in a worker thread at startup."""
        if self.s.fallback_model_path:
            try:
                self.tfidf = TfidfEngine(self.s.fallback_model_path)
                log.info("fallback TF-IDF model loaded")
            except Exception as exc:
                log.error("could not load fallback model: %s", exc)
        if not self.s.model_configured:
            log.warning("MODEL_REPO_ID not set: serving in DEMO mode (keyword heuristic, not the trained model)")
            return
        try:
            self.primary = TransformerEngine(self.s)
            self.state = "ready"
            log.info("model ready: %s (context=%s, max_length=%d)", self.primary.model_id,
                     self.primary.context_mode, self.primary.max_length)
        except Exception as exc:  # keep serving through the fallback chain
            self.load_error = f"{type(exc).__name__}: {exc}"
            self.state = "failed"
            log.exception("model failed to load; serving fallback only")

    # ------------------------------------------------------------------ helpers
    def _chain(self):
        chain = []
        if self.primary is not None and self.model_enabled:
            chain.append(self.primary)
        if self.tfidf is not None:
            chain.append(self.tfidf)
        chain.append(self.lexicon)
        return chain

    def _cache_get(self, key: str):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def _cache_put(self, key: str, value: dict) -> None:
        if self.s.cache_size <= 0:
            return
        self._cache[key] = value
        while len(self._cache) > self.s.cache_size:
            self._cache.popitem(last=False)

    def _texts_for(self, engine, paragraphs: list[str], title: str) -> list[str]:
        if isinstance(engine, TransformerEngine):
            return build_texts(paragraphs, title, engine.context_mode, engine.context_window)
        return build_texts(paragraphs, title, "paragraph")

    # ------------------------------------------------------------------ main entry
    async def analyze(self, text: str, title: str = "") -> dict:
        t0 = time.perf_counter()
        self.stats["requests"] += 1
        paragraphs = split_paragraphs(text)
        if not paragraphs:
            raise ValueError("No text found. Paste at least one paragraph.")
        if len(paragraphs) > self.s.max_paragraphs:
            raise ValueError(f"Too many paragraphs ({len(paragraphs)}). The limit is {self.s.max_paragraphs}.")

        chain = self._chain()
        key = hashlib.sha256("\x00".join([chain[0].name, title, *paragraphs]).encode()).hexdigest()
        hit = self._cache_get(key)
        if hit is not None:
            self.stats["cache_hits"] += 1
            return {**hit, "cached": True, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}

        loop = asyncio.get_running_loop()
        probs = engine = None
        failures: list[str] = []
        for eng in chain:
            texts = self._texts_for(eng, paragraphs, title)
            try:
                fut = loop.run_in_executor(self.executor, eng.predict, texts)
                probs = await asyncio.wait_for(fut, timeout=self.s.model_timeout_s if eng is self.primary else None)
                probs = np.asarray(probs, dtype=float)
                if probs.shape != (len(paragraphs), N) or not np.isfinite(probs).all():
                    raise RuntimeError(f"bad output shape/values {probs.shape}")
                engine = eng
                break
            except Exception as exc:
                self.stats["errors"] += 1
                failures.append(f"{eng.name}: {type(exc).__name__}")
                log.warning("engine %s failed (%s); trying next", eng.name, exc)
        if engine is None:  # unreachable in practice: lexicon is pure Python
            raise RuntimeError("All inference engines failed")

        expected_primary = self.s.model_configured
        degraded = expected_primary and engine is not self.primary
        if degraded:
            self.stats["fallbacks"] += 1
        thr = engine.thresholds
        result = {
            "engine": engine.name,
            "model_id": engine.model_id,
            "demo": not expected_primary,
            "degraded": bool(degraded),
            "degraded_reason": ("model disabled" if not self.model_enabled else self.load_error or "; ".join(failures)) if degraded else "",
            "paragraphs": [self._row(i, p, probs[i], thr) for i, p in enumerate(paragraphs)],
            "cached": False,
        }
        self._cache_put(key, result)
        return {**result, "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}

    @staticmethod
    def _row(i: int, text: str, p: np.ndarray, thr: np.ndarray) -> dict:
        frames = [
            {"label": LABELS[j], "prob": round(float(p[j]), 4), "threshold": round(float(thr[j]), 3),
             "predicted": bool(p[j] >= thr[j])}
            for j in range(N)
        ]
        frames.sort(key=lambda f: f["prob"], reverse=True)
        predicted = [f["label"] for f in frames if f["predicted"]]
        return {"index": i, "text": text, "frames": frames, "predicted": predicted, "frameless": not predicted}

    def health(self) -> dict:
        p = self.primary
        return {
            "status": "ok",
            "model_state": self.state,  # demo | loading | ready | failed
            "model_enabled": self.model_enabled,
            "model_id": p.model_id if p else None,
            "candidate": p.candidate if p else None,
            "context_mode": p.context_mode if p else None,
            "max_length": p.max_length if p else None,
            "thresholds_source": p.thresholds_source if p else None,
            "device": p.device if p else None,
            "fallback_tfidf": self.tfidf is not None,
            "load_error": self.load_error or None,
            "cache_entries": len(self._cache),
            "stats": self.stats,
        }
