"""FastAPI application: JSON API under /api, static frontend at /."""

from __future__ import annotations

import asyncio
import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings, load_settings
from .labels import DESCRIPTIONS, DISPLAY, LABELS
from .service import Service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Article text; paragraphs separated by blank lines.")
    title: str = Field("", max_length=500, description="Optional headline (used by title-aware models).")


class ModelSwitch(BaseModel):
    enabled: bool


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    service = Service(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the model in the background so /api/health answers immediately.
        task = asyncio.get_running_loop().run_in_executor(None, service.load)
        yield
        task.cancel()
        service.executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="Framing in the News API", version="1.0.0", lifespan=lifespan,
                  description="SemEval-2027 Task 9, Subtask 1 (English): paragraph-level framing classification.")
    origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()] or ["*"]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET", "POST"],
                       allow_headers=["*"], allow_credentials=False)
    app.state.service = service

    @app.exception_handler(ValueError)
    async def _bad_input(_, exc: ValueError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/api/health")
    async def health():
        return service.health()

    @app.get("/api/labels")
    async def labels():
        return [{"id": l, "name": DISPLAY[l], "description": DESCRIPTIONS[l]} for l in LABELS]

    @app.post("/api/analyze")
    async def analyze(req: AnalyzeRequest):
        if len(req.text) > settings.max_chars:
            raise HTTPException(413, f"Text is too long ({len(req.text)} characters). The limit is {settings.max_chars}.")
        return await service.analyze(req.text, req.title)

    def _admin(token: str | None):
        if not settings.admin_token:
            raise HTTPException(404, "Admin endpoints are disabled (ADMIN_TOKEN is not set).")
        if not token or not secrets.compare_digest(token, settings.admin_token):
            raise HTTPException(401, "Invalid admin token.")

    @app.post("/api/admin/model")
    async def switch_model(body: ModelSwitch, x_admin_token: str | None = Header(None)):
        """Switch the primary model off/on to run the failure test (requests then use the fallback)."""
        _admin(x_admin_token)
        service.model_enabled = body.enabled
        return {"model_enabled": service.model_enabled}

    @app.post("/api/admin/cache/clear")
    async def clear_cache(x_admin_token: str | None = Header(None)):
        _admin(x_admin_token)
        service._cache.clear()
        return {"cleared": True}

    # Serve the frontend from the same origin (simplest on Codespaces; no CORS needed).
    fdir = Path(settings.frontend_dir) if settings.frontend_dir else Path(__file__).resolve().parents[2] / "frontend"
    if fdir.is_dir():
        app.mount("/", StaticFiles(directory=fdir, html=True), name="frontend")
    return app


app = create_app()
