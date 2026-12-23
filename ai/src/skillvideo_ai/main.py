"""The service: the app API, media, the raw pipeline API and (once built) the web app, in one process.

Start it with ``uv run skillvideo serve`` (or ``uv run uvicorn skillvideo_ai.main:app --port 8180``) from ``ai/``.
Run one process: job statuses live in memory. There is no login, so it listens on 127.0.0.1 by default.

- ``/health``, ``/api/...``, ``/media/...``  the app API (:mod:`skillvideo_ai.app_api`)
- ``/api/v1/clinical-skills/...``           the raw pipeline API (:mod:`skillvideo_ai.api`)
- ``/``                                      the web app from ``WEB_DIST`` when it has been built
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from loguru import logger

from skillvideo_ai.api import router as pipeline_router
from skillvideo_ai.app_api import ai_readiness, health_router, media_router
from skillvideo_ai.app_api import router as app_router
from skillvideo_ai.config import load_config
from skillvideo_ai.settings import Settings, get_settings
from skillvideo_ai.workspace import Workspace

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_NOT_THE_WEB_APP = ("api/", "media/")


def _origins(origin: str) -> list[str]:
    """The web dev server's origin, also as 127.0.0.1 or localhost so either address works."""
    origins = {origin.rstrip("/")}
    for one, other in (("://localhost", "://127.0.0.1"), ("://127.0.0.1", "://localhost")):
        if one in origin:
            origins.add(origin.rstrip("/").replace(one, other))
    return sorted(origins)


def _log_setup(settings: Settings) -> None:
    readiness = ai_readiness(load_config())
    if readiness["ready"]:
        logger.info(f"AI ready: vision {readiness['vision']}, speech {readiness['speech']}")
    else:
        logger.warning(f"AI not ready: {readiness['reason']}")
    logger.info(f"Data folder: {settings.DATA_DIR}; media folder: {settings.media_root}")
    if (settings.WEB_DIST / "index.html").is_file():
        logger.info(f"Serving the web app from {settings.WEB_DIST}")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """At startup: say what is set up, and mark runs a stopped process left unfinished as interrupted."""
    settings = get_settings()
    _log_setup(settings)
    Workspace.from_settings(settings).mark_interrupted()
    yield


def create_app() -> FastAPI:
    """The FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title="Skill Video Assessment",
        description="Checks a video of a clinical skill against its checklist with AI: the app API, media and the raw pipeline API.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins(settings.WEB_ORIGIN),
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )
    app.include_router(health_router)
    app.include_router(app_router)
    app.include_router(media_router)
    app.include_router(pipeline_router, prefix="/api/v1", tags=["Pipeline"])

    @app.get("/{path:path}", include_in_schema=False)
    async def web_app(path: str) -> FileResponse:
        """The built web app: its files, and index.html for any other path (the app's own routes)."""
        if path.startswith(_NOT_THE_WEB_APP) or path in ("api", "media"):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found.")
        dist = get_settings().WEB_DIST.resolve()
        index = dist / "index.html"
        if not index.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="The web app has not been built: run `npm run build` in web/, or use the dev server on port 5180.",
            )
        if path:
            candidate = (dist / path).resolve()
            if candidate.is_relative_to(dist) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app


app = create_app()


def web_dist_built(settings: Settings | None = None) -> bool:
    """Whether the web app has been built into ``WEB_DIST``."""
    return Path((settings or get_settings()).WEB_DIST, "index.html").is_file()
