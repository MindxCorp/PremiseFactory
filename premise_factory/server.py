"""
Standalone FastAPI Application for PremiseFactory.

Serves the extensible UI shell at `/` and mounts modular API routes under `/api`.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from premise_factory.config import APP_DESCRIPTION, APP_NAME, APP_VERSION, UI_DIR
from premise_factory.router import router as api_router


def create_app() -> FastAPI:
    app = FastAPI(
        title=APP_NAME,
        description=APP_DESCRIPTION,
        version=APP_VERSION,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def disable_ui_caching(request: Request, call_next):
        """Ensure UI HTML/CSS/JS updates load immediately during local use and development."""
        response = await call_next(request)
        path = request.url.path.lower()
        ctype = (response.headers.get("content-type") or "").lower()
        if (
            path in ("/", "/index.html")
            or path.endswith((".html", ".js", ".css"))
            or "text/html" in ctype
            or "javascript" in ctype
            or "text/css" in ctype
        ):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    # Mount modular API router (future features can register additional routers here)
    app.include_router(api_router)

    # Static assets for the standalone UI framework
    if UI_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_app_shell():
        return FileResponse(UI_DIR / "index.html")

    return app


app = create_app()
