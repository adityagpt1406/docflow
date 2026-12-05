"""FastAPI application factory."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from docflow import __version__
from docflow.api.routes_documents import router as documents_router
from docflow.api.routes_ops import router as ops_router
from docflow.api.routes_system import mock_erp
from docflow.api.routes_system import router as system_router
from docflow.api.security import RateLimiter
from docflow.config import Settings, get_settings
from docflow.container import Components, build_components
from docflow.observability import configure_logging, request_id_var
from docflow.services import DomainError

log = logging.getLogger("docflow.access")

def content_security_policy(frame_ancestors: list[str]) -> str:
    ancestors = " ".join(["'self'", *frame_ancestors])
    return ("default-src 'self'; img-src 'self' data: blob:; frame-src 'self' blob:; object-src 'none'; "
            f"base-uri 'none'; frame-ancestors {ancestors}; style-src 'self' 'unsafe-inline'; font-src 'self' data:; "
            "connect-src 'self'; form-action 'self'")


CSP = content_security_policy([])
NON_SPA_PREFIXES = ("api/", "mock-erp/", "metrics", "healthz", "readyz", "docs", "redoc", "openapi.json")


def create_app(settings: Settings | None = None, components: Components | None = None) -> FastAPI:
    settings = settings or get_settings()
    settings.assert_production_safe()
    configure_logging(settings.log_level, settings.log_json)
    comps = components or build_components(settings)
    if settings.auto_create_schema:
        comps.db.create_all()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        stop = threading.Event()
        thread = None
        if settings.embedded_worker:
            from docflow.worker import Worker

            thread = threading.Thread(target=Worker(comps, "embedded").run_forever, args=(stop,), daemon=True)
            thread.start()
        if settings.demo_seed_documents > 0:
            from docflow.demo import seed_demo_if_empty

            threading.Thread(target=seed_demo_if_empty, args=(comps,), daemon=True, name="demo-seed").start()
        yield
        stop.set()
        if thread is not None:
            thread.join(timeout=15)

    app = FastAPI(title="DocFlow IDP API", version=__version__, lifespan=lifespan,
                  description="Intelligent document processing for accounts payable.")
    app.state.settings = settings
    app.state.components = comps
    app.state.api_keys = settings.api_key_table()
    app.state.rate_limiter = RateLimiter(settings.upload_rate_per_minute)
    framers = settings.frame_ancestor_list()
    csp = content_security_policy(framers)

    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o],
                       allow_methods=["GET", "POST", "PUT"], allow_headers=["X-API-Key", "Content-Type"])

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(rid)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = rid
            response.headers.setdefault("X-Content-Type-Options", "nosniff")
            response.headers.setdefault("Referrer-Policy", "no-referrer")
            if not framers:  # with allowed framers, CSP frame-ancestors alone decides (X-Frame-Options can't list them)
                response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
            if not request.url.path.startswith(("/docs", "/redoc")):
                response.headers.setdefault("Content-Security-Policy", csp)
            if request.url.path not in ("/healthz", "/metrics"):
                log.info("request", extra={"method": request.method, "path": request.url.path,
                                           "status": response.status_code,
                                           "duration_ms": round((time.perf_counter() - started) * 1000, 1)})
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(DomainError)
    async def domain_error(_: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code,
                            content={"detail": exc.message, "code": exc.code, "details": exc.details})

    app.include_router(system_router)
    app.include_router(documents_router)
    app.include_router(ops_router)
    if settings.mock_erp_enabled:
        app.include_router(mock_erp)

    dist = Path(settings.frontend_dist)
    if (dist / "index.html").exists():
        if (dist / "assets").exists():
            app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str) -> FileResponse:
            if path.startswith(NON_SPA_PREFIXES):
                raise HTTPException(404)
            candidate = (dist / path).resolve()
            if path and candidate.is_file() and dist.resolve() in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")

    return app
