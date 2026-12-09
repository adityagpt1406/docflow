"""REST API and the web UI.

    POST /api/documents                 upload one or more files (multipart field "files"); processed in background
    GET  /api/documents                 list, newest first (?status=extracted|needs_attention|not_invoice|failed)
    GET  /api/documents/{id}            the invoice, its line items, and the agent's steps
    GET  /api/documents/{id}/file       the original file
    POST /api/documents/{id}/reprocess  run the agent again (after changing the model, say)
    DELETE /api/documents/{id}
    GET  /api/export/invoices.csv       the invoices table
    GET  /api/export/line_items.csv     the line-items table
    GET  /api/samples, POST /api/samples/{name}   sample invoices to try
    GET  /api/status                    model, settings, and whether the model server answers
"""

from __future__ import annotations

import csv
import io
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select

from docflow import __version__
from docflow.config import Settings, get_settings
from docflow.db import Document, Invoice, LineItemRow
from docflow.ingest import UploadError, page_images
from docflow.schema import FIELD_NAMES
from docflow.service import DocFlow, LimitReached

log = logging.getLogger(__name__)
UI_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "evals" / "datasets" / "invoices_v1"
INLINE_TYPES = {"application/pdf", "image/png", "image/jpeg", "image/webp"}


def _num(value: Decimal | None) -> str | None:
    """Money with 2 decimals; quantities and unit prices without trailing zeros beyond that."""
    if value is None:
        return None
    text = format(value.normalize(), "f")
    return f"{value:.2f}" if "." not in text or len(text.split(".")[1]) < 2 else text


def _qty(value: Decimal | None) -> str | None:
    return None if value is None else format(value.normalize(), "f")


def summary(doc: Document) -> dict[str, Any]:
    inv = doc.invoice
    return {
        "id": doc.id, "filename": doc.filename, "status": doc.status, "document_type": doc.document_type,
        "created_at": doc.created_at.isoformat(), "seconds": doc.seconds, "error": doc.error,
        "problems": len(doc.problems or []),
        "vendor_name": inv.vendor_name if inv else None, "invoice_number": inv.invoice_number if inv else None,
        "invoice_date": inv.invoice_date.isoformat() if inv and inv.invoice_date else None,
        "currency": inv.currency if inv else None, "total": _num(inv.total) if inv else None,
    }


def detail(doc: Document) -> dict[str, Any]:
    out = summary(doc) | {
        "content_type": doc.content_type, "size": doc.size, "pages": doc.pages, "text_method": doc.text_method,
        "text": doc.text, "model": doc.model, "model_calls": doc.model_calls, "tokens_in": doc.tokens_in,
        "tokens_out": doc.tokens_out, "steps": doc.steps or [], "problem_list": doc.problems or [],
        "warnings": doc.warnings or [], "fields": None, "line_items": [],
    }
    inv = doc.invoice
    if inv is not None:
        values = {"vendor_name": inv.vendor_name, "vendor_vat_id": inv.vendor_vat_id,
                  "vendor_bank_account": inv.vendor_bank_account,
                  "invoice_number": inv.invoice_number, "po_number": inv.po_number, "currency": inv.currency,
                  "invoice_date": inv.invoice_date.isoformat() if inv.invoice_date else None,
                  "due_date": inv.due_date.isoformat() if inv.due_date else None,
                  "subtotal": _num(inv.subtotal), "tax_amount": _num(inv.tax_amount), "total": _num(inv.total)}
        out["fields"] = {n: {"value": values[n], **(inv.details or {}).get(n, {})} for n in FIELD_NAMES}
        out["line_items"] = [{"position": li.position, "description": li.description, "quantity": _qty(li.quantity),
                              "unit_price": _num(li.unit_price), "amount": _num(li.amount)} for li in inv.line_items]
    return out


def sample_files() -> list[Path]:
    """One invoice of each layout and format from the labelled dataset."""
    labels = SAMPLES_DIR / "labels.jsonl"
    if not labels.exists():
        return []
    import json

    seen: set[tuple[str, str]] = set()
    picks: list[Path] = []
    for line in labels.read_text().splitlines():
        row = json.loads(line)
        key = (row.get("template", ""), row.get("format", ""))
        if row.get("doc_type") == "invoice" and row.get("tags") == ["clean"] and key not in seen:
            seen.add(key)
            picks.append(SAMPLES_DIR / "docs" / row["file"])
    return [p for p in picks if p.exists()][:12]


def create_app(settings: Settings | None = None, docflow: DocFlow | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.docflow = docflow or DocFlow(settings)
        resumed = app.state.docflow.resume()
        if resumed:
            log.info("resumed %s documents", resumed)
        yield
        app.state.docflow.shutdown()

    app = FastAPI(title="DocFlow", version=__version__, lifespan=lifespan)

    def flow() -> DocFlow:
        return app.state.docflow

    def load(doc_id: str) -> Document:
        try:
            return flow().get(doc_id)
        except KeyError:
            raise HTTPException(404, "No such document") from None

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        model_ok, error = False, None
        try:
            headers = {"authorization": f"Bearer {settings.model_api_key}"} if settings.model_api_key else {}
            r = httpx.get(settings.model_base_url.rstrip("/") + "/models", headers=headers, timeout=3)
            model_ok = r.status_code < 400
            error = None if model_ok else f"HTTP {r.status_code}"
        except httpx.HTTPError as exc:
            error = f"can't reach {settings.model_base_url}: {type(exc).__name__}"
        return {"version": __version__, "model": settings.model, "model_reachable": model_ok, "model_error": error,
                "max_revisions": settings.max_revisions, "page_images": settings.send_page_images,
                "demo": settings.demo, "max_documents": settings.max_documents,
                "max_upload_mb": settings.max_upload_mb}

    def _queue(data: bytes, filename: str) -> dict[str, Any]:
        try:
            doc = flow().add(data, filename)
        except UploadError as exc:
            return {"filename": filename, "error": exc.message, "error_code": exc.code}
        except LimitReached as exc:
            raise HTTPException(409, str(exc)) from None
        flow().submit(doc.id)
        return summary(flow().get(doc.id))

    @app.post("/api/documents", status_code=202)
    async def upload(files: list[UploadFile] = File(...)) -> list[dict[str, Any]]:  # noqa: B008
        if not files:
            raise HTTPException(400, "No files")
        limit = settings.max_upload_mb * 1024 * 1024
        return [_queue(await f.read(limit + 1), f.filename or "upload") for f in files[:50]]

    @app.get("/api/documents")
    def list_documents(status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with flow().db.session() as s:
            q = select(Document).order_by(Document.created_at.desc()).limit(min(limit, 1000))
            if status:
                q = q.where(Document.status == status)
            return [summary(d) for d in s.scalars(q)]

    @app.get("/api/documents/{doc_id}")
    def get_document(doc_id: str) -> dict[str, Any]:
        return detail(load(doc_id))

    @app.get("/api/documents/{doc_id}/file")
    def get_file(doc_id: str) -> Response:
        doc = load(doc_id)
        media = doc.content_type if doc.content_type in INLINE_TYPES else "text/plain; charset=utf-8"
        return FileResponse(flow().file_path(doc), media_type=media,
                            headers={"content-disposition": f'inline; filename="{doc.id}"',
                                     "x-content-type-options": "nosniff"})

    @app.get("/api/documents/{doc_id}/page/{page}.png")
    def get_page(doc_id: str, page: int) -> Response:
        """A page as an image, for the preview (every browser shows a PNG; not all show PDFs inline)."""
        doc = load(doc_id)
        if doc.content_type != "application/pdf" and not doc.content_type.startswith("image/"):
            raise HTTPException(404, "This document has no pages to show")
        images = page_images(flow().file_path(doc).read_bytes(), doc.content_type, 110, page, max_side=1600)
        if page < 1 or len(images) < page:
            raise HTTPException(404, "No such page")
        return Response(images[page - 1], media_type="image/png", headers={"cache-control": "max-age=3600"})

    @app.post("/api/documents/{doc_id}/reprocess", status_code=202)
    def reprocess(doc_id: str) -> dict[str, Any]:
        load(doc_id)
        with flow().db.session() as s:
            s.get(Document, doc_id).status = "queued"
        flow().submit(doc_id)
        return summary(flow().get(doc_id))

    @app.delete("/api/documents/{doc_id}", status_code=204)
    def delete(doc_id: str) -> Response:
        if settings.demo:
            raise HTTPException(403, "Deleting is turned off in the demo")
        doc = load(doc_id)
        with flow().db.session() as s:
            s.delete(s.get(Document, doc_id))
        flow().file_path(doc).unlink(missing_ok=True)
        return Response(status_code=204)

    def _csv(header: list[str], rows: list[list[Any]], name: str) -> Response:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(header)
        writer.writerows(rows)
        return Response(buf.getvalue(), media_type="text/csv",
                        headers={"content-disposition": f'attachment; filename="{name}"'})

    @app.get("/api/export/invoices.csv")
    def export_invoices() -> Response:
        cols = ["document_id", *FIELD_NAMES]
        with flow().db.session() as s:
            rows = [[inv.document_id, *[getattr(inv, c) for c in FIELD_NAMES]] for inv in s.scalars(select(Invoice))]
        return _csv(cols, rows, "invoices.csv")

    @app.get("/api/export/line_items.csv")
    def export_line_items() -> Response:
        with flow().db.session() as s:
            rows = [[li.invoice.document_id, li.position, li.description, li.quantity, li.unit_price, li.amount]
                    for li in s.scalars(select(LineItemRow).order_by(LineItemRow.invoice_id, LineItemRow.position))]
        return _csv(["document_id", "position", "description", "quantity", "unit_price", "amount"], rows,
                    "line_items.csv")

    @app.get("/api/samples")
    def samples() -> list[str]:
        return [p.name for p in sample_files()]

    @app.post("/api/samples/{name}", status_code=202)
    def add_sample(name: str) -> dict[str, Any]:
        path = next((p for p in sample_files() if p.name == name), None)
        if path is None:
            raise HTTPException(404, "No such sample")
        return _queue(path.read_bytes(), path.name)

    if (UI_DIST / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=UI_DIST / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def ui(path: str) -> HTMLResponse:
            if path.startswith("api/"):
                raise HTTPException(404)
            return HTMLResponse((UI_DIST / "index.html").read_text())

    return app
