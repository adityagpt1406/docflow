"""Document ingestion, listing, detail and the human-review actions."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError

from docflow.api.schemas import (
    ApproveRequest,
    CorrectionRequest,
    DocumentDetail,
    DocumentList,
    RejectRequest,
    UploadResponse,
    UploadResult,
    detail,
    summary,
)
from docflow.api.security import Principal, require
from docflow.ingest.validation import RejectedUploadError
from docflow.models import AuditEvent, DocStatus, Document, Extraction, Job
from docflow.observability import UPLOADS_REJECTED
from docflow.review import save_corrections
from docflow.services import approve_document, ingest_bytes, latest_extraction, reject_document, reprocess_document

router = APIRouter(prefix="/api", tags=["documents"])


def _components(request: Request):
    return request.app.state.components


def _load(session, doc_id: str) -> Document:
    doc = session.get(Document, doc_id)
    if doc is None:
        raise HTTPException(404, "Document not found")
    return doc


def _detail(session, doc: Document) -> dict:
    latest = latest_extraction(session, doc.id)
    model = session.scalar(select(Extraction).where(Extraction.document_id == doc.id, Extraction.source == "model")
                           .order_by(Extraction.version.desc()).limit(1))
    audit = session.scalars(select(AuditEvent).where(AuditEvent.document_id == doc.id)
                            .order_by(AuditEvent.id.desc()).limit(200)).all()
    jobs = session.scalars(select(Job).where(Job.document_id == doc.id).order_by(Job.created_at)).all()
    return detail(doc, latest, model, list(audit), list(jobs))


@router.post("/documents", response_model=UploadResponse, status_code=202)
def upload_documents(request: Request, files: list[UploadFile] = File(...),
                     principal: Principal = Depends(require("ingest"))) -> dict:
    c = _components(request)
    if not request.app.state.rate_limiter.allow(principal.name, cost=len(files)):
        raise HTTPException(429, "Upload rate limit reached; try again in a minute", headers={"Retry-After": "60"})
    results: list[UploadResult] = []
    cap = c.settings.max_documents
    stored = 0
    if cap:
        with c.db.session() as session:
            stored = session.scalar(select(func.count(Document.id))) or 0
    for upload in files:
        data = upload.file.read(c.settings.max_upload_bytes + 1)
        name = upload.filename or "upload"
        if cap and stored >= cap:
            UPLOADS_REJECTED.labels("storage_full").inc()
            results.append(UploadResult(filename=name, accepted=False, error_code="storage_full",
                                        message=f"This instance holds at most {cap} documents, and it is full."))
            continue
        try:
            with c.db.session() as session:
                doc, created = ingest_bytes(session, c.storage, c.queue, c.settings, data, name, principal.name)
                results.append(UploadResult(filename=doc.filename, accepted=True, document_id=doc.id,
                                            duplicate=not created))
                stored += created
        except RejectedUploadError as exc:
            UPLOADS_REJECTED.labels(exc.code).inc()
            results.append(UploadResult(filename=name, accepted=False, error_code=exc.code, message=exc.message))
        except IntegrityError:  # same file uploaded concurrently: return the winner
            with c.db.session() as session:
                from docflow.ingest.validation import validate_upload

                info = validate_upload(data, name, c.settings.max_upload_bytes, c.settings.max_pages)
                doc = session.scalar(select(Document).where(Document.sha256 == info.sha256))
                results.append(UploadResult(filename=name, accepted=True, document_id=doc.id if doc else None,
                                            duplicate=True))
    return {"results": results}


@router.get("/documents", response_model=DocumentList)
def list_documents(request: Request, status: str | None = None, q: str | None = Query(default=None, max_length=100),
                   sort: str = "newest", limit: int = Query(default=50, ge=1, le=200), offset: int = Query(0, ge=0),
                   _: Principal = Depends(require("read"))) -> dict:
    c = _components(request)
    stmt = select(Document)
    if status:
        statuses = [s for s in status.split(",") if s in DocStatus.ALL]
        stmt = stmt.where(Document.status.in_(statuses))
    if q:
        like = f"%{q.strip()}%"
        stmt = stmt.where(or_(Document.filename.ilike(like), Document.vendor_name.ilike(like),
                              Document.invoice_number.ilike(like)))
    order = {
        "newest": [Document.created_at.desc()],
        "oldest": [Document.created_at.asc()],
        "priority": [Document.priority.desc(), Document.created_at.asc()],
        "confidence": [Document.confidence.asc()],
    }.get(sort, [Document.created_at.desc()])
    with c.db.session() as session:
        total = session.scalar(select(func.count()).select_from(stmt.subquery())) or 0
        docs = session.scalars(stmt.order_by(*order).limit(limit).offset(offset)).all()
        return {"items": [summary(d) for d in docs], "total": total}


@router.get("/documents/{doc_id}", response_model=DocumentDetail)
def get_document(request: Request, doc_id: str, _: Principal = Depends(require("read"))) -> dict:
    with _components(request).db.session() as session:
        return _detail(session, _load(session, doc_id))


@router.get("/documents/{doc_id}/file")
def get_document_file(request: Request, doc_id: str, _: Principal = Depends(require("read"))) -> Response:
    c = _components(request)
    with c.db.session() as session:
        doc = _load(session, doc_id)
        data = c.storage.get(doc.storage_key)
        content_type = doc.content_type if doc.content_type.startswith(("application/pdf", "image/")) \
            else "text/plain; charset=utf-8"  # never let the browser render uploaded HTML
        headers = {"Content-Disposition": f'inline; filename="{doc.filename}"', "Cache-Control": "private, no-store"}
        return Response(content=data, media_type=content_type, headers=headers)


@router.put("/documents/{doc_id}/fields", response_model=DocumentDetail)
def correct_fields(request: Request, doc_id: str, body: CorrectionRequest,
                   principal: Principal = Depends(require("review"))) -> dict:
    c = _components(request)
    with c.db.session() as session:
        doc = _load(session, doc_id)
        save_corrections(session, c.settings, doc, principal.name, body.fields, body.line_items, body.base_version)
        session.flush()
        return _detail(session, doc)


@router.post("/documents/{doc_id}/approve", response_model=DocumentDetail)
def approve(request: Request, doc_id: str, body: ApproveRequest | None = None,
            principal: Principal = Depends(require("review"))) -> dict:
    c = _components(request)
    with c.db.session() as session:
        doc = _load(session, doc_id)
        approve_document(session, c.queue, doc, principal.name,
                         override_reason=body.override_reason if body else None)
        session.flush()
        return _detail(session, doc)


@router.post("/documents/{doc_id}/reject", response_model=DocumentDetail)
def reject(request: Request, doc_id: str, body: RejectRequest,
           principal: Principal = Depends(require("review"))) -> dict:
    c = _components(request)
    with c.db.session() as session:
        doc = _load(session, doc_id)
        reject_document(session, doc, principal.name, body.reason)
        session.flush()
        return _detail(session, doc)


@router.post("/documents/{doc_id}/reprocess", response_model=DocumentDetail)
def reprocess(request: Request, doc_id: str, principal: Principal = Depends(require("admin"))) -> dict:
    c = _components(request)
    with c.db.session() as session:
        doc = _load(session, doc_id)
        reprocess_document(session, c.queue, doc, principal.name)
        session.flush()
        return _detail(session, doc)
