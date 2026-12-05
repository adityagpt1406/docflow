"""API response models and serialisers."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, Field, PlainSerializer

from docflow.models import AuditEvent, Document, Extraction, Job

UtcDatetime = Annotated[datetime, PlainSerializer(lambda d: d.isoformat(timespec="seconds") + "Z", return_type=str)]


class DocumentSummary(BaseModel):
    id: str
    filename: str
    status: str
    doc_type: str | None
    vendor_name: str | None
    invoice_number: str | None
    invoice_date: str | None
    currency: str | None
    total: str | None
    confidence: float | None
    route: str | None
    would_route: str | None
    route_reasons: list[str]
    priority: float
    error_count: int
    warning_count: int
    provider: str | None
    cost_usd: float
    latency_ms: int | None
    created_at: UtcDatetime
    processed_at: UtcDatetime | None
    error: str | None


class DocumentList(BaseModel):
    items: list[DocumentSummary]
    total: int


class AuditOut(BaseModel):
    id: int
    actor: str
    action: str
    details: dict[str, Any]
    created_at: UtcDatetime


class JobOut(BaseModel):
    id: str
    kind: str
    document_id: str | None
    status: str
    attempts: int
    max_attempts: int
    last_error: str | None
    run_after: UtcDatetime
    created_at: UtcDatetime
    finished_at: UtcDatetime | None


class ExtractionOut(BaseModel):
    version: int
    source: str
    created_by: str
    created_at: UtcDatetime
    data: dict[str, Any]


class DocumentDetail(DocumentSummary):
    content_type: str
    size_bytes: int
    page_count: int | None
    text: str | None
    text_method: str | None
    issues: list[dict[str, Any]]
    flags: dict[str, Any]
    stage_timings: dict[str, float]
    tokens_in: int
    tokens_out: int
    current_version: int
    reviewed_by: str | None
    reviewed_at: UtcDatetime | None
    exported_at: UtcDatetime | None
    external_id: str | None
    extraction: ExtractionOut | None
    model_extraction: ExtractionOut | None
    audit: list[AuditOut] = Field(default_factory=list)
    jobs: list[JobOut] = Field(default_factory=list)


class UploadResult(BaseModel):
    filename: str
    accepted: bool
    document_id: str | None = None
    duplicate: bool = False
    error_code: str | None = None
    message: str | None = None


class UploadResponse(BaseModel):
    results: list[UploadResult]


class CorrectionRequest(BaseModel):
    base_version: int
    fields: dict[str, str | None] = Field(default_factory=dict)
    line_items: list[dict[str, Any]] | None = None


class ApproveRequest(BaseModel):
    override_reason: str | None = Field(default=None, max_length=500)


class RejectRequest(BaseModel):
    reason: str = Field(min_length=1, max_length=500)


def summary(doc: Document) -> dict[str, Any]:
    issues = doc.issues or []
    return {
        "id": doc.id, "filename": doc.filename, "status": doc.status, "doc_type": doc.doc_type,
        "vendor_name": doc.vendor_name, "invoice_number": doc.invoice_number, "invoice_date": doc.invoice_date,
        "currency": doc.currency, "total": f"{doc.total:.2f}" if doc.total is not None else None,
        "confidence": doc.confidence, "route": doc.route, "would_route": doc.would_route,
        "route_reasons": doc.route_reasons or [], "priority": doc.priority or 0.0,
        "error_count": sum(i.get("severity") == "error" for i in issues),
        "warning_count": sum(i.get("severity") == "warning" for i in issues),
        "provider": doc.provider, "cost_usd": doc.cost_usd or 0.0, "latency_ms": doc.latency_ms,
        "created_at": doc.created_at, "processed_at": doc.processed_at, "error": doc.error,
    }


def extraction_out(ext: Extraction | None) -> dict[str, Any] | None:
    if ext is None:
        return None
    return {"version": ext.version, "source": ext.source, "created_by": ext.created_by,
            "created_at": ext.created_at, "data": ext.data}


def detail(doc: Document, latest: Extraction | None, model: Extraction | None, audit: list[AuditEvent],
           jobs: list[Job]) -> dict[str, Any]:
    out = summary(doc)
    out.update({
        "content_type": doc.content_type, "size_bytes": doc.size_bytes, "page_count": doc.page_count,
        "text": doc.text, "text_method": doc.text_method, "issues": doc.issues or [], "flags": doc.flags or {},
        "stage_timings": doc.stage_timings or {}, "tokens_in": doc.tokens_in or 0, "tokens_out": doc.tokens_out or 0,
        "current_version": doc.current_version, "reviewed_by": doc.reviewed_by, "reviewed_at": doc.reviewed_at,
        "exported_at": doc.exported_at, "external_id": doc.external_id,
        "extraction": extraction_out(latest), "model_extraction": extraction_out(model),
        "audit": [{"id": a.id, "actor": a.actor, "action": a.action, "details": a.details or {},
                   "created_at": a.created_at} for a in audit],
        "jobs": [job_out(j) for j in jobs],
    })
    return out


def job_out(job: Job) -> dict[str, Any]:
    return {"id": job.id, "kind": job.kind, "document_id": job.document_id, "status": job.status,
            "attempts": job.attempts, "max_attempts": job.max_attempts, "last_error": job.last_error,
            "run_after": job.run_after, "created_at": job.created_at, "finished_at": job.finished_at}
