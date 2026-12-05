"""Domain operations shared by the API, the worker and the eval harness."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from docflow.config import Settings
from docflow.ingest.validation import validate_upload
from docflow.models import AuditEvent, DocStatus, Document, Extraction, PurchaseOrder, utcnow
from docflow.observability import DOCS_INGESTED
from docflow.queue import JobQueue
from docflow.storage import LocalStorage


class DomainError(Exception):
    status_code = 400
    code = "domain_error"

    def __init__(self, message: str, details: Any = None):
        super().__init__(message)
        self.message = message
        self.details = details


class InvalidStateError(DomainError):
    status_code = 409
    code = "invalid_state"


class VersionConflictError(DomainError):
    status_code = 409
    code = "version_conflict"


class BlockingIssuesError(DomainError):
    status_code = 422
    code = "blocking_issues"


def audit(session: Session, document_id: str | None, actor: str, action: str,
          details: dict[str, Any] | None = None) -> None:
    session.add(AuditEvent(document_id=document_id, actor=actor, action=action, details=details or {}))


def ingest_bytes(session: Session, storage: LocalStorage, queue: JobQueue, settings: Settings, data: bytes,
                 filename: str | None, uploaded_by: str) -> tuple[Document, bool]:
    """Validate, store and enqueue an upload. Returns (document, created). Re-uploads are idempotent."""
    info = validate_upload(data, filename, settings.max_upload_bytes, settings.max_pages)
    existing = session.scalar(select(Document).where(Document.sha256 == info.sha256))
    if existing is not None:
        return existing, False
    key = storage.key_for(info.sha256, info.content_type)
    storage.put(key, data)
    doc = Document(filename=info.filename, content_type=info.content_type, sha256=info.sha256,
                   size_bytes=info.size, storage_key=key, page_count=info.page_count, flags=dict(info.flags),
                   uploaded_by=uploaded_by, status=DocStatus.RECEIVED, issues=[], route_reasons=[],
                   stage_timings={})
    session.add(doc)
    session.flush()
    queue.enqueue(session, "process", doc.id, idempotency_key=f"process:{doc.id}:0")
    audit(session, doc.id, uploaded_by, "uploaded",
          {"filename": info.filename, "content_type": info.content_type, "size": info.size})
    DOCS_INGESTED.inc()
    return doc, True


def latest_extraction(session: Session, document_id: str) -> Extraction | None:
    return session.scalar(select(Extraction).where(Extraction.document_id == document_id)
                          .order_by(Extraction.version.desc()).limit(1))


def _consume_po(session: Session, doc: Document) -> None:
    ext = latest_extraction(session, doc.id)
    po_number = ((ext.data.get("fields") or {}).get("po_number") or {}).get("value") if ext else None
    if not po_number or doc.total is None:
        return
    stmt = select(PurchaseOrder).where(PurchaseOrder.po_number == po_number)
    if session.get_bind().dialect.name == "postgresql":
        stmt = stmt.with_for_update()
    po = session.scalar(stmt)
    if po is not None and po.vendor_id == doc.vendor_id:
        po.invoiced_amount = Decimal(po.invoiced_amount or 0) + Decimal(doc.total)


def approve_document(session: Session, queue: JobQueue, doc: Document, actor: str, system: bool = False,
                     override_reason: str | None = None) -> None:
    if not system and doc.status != DocStatus.NEEDS_REVIEW:
        raise InvalidStateError(f"Only documents in review can be approved (status is {doc.status})")
    blocking = [i for i in (doc.issues or []) if i.get("severity") == "error"]
    if blocking and not (override_reason and override_reason.strip()):
        raise BlockingIssuesError("Resolve the blocking issues or give an override reason",
                                  [i["code"] for i in blocking])
    doc.status = DocStatus.APPROVED
    if not system:
        doc.reviewed_by = actor
        doc.reviewed_at = utcnow()
    _consume_po(session, doc)
    queue.enqueue(session, "export", doc.id, idempotency_key=f"export:{doc.id}:v{doc.current_version}")
    audit(session, doc.id, actor, "auto_approved" if system else "approved",
          {"override_reason": override_reason, "overridden_issues": [i["code"] for i in blocking]}
          if blocking else {})


def reject_document(session: Session, doc: Document, actor: str, reason: str) -> None:
    if doc.status not in (DocStatus.NEEDS_REVIEW, DocStatus.FAILED):
        raise InvalidStateError(f"Only documents in review can be rejected (status is {doc.status})")
    if not reason.strip():
        raise DomainError("A rejection reason is required")
    doc.status = DocStatus.REJECTED
    doc.reviewed_by = actor
    doc.reviewed_at = utcnow()
    audit(session, doc.id, actor, "rejected", {"reason": reason.strip()[:500]})


def reprocess_document(session: Session, queue: JobQueue, doc: Document, actor: str) -> None:
    if doc.status not in (DocStatus.NEEDS_REVIEW, DocStatus.FAILED):
        raise InvalidStateError(f"Only documents in review or failed can be reprocessed (status is {doc.status})")
    doc.status = DocStatus.RECEIVED
    n = len(session.scalars(select(AuditEvent.id).where(AuditEvent.document_id == doc.id,
                                                        AuditEvent.action == "reprocess_requested")).all())
    queue.enqueue(session, "process", doc.id, idempotency_key=f"process:{doc.id}:{n + 1}")
    audit(session, doc.id, actor, "reprocess_requested", {})
