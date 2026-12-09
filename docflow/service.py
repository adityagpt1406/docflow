"""Putting it together: store an upload, run the agent on it, write the invoice tables."""

from __future__ import annotations

import logging
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from docflow.config import Settings
from docflow.db import Database, Document, Invoice, LineItemRow
from docflow.graph import build_agent, run_agent
from docflow.ingest import UploadError, content_type_of, extract_text, page_images, sha256
from docflow.model import ChatModel
from docflow.schema import Reading

log = logging.getLogger(__name__)


class LimitReached(Exception):
    pass


def _decimal(value: str | None) -> Decimal | None:
    try:
        return Decimal(value) if value is not None else None
    except InvalidOperation:
        return None


def _date(value: str | None) -> date | None:
    try:
        return date.fromisoformat(value) if value else None
    except ValueError:
        return None


class DocFlow:
    def __init__(self, settings: Settings, model: ChatModel | None = None):
        self.settings = settings
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.files = settings.data_dir / "files"
        self.files.mkdir(exist_ok=True)
        self.db = Database(settings.database_url)
        self.db.create_all()
        self.model = model or ChatModel(settings)
        self.agent = build_agent(self.model, settings)
        self._pool: ThreadPoolExecutor | None = None

    # -- intake ------------------------------------------------------------------------------------------------
    def add(self, data: bytes, filename: str) -> Document:
        """Store a file and queue it. Raises UploadError for files we can't read, LimitReached when full."""
        content_type = content_type_of(data, filename, self.settings.max_upload_mb * 1024 * 1024)
        with self.db.session() as s:
            if self.settings.max_documents and s.query(Document).count() >= self.settings.max_documents:
                raise LimitReached(f"This instance holds at most {self.settings.max_documents} documents")
            doc = Document(filename=Path(filename).name[:255] or "upload", content_type=content_type,
                           sha256=sha256(data), size=len(data))
            s.add(doc)
            s.flush()
            (self.files / doc.id).write_bytes(data)
            return doc

    def file_path(self, doc: Document) -> Path:
        return self.files / doc.id

    # -- processing ---------------------------------------------------------------------------------------------
    def process(self, doc_id: str) -> Document:
        with self.db.session() as s:
            doc = s.get(Document, doc_id)
            if doc is None:
                raise KeyError(doc_id)
            doc.status, doc.error = "processing", None
            content_type = doc.content_type
        data = (self.files / doc_id).read_bytes()
        try:
            extracted = extract_text(data, content_type)
            images = (page_images(data, content_type, self.settings.page_image_dpi, self.settings.max_page_images,
                                  self.settings.page_image_max_side) if self.settings.send_page_images else [])
            if not extracted.text.strip() and not images:
                raise UploadError("no_content", "No text or page image could be read from this file "
                                  "(for scans and photos, install Tesseract or use a vision model)")
            state = run_agent(self.agent, extracted.text, images, extracted.scanned)
        except Exception as exc:  # the document fails; the service keeps going
            log.warning("document failed", extra={"document_id": doc_id, "error": str(exc)[:300]})
            log.debug(traceback.format_exc())
            with self.db.session() as s:
                doc = s.get(Document, doc_id)
                doc.status, doc.error = "failed", str(exc)[:1000]
                doc.processed_at = datetime.now(UTC)
            return self.get(doc_id)
        with self.db.session() as s:
            doc = s.get(Document, doc_id)
            best: Reading = state["best"]
            doc.text, doc.text_method, doc.pages = extracted.text, extracted.method, extracted.pages
            doc.status, doc.document_type = state["status"], best.document_type
            doc.model, doc.seconds = self.model.name, state["seconds"]
            doc.model_calls = state["usage"].calls
            doc.tokens_in, doc.tokens_out = state["usage"].input_tokens, state["usage"].output_tokens
            doc.steps = state["steps"]
            doc.problems = [p.to_dict() for p in state["problems"]] if state["status"] != "not_invoice" else []
            doc.warnings = [*extracted.warnings, *best.warnings]
            doc.processed_at = datetime.now(UTC)
            if doc.invoice is not None:
                s.delete(doc.invoice)
                s.flush()
            if state["status"] != "not_invoice":
                doc.invoice = self._invoice_row(best)
        return self.get(doc_id)

    @staticmethod
    def _invoice_row(r: Reading) -> Invoice:
        v = r.values()
        invoice = Invoice(
            vendor_name=v["vendor_name"], vendor_vat_id=v["vendor_vat_id"],
            vendor_bank_account=v["vendor_bank_account"],
            invoice_number=v["invoice_number"], invoice_date=_date(v["invoice_date"]), due_date=_date(v["due_date"]),
            po_number=v["po_number"], currency=v["currency"], subtotal=_decimal(v["subtotal"]),
            tax_amount=_decimal(v["tax_amount"]), total=_decimal(v["total"]),
            details={name: {"printed": fv.raw, "confidence": round(fv.confidence, 3),
                            "evidence": fv.evidence.model_dump() if fv.evidence else None}
                     for name, fv in r.fields.items()})
        invoice.line_items = [
            LineItemRow(position=i, description=li.description, quantity=_decimal(li.quantity),
                        unit_price=_decimal(li.unit_price), amount=_decimal(li.amount))
            for i, li in enumerate(r.line_items, 1)]
        return invoice

    def process_file(self, data: bytes, filename: str) -> Document:
        """Add and process synchronously (CLI and evals)."""
        return self.process(self.add(data, filename).id)

    # -- background processing for the API ------------------------------------------------------------------
    def submit(self, doc_id: str) -> Future:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=max(1, self.settings.workers), thread_name_prefix="docflow")
        return self._pool.submit(self.process, doc_id)

    def resume(self) -> int:
        """Queue again whatever was waiting or half-done when the app stopped."""
        with self.db.session() as s:
            ids = [d.id for d in s.query(Document).filter(Document.status.in_(("queued", "processing")))]
        for doc_id in ids:
            self.submit(doc_id)
        return len(ids)

    def shutdown(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)

    def get(self, doc_id: str) -> Document:
        with self.db.session() as s:
            doc = s.get(Document, doc_id)
            if doc is None:
                raise KeyError(doc_id)
            if doc.invoice is not None:
                _ = doc.invoice.line_items  # load before the session closes
            return doc
