"""Background worker: claims jobs, runs the pipeline or an export, retries, dead-letters.

Run several processes for throughput (`docker compose up --scale worker=4`); the queue's claim
protocol guarantees each job runs on exactly one worker at a time.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import threading
from typing import Any

from sqlalchemy.orm import Session

from docflow.config import get_settings
from docflow.connectors import build_export_payload
from docflow.container import Components, build_components
from docflow.extraction.base import AllProvidersFailedError
from docflow.models import DocStatus, Document, ExportRecord, Job, utcnow
from docflow.observability import JOBS_FINISHED, QUEUE_DEPTH, configure_logging, document_id_var
from docflow.services import audit, latest_extraction

log = logging.getLogger(__name__)


class PermanentJobError(Exception):
    retryable = False


class Worker:
    def __init__(self, components: Components, worker_id: str | None = None):
        self.c = components
        self.worker_id = worker_id or f"{socket.gethostname()}:{os.getpid()}"

    # -- job handlers ------------------------------------------------------------------
    def handle_process(self, session: Session, job: Job) -> None:
        doc = session.get(Document, job.document_id)
        if doc is None:
            raise PermanentJobError("document no longer exists")
        if doc.status not in (DocStatus.RECEIVED, DocStatus.PROCESSING, DocStatus.FAILED):
            log.info("document already processed; skipping", extra={"document_id": doc.id})
            return
        self.c.pipeline.process(session, doc)

    def handle_export(self, session: Session, job: Job) -> None:
        doc = session.get(Document, job.document_id)
        if doc is None:
            raise PermanentJobError("document no longer exists")
        if doc.status == DocStatus.EXPORTED:
            return
        if doc.status != DocStatus.APPROVED:
            raise PermanentJobError(f"document is {doc.status}, not approved")
        key = job.idempotency_key or f"export:{doc.id}:v{doc.current_version}"
        connector = self.c.connector
        existing = session.query(ExportRecord).filter_by(connector=connector.name, idempotency_key=key).first()
        if existing is None:
            extraction = latest_extraction(session, doc.id)
            payload = build_export_payload(doc, extraction.data if extraction else {})
            result = connector.send(payload, key)  # ExportError carries .retryable
            existing = ExportRecord(document_id=doc.id, connector=connector.name, idempotency_key=key,
                                    external_id=result.external_id)
            session.add(existing)
        doc.status = DocStatus.EXPORTED
        doc.exported_at = utcnow()
        doc.external_id = existing.external_id
        audit(session, doc.id, "system", "exported", {"connector": connector.name, "external_id": existing.external_id})

    HANDLERS = {"process": "handle_process", "export": "handle_export"}

    # -- loop --------------------------------------------------------------------------
    def run_once(self) -> bool:
        with self.c.db.session() as session:
            job = self.c.queue.claim(session, self.worker_id)
            if job is None:
                return False
            job_id, kind, document_id = job.id, job.kind, job.document_id
            if kind == "process" and document_id:
                doc = session.get(Document, document_id)
                if doc is not None and doc.status in (DocStatus.RECEIVED, DocStatus.FAILED):
                    doc.status = DocStatus.PROCESSING
        token = document_id_var.set(document_id)
        try:
            with self.c.db.session() as session:
                job_row = session.get(Job, job_id)
                getattr(self, self.HANDLERS[kind])(session, job_row)
                self.c.queue.complete(session, job_row)
            JOBS_FINISHED.labels(kind, "succeeded").inc()
        except Exception as exc:  # noqa: BLE001 - every failure must be recorded on the job
            retryable = getattr(exc, "retryable", True)
            if isinstance(exc, AllProvidersFailedError):
                retryable = True
            log.exception("job failed", extra={"job_id": job_id, "kind": kind})
            with self.c.db.session() as session:
                job_row = session.get(Job, job_id)
                outcome = self.c.queue.fail(session, job_row, f"{type(exc).__name__}: {exc}", retryable)
                doc = session.get(Document, document_id) if document_id else None
                if doc is not None:
                    doc.error = f"{kind} failed: {exc}"[:2000]
                    if kind == "process":
                        doc.status = DocStatus.FAILED if outcome == "dead" else DocStatus.RECEIVED
                    audit(session, doc.id, "system", f"{kind}_failed",
                          {"outcome": outcome, "attempt": job_row.attempts, "error": str(exc)[:500]})
            JOBS_FINISHED.labels(kind, outcome).inc()
        finally:
            document_id_var.reset(token)
        return True

    def drain(self, max_jobs: int = 10_000) -> int:
        """Process until the queue is empty (tests, evals, one-off backfills)."""
        n = 0
        while n < max_jobs and self.run_once():
            n += 1
        return n

    def run_forever(self, stop: threading.Event) -> None:
        log.info("worker started", extra={"worker_id": self.worker_id})
        idle_ticks = 0
        while not stop.is_set():
            try:
                worked = self.run_once()
            except Exception:  # noqa: BLE001 - e.g. database briefly unavailable
                log.exception("worker loop error")
                worked = False
            if not worked:
                idle_ticks += 1
                if idle_ticks % 15 == 1:
                    self._update_gauges()
                stop.wait(self.c.settings.worker_poll_interval_s)
        log.info("worker stopped", extra={"worker_id": self.worker_id})

    def _update_gauges(self) -> None:
        try:
            with self.c.db.session() as session:
                for status, count in self.c.queue.stats(session).items():
                    QUEUE_DEPTH.labels(status).set(count)
        except Exception:  # noqa: BLE001
            log.debug("could not refresh queue gauges", exc_info=True)


def main(argv: Any = None) -> None:
    settings = get_settings()
    settings.assert_production_safe()
    configure_logging(settings.log_level, settings.log_json)
    components = build_components(settings)
    if settings.auto_create_schema:
        components.db.create_all()
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())  # finish the current job, then exit
    Worker(components).run_forever(stop)


if __name__ == "__main__":
    main()
