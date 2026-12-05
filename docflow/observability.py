"""Structured logging with PII redaction, request/document correlation IDs and Prometheus metrics."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from typing import Any

from prometheus_client import Counter, Gauge, Histogram

from docflow.guardrails.pii import redact

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)
document_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("document_id", default=None)

_RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime"}


class RedactingFilter(logging.Filter):
    """Scrubs IBANs, card numbers, SSNs and e-mail addresses from every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = None
        for key, value in list(record.__dict__.items()):
            if key not in _RESERVED and isinstance(value, str):
                setattr(record, key, redact(value))
        record.request_id = request_id_var.get()
        record.document_id = getattr(record, "document_id", None) or document_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and value is not None and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", json_logs: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(RedactingFilter())
    handler.setFormatter(
        JsonFormatter() if json_logs else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level.upper())
    for noisy in ("pdfminer", "httpx", "httpcore", "multipart"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------------------
# Prometheus metrics (scraped from GET /metrics)
# ---------------------------------------------------------------------------------------
DOCS_INGESTED = Counter("docflow_documents_ingested_total", "Accepted uploads")
UPLOADS_REJECTED = Counter("docflow_uploads_rejected_total", "Rejected uploads", ["reason"])
DOCS_ROUTED = Counter("docflow_documents_routed_total", "Routing decisions", ["route"])
REVIEW_REASONS = Counter("docflow_review_reasons_total", "Why documents were sent to review", ["reason"])
PROVIDER_CALLS = Counter("docflow_provider_calls_total", "Extractor calls", ["provider", "outcome"])
LLM_TOKENS = Counter("docflow_llm_tokens_total", "LLM tokens", ["provider", "direction"])
LLM_COST = Counter("docflow_llm_cost_usd_total", "LLM spend in USD", ["provider"])
STAGE_LATENCY = Histogram(
    "docflow_stage_latency_seconds",
    "Pipeline stage latency",
    ["stage"],
    buckets=(0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
JOBS_FINISHED = Counter("docflow_jobs_finished_total", "Job outcomes", ["kind", "outcome"])
QUEUE_DEPTH = Gauge("docflow_queue_depth", "Jobs by status", ["status"])
GUARDRAIL_HITS = Counter("docflow_guardrail_hits_total", "Guardrail activations", ["guardrail"])
