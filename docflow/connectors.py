"""Export connectors: deliver approved invoices to the system of record (ERP/AP).

Delivery is at-least-once (job retries) with an idempotency key, which gives exactly-once
*effect* as long as the receiver honours the key. Webhook payloads are HMAC-SHA256 signed over
``timestamp.body`` so receivers can authenticate them and reject replays.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

from docflow.config import Settings
from docflow.models import Document

RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}


class ExportError(Exception):
    def __init__(self, message: str, retryable: bool):
        super().__init__(message)
        self.retryable = retryable


@dataclass
class ExportResult:
    external_id: str


class Connector(Protocol):
    name: str

    def send(self, payload: dict[str, Any], idempotency_key: str) -> ExportResult: ...


def build_export_payload(doc: Document, data: dict[str, Any]) -> dict[str, Any]:
    fields = {name: (fv or {}).get("value") for name, fv in data.get("fields", {}).items()}
    return {
        "schema": "docflow.invoice.v1",
        "document_id": doc.id,
        "source_sha256": doc.sha256,
        "vendor": {"id": doc.vendor_id, "name": fields.get("vendor_name"), "vat_id": fields.get("vendor_vat_id"),
                   "iban": fields.get("vendor_iban")},
        "invoice_number": fields.get("invoice_number"),
        "invoice_date": fields.get("invoice_date"),
        "due_date": fields.get("due_date"),
        "po_number": fields.get("po_number"),
        "currency": fields.get("currency"),
        "subtotal": fields.get("subtotal"),
        "tax_amount": fields.get("tax_amount"),
        "total": fields.get("total"),
        "line_items": [
            {k: li.get(k) for k in ("description", "quantity", "unit_price", "amount")}
            for li in data.get("line_items", [])
        ],
        "approval": {"by": doc.reviewed_by or "auto", "at": doc.reviewed_at.isoformat() if doc.reviewed_at else None},
    }


def sign(secret: str, timestamp: str, body: bytes) -> str:
    return hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()


def verify_signature(secret: str, timestamp: str | None, body: bytes, signature: str | None,
                     tolerance_s: int = 300, now: float | None = None) -> bool:
    if not timestamp or not signature or not signature.startswith("sha256="):
        return False
    try:
        age = abs((now if now is not None else time.time()) - int(timestamp))
    except ValueError:
        return False
    if age > tolerance_s:
        return False  # replay protection
    return hmac.compare_digest(sign(secret, timestamp, body), signature.removeprefix("sha256="))


class FileConnector:
    """Writes one JSON file per invoice (idempotent by construction). Good for SFTP/batch ERPs."""

    name = "file"

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def send(self, payload: dict[str, Any], idempotency_key: str) -> ExportResult:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", idempotency_key)
        path = self.directory / f"{safe}.json"
        external_id = "FILE-" + hashlib.sha256(idempotency_key.encode()).hexdigest()[:12].upper()
        if not path.exists():
            fd, tmp = tempfile.mkstemp(dir=self.directory)
            with os.fdopen(fd, "w") as fh:
                json.dump({"external_id": external_id, **payload}, fh, indent=2, sort_keys=True)
            os.replace(tmp, path)
        return ExportResult(external_id)


class WebhookConnector:
    name = "webhook"

    def __init__(self, url: str, secret: str, timeout_s: float = 15.0, client: httpx.Client | None = None,
                 clock: Callable[[], float] = time.time):
        self.url = url
        self.secret = secret
        self.client = client or httpx.Client(timeout=timeout_s)
        self.clock = clock

    def send(self, payload: dict[str, Any], idempotency_key: str) -> ExportResult:
        body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        timestamp = str(int(self.clock()))
        headers = {
            "content-type": "application/json",
            "idempotency-key": idempotency_key,
            "x-docflow-timestamp": timestamp,
            "x-docflow-signature": "sha256=" + sign(self.secret, timestamp, body),
        }
        try:
            response = self.client.post(self.url, content=body, headers=headers)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise ExportError(f"delivery failed: {exc}", retryable=True) from exc
        if response.status_code >= 400:
            raise ExportError(f"receiver returned HTTP {response.status_code}: {response.text[:200]}",
                              retryable=response.status_code in RETRYABLE_STATUS)
        try:
            external_id = str(response.json()["id"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ExportError("receiver response has no 'id'", retryable=False) from exc
        return ExportResult(external_id)


def build_connector(settings: Settings, client: httpx.Client | None = None) -> Connector:
    if settings.export_connector == "webhook":
        return WebhookConnector(settings.webhook_url, settings.webhook_secret.get_secret_value(),
                                settings.webhook_timeout_s, client=client)
    if settings.export_connector == "file":
        return FileConnector(settings.export_dir)
    raise ValueError(f"Unknown DOCFLOW_EXPORT_CONNECTOR '{settings.export_connector}'")
