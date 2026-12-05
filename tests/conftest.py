"""Shared fixtures: an isolated database, storage and app per test, with deterministic time."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from docflow.api.app import create_app
from docflow.cli import seed_reference
from docflow.config import Settings
from docflow.container import Components, build_components
from docflow.worker import Worker

AS_OF = date(2026, 11, 15)
ADMIN = {"X-API-Key": "test-admin"}
REVIEWER = {"X-API-Key": "test-reviewer"}
INGEST = {"X-API-Key": "test-ingest"}

REFERENCE = {
    "vendors": [
        {"id": "V001", "name": "Northwind Office Supplies GmbH", "aliases": ["Northwind Office Supplies"],
         "country": "DE", "currency": "EUR", "vat_id": "DE287364519", "iban": "DE89370400440532013000"},
        {"id": "V002", "name": "Contoso Cloud Services Inc.", "aliases": ["Contoso Cloud"], "country": "US",
         "currency": "USD", "vat_id": "94-3170528", "iban": None},
    ],
    "purchase_orders": [
        {"po_number": "PO-4500012345", "vendor_id": "V001", "amount": "1000.00", "currency": "EUR"},
    ],
}


def invoice_text(**overrides: Any) -> str:
    """A clean, valid invoice from a known vendor; override any part to plant a problem."""
    v = {
        "vendor": "Northwind Office Supplies GmbH", "vat": "DE287364519", "number": "NW-1001",
        "date": "2026-11-02", "due": "2026-12-02", "po": "PO-4500012345",
        "items": [("Printer paper A4 (500 sheets)", "10", "4.50", "45.00"), ("Toner cartridge black", "2", "60.00", "120.00")],
        "subtotal": "165.00", "tax": "31.35", "total": "196.35", "iban": "DE89 3704 0044 0532 0130 00",
        "extra": "",
    } | overrides
    lines = [v["vendor"], "Hauptstrasse 12, 10115 Berlin", f"VAT ID: {v['vat']}", "INVOICE"]
    if v["number"]:
        lines.append(f"Invoice Number: {v['number']}")
    lines += [f"Invoice Date: {v['date']}", f"Due Date: {v['due']}"]
    if v["po"]:
        lines.append(f"PO Number: {v['po']}")
    lines += ["Bill To: Acme Robotics Corp", "Description Qty Unit Price Amount"]
    lines += [" ".join(item) for item in v["items"]]
    lines += [f"Subtotal {v['subtotal']} EUR", f"Tax (19%) {v['tax']} EUR", f"Total Due {v['total']} EUR"]
    if v["iban"]:
        lines.append(f"Payment details: IBAN {v['iban']}")
    if v["extra"]:
        lines.append(v["extra"])
    return "\n".join(lines) + "\n"


def render_pdf(text: str, hidden: str | None = None) -> bytes:
    from evals.generate_dataset import Line
    from evals.generate_dataset import render_pdf as _render

    lines = [Line([(50, line, "l")]) for line in text.splitlines()]
    if hidden:
        lines.append(Line([(50, hidden, "l")], 8, hidden=True))
    return _render(lines)


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base = dict(
        _env_file=None, env="test", database_url=f"sqlite:///{tmp_path}/test.db", data_dir=tmp_path / "data",
        embedded_worker=False, log_json=False, log_level="WARNING",
        api_keys="test-admin:admin:Ada Admin,test-reviewer:reviewer:Rita Reviewer,test-ingest:ingest:Scanner",
        eval_report_path=tmp_path / "report.json", frontend_dist=tmp_path / "no-ui",
        job_backoff_base_s=0.0, job_backoff_max_s=0.0,
    )
    return Settings(**(base | overrides))


_open_engines: list = []


@pytest.fixture(autouse=True)
def _dispose_engines():
    """Close every SQLite connection a test opened (Python 3.13 reports leaks as ResourceWarnings)."""
    yield
    while _open_engines:
        _open_engines.pop().dispose()


def make_components(settings: Settings, **kwargs: Any) -> Components:
    comps = build_components(settings, **kwargs)
    _open_engines.append(comps.db.engine)
    comps.pipeline.today_fn = lambda: AS_OF
    comps.db.create_all()
    with comps.db.session() as session:
        seed_reference(session, json.loads(json.dumps(REFERENCE)))
    return comps


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def components(settings: Settings) -> Components:
    return make_components(settings)


@pytest.fixture
def worker(components: Components) -> Worker:
    return Worker(components, "test-worker")


@pytest.fixture
def client(settings: Settings, components: Components):
    with TestClient(create_app(settings, components)) as test_client:
        yield test_client


def upload(client: TestClient, name: str, data: bytes, headers: dict[str, str] = INGEST) -> dict:
    response = client.post("/api/documents", files=[("files", (name, data))], headers=headers)
    assert response.status_code == 202, response.text
    return response.json()["results"][0]


__all__ = ["ADMIN", "AS_OF", "INGEST", "REFERENCE", "REVIEWER", "Decimal", "invoice_text", "make_components",
           "make_settings", "render_pdf", "upload"]
