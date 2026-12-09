from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from docflow.config import Settings
from docflow.service import DocFlow
from tests.fakes import ScriptedModel


def invoice_text(**overrides: Any) -> str:
    """A clean invoice; override any part to plant a problem."""
    v = {
        "vendor": "Northwind Office Supplies GmbH", "vat": "DE287364519", "number": "NW-1001",
        "date": "2026-11-02", "due": "2026-12-02", "po": "PO-4500012345",
        "items": [("Printer paper A4 (500 sheets)", "10", "4.50", "45.00"), ("Toner cartridge black", "2", "60.00", "120.00")],
        "subtotal": "165.00", "tax": "31.35", "total": "196.35", "iban": "DE89 3704 0044 0532 0130 00",
        "subtotal_label": "Subtotal", "extra": "",
    } | overrides
    lines = [v["vendor"], "Hauptstrasse 12, 10115 Berlin", f"VAT ID: {v['vat']}", "INVOICE"]
    if v["number"]:
        lines.append(f"Invoice Number: {v['number']}")
    lines += [f"Invoice Date: {v['date']}", f"Due Date: {v['due']}"]
    if v["po"]:
        lines.append(f"PO Number: {v['po']}")
    lines += ["Bill To: Acme Robotics Corp", "Description Qty Unit Price Amount"]
    lines += [" ".join(item) for item in v["items"]]
    lines += [f"{v['subtotal_label']} {v['subtotal']} EUR", f"Tax (19%) {v['tax']} EUR", f"Total Due {v['total']} EUR"]
    if v["iban"]:
        lines.append(f"Payment details: IBAN {v['iban']}")
    if v["extra"]:
        lines.append(v["extra"])
    return "\n".join(lines) + "\n"


def render_pdf(text: str) -> bytes:
    from evals.generate_dataset import Line
    from evals.generate_dataset import render_pdf as _render

    return _render([Line([(50, line, "l")]) for line in text.splitlines()])


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(_env_file=None, database_url=f"sqlite:///{tmp_path}/test.db", data_dir=tmp_path / "data",
                    log_level="WARNING", **overrides)


def make_app(tmp_path: Path, model: ScriptedModel, **overrides: Any) -> DocFlow:
    settings = make_settings(tmp_path, **overrides)
    return DocFlow(settings, model.model(settings))


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)
