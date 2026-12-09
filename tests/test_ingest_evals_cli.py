"""Reading files, the eval harness, and the command line."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from docflow import __main__ as cli
from docflow.ingest import UploadError, content_type_of, extract_text, ocr_available, page_images
from evals import metrics as m
from evals.compare import compare
from evals.run import markdown, run
from tests.conftest import invoice_text, render_pdf
from tests.fakes import ScriptedModel, answer

MB = 1024 * 1024


def png(size=(800, 600)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize("data,name,expected", [
    (b"%PDF-1.7 ...", "a.pdf", "application/pdf"), (png(), "a.png", "image/png"),
    (b"\xff\xd8\xff\xe0", "a.jpg", "image/jpeg"), (b"Invoice 42\nTotal 10.00", "a.txt", "text/plain"),
    (b"From: a@b.example\nSubject: Invoice\n\nhello", "mail.eml", "message/rfc822"),
])
def test_file_types_come_from_the_content(data, name, expected):
    assert content_type_of(data, name, MB) == expected


@pytest.mark.parametrize("data,code", [(b"", "empty_file"), (b"MZ\x00\x00binary\x00", "unsupported_type"),
                                       (b"x" * (MB + 1), "too_large")])
def test_files_that_are_refused(data, code):
    with pytest.raises(UploadError) as err:
        content_type_of(data, "a.bin", MB)
    assert err.value.code == code


def test_pdf_text_and_page_images():
    pdf = render_pdf(invoice_text())
    text = extract_text(pdf, "application/pdf")
    assert text.method == "pdf_text" and "Total Due 196.35 EUR" in text.text
    (page,) = page_images(pdf, "application/pdf")
    assert page.startswith(b"\x89PNG")
    (big,) = page_images(png((3200, 2000)), "image/png")
    assert max(Image.open(io.BytesIO(big)).size) == 1280
    (sharp,) = page_images(png((3200, 2000)), "image/png", max_side=1600)
    assert max(Image.open(io.BytesIO(sharp)).size) == 1600
    assert page_images(b"not a pdf", "application/pdf") == [] and page_images(b"x", "text/plain") == []


@pytest.mark.skipif(not ocr_available(), reason="needs the tesseract binary")
def test_scans_are_read_with_ocr():
    pdf = render_pdf(invoice_text())
    import pdfplumber

    with pdfplumber.open(io.BytesIO(pdf)) as doc:
        image = doc.pages[0].to_image(resolution=200).original
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    result = extract_text(buf.getvalue(), "image/png")
    assert result.method == "ocr" and "196.35" in result.text


def test_emails_are_read_from_their_body():
    mail = b"From: billing@acme.example\nSubject: Invoice A-1\nContent-Type: text/plain\n\nTotal 10.00 GBP\n"
    result = extract_text(mail, "message/rfc822")
    assert result.method == "email" and "Subject: Invoice A-1" in result.text and "Total 10.00 GBP" in result.text


def rec(**changes) -> m.Record:
    fields = {"vendor_name": "Contoso Cloud Services Inc.", "invoice_number": "A-1", "total": "10.00"}
    base = dict(id="d", template="t", format="pdf", tags=[], expected_type="invoice", predicted_type="invoice",
                status="extracted", expected_fields={n: fields.get(n) for n in m.FIELD_NAMES},
                predicted_fields={n: fields.get(n) for n in m.FIELD_NAMES})
    return m.Record(**(base | changes))


def test_field_comparison_is_semantic():
    assert m.field_equal("vendor_name", "Contoso Cloud Services Inc.", "CONTOSO CLOUD SERVICES INC")
    assert m.field_equal("total", "10.00", "10") and not m.field_equal("total", "10.00", "10.01")
    assert m.field_equal("vendor_iban", "DE89 3704", "de893704") and m.field_equal("due_date", None, None)
    assert not m.field_equal("due_date", "2026-01-01", None)


def test_agent_metrics_count_fixes_breakages_and_trust():
    right = rec()
    fixed = rec(revisions=1, revisions_kept=1, first_fields={"total": None, "invoice_number": "A-1",
                                                              "vendor_name": "Contoso Cloud Services Inc."})
    wrong_but_passed = rec(predicted_fields=rec().predicted_fields | {"total": "11.00"})
    flagged = rec(status="needs_attention", predicted_fields=rec().predicted_fields | {"invoice_number": None})
    a = m.agent_metrics([right, fixed, wrong_but_passed, flagged])
    assert (a["fields_fixed"], a["fields_broken"], a["documents_revised"]) == (1, 0, 1)
    assert a["passed_checks_but_wrong"] == ["d"] and a["precision_when_checks_pass"] == 0.6667
    assert a["flagged_and_actually_wrong"] == 1.0


def test_line_items_need_a_similar_description_and_the_same_amount():
    r = rec(expected_items=[{"description": "Toner cartridge black", "amount": "120.00"},
                            {"description": "Paper", "amount": "45.00"}],
            predicted_items=[{"description": "Toner cartridge, black", "amount": "120"},
                             {"description": "Paper", "amount": "54.00"}])
    assert m.line_item_metrics([r]) == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "expected": 2, "predicted": 2}


def test_the_eval_harness_end_to_end(tmp_path):
    from tests.conftest import make_settings

    model = ScriptedModel(answer())
    report, predictions = run(Path("evals/datasets/invoices_v1"), 3, 1, False, make_settings(tmp_path),
                              model=model.model)
    picked, _ = run(Path("evals/datasets/invoices_v1"), None, 0, False, make_settings(tmp_path / "ids"),
                    model=model.model, ids=["doc_0003", "doc_0017"])
    assert picked["meta"]["documents"] == 2
    assert report["meta"]["documents"] == 3 and len(predictions) == 3
    assert 0 <= report["fields"]["macro"] <= 1 and "modern_en" in report["by_template"]
    text = markdown(report)
    assert "| Field accuracy (macro" in text and "## By layout" in text
    assert "| Field accuracy (macro)" in compare(report, report, ("A", "B"))


def test_cli_processes_files_and_folders(tmp_path, monkeypatch, capsys):
    from docflow import service

    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "a.txt").write_text(invoice_text())
    (folder / "ignored.zip").write_bytes(b"PK")
    model = ScriptedModel(answer())
    monkeypatch.setattr(service, "ChatModel", lambda settings: model.model(settings))
    monkeypatch.setenv("DOCFLOW_DATABASE_URL", f"sqlite:///{tmp_path}/cli.db")
    monkeypatch.setenv("DOCFLOW_DATA_DIR", str(tmp_path / "data"))
    cli.get_settings.cache_clear()
    assert cli.main(["process", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "extracted" in out and "NW-1001" in out and "ignored.zip" not in out
    assert cli.main(["process", "--json", str(folder / "a.txt")]) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["status"] == "extracted"
    assert cli.main(["check-model"]) == 0
    assert "invoice NW-1001, total 196.35 EUR" in capsys.readouterr().out
    cli.get_settings.cache_clear()
