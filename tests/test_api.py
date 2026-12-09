"""The REST API and its limits, with a scripted model."""

from __future__ import annotations

import csv
import io
import time

import pytest
from fastapi.testclient import TestClient

from docflow.api import create_app
from docflow.service import DocFlow
from tests.conftest import invoice_text, make_settings, render_pdf
from tests.fakes import ScriptedModel, answer


def make_client(tmp_path, model=None, **overrides):
    settings = make_settings(tmp_path, **overrides)
    model = model or ScriptedModel(answer())
    flow = DocFlow(settings, model.model(settings))
    return TestClient(create_app(settings, flow))


def wait(client, doc_id, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        doc = client.get(f"/api/documents/{doc_id}").json()
        if doc["status"] not in ("queued", "processing"):
            return doc
        time.sleep(0.05)
    raise AssertionError("document still processing")


@pytest.fixture
def client(tmp_path):
    with make_client(tmp_path) as c:
        yield c


def test_upload_read_and_export(client):
    pdf = render_pdf(invoice_text())
    queued = client.post("/api/documents", files=[("files", ("inv.pdf", pdf, "application/pdf"))])
    assert queued.status_code == 202 and queued.json()[0]["status"] in ("queued", "processing", "extracted")
    doc = wait(client, queued.json()[0]["id"])
    assert doc["status"] == "extracted" and doc["vendor_name"] == "Northwind Office Supplies GmbH"
    assert doc["fields"]["total"] | {"evidence": None} == {"value": "196.35", "printed": "196.35", "confidence": 0.95,
                                                            "evidence": None}
    assert doc["line_items"][0] == {"position": 1, "description": "Printer paper A4 (500 sheets)", "quantity": "10",
                                    "unit_price": "4.50", "amount": "45.00"}
    assert doc["steps"][0]["step"] == "read" and doc["pages"] == 1 and doc["text_method"] == "pdf_text"
    listed = client.get("/api/documents").json()
    assert [d["id"] for d in listed] == [doc["id"]] and listed[0]["total"] == "196.35"
    assert client.get("/api/documents?status=failed").json() == []
    page = client.get(f"/api/documents/{doc['id']}/page/1.png")
    assert page.status_code == 200 and page.content.startswith(b"\x89PNG")
    assert client.get(f"/api/documents/{doc['id']}/page/2.png").status_code == 404
    original = client.get(f"/api/documents/{doc['id']}/file")
    assert original.content == pdf and original.headers["content-type"] == "application/pdf"
    invoices = list(csv.DictReader(io.StringIO(client.get("/api/export/invoices.csv").text)))
    assert invoices[0]["invoice_number"] == "NW-1001" and invoices[0]["total"] == "196.35"
    items = list(csv.DictReader(io.StringIO(client.get("/api/export/line_items.csv").text)))
    assert [i["amount"] for i in items] == ["45.00", "120.00"]


def test_text_files_are_served_as_plain_text_and_have_no_pages(client):
    doc_id = client.post("/api/documents", files=[("files", ("a.txt", b"<script>x</script> Invoice", "text/plain"))]).json()[0]["id"]
    wait(client, doc_id)
    served = client.get(f"/api/documents/{doc_id}/file")
    assert served.headers["content-type"].startswith("text/plain") and served.headers["x-content-type-options"] == "nosniff"
    assert client.get(f"/api/documents/{doc_id}/page/1.png").status_code == 404


def test_files_it_cannot_read_are_rejected_per_file(client):
    results = client.post("/api/documents", files=[("files", ("x.exe", b"MZ\x00\x01\x02", "application/octet-stream")),
                                                   ("files", ("empty.pdf", b"", "application/pdf"))]).json()
    assert [r["error_code"] for r in results] == ["unsupported_type", "empty_file"]
    assert client.get("/api/documents").json() == []


def test_reprocess_and_delete(client):
    doc_id = client.post("/api/documents", files=[("files", ("a.txt", invoice_text().encode(), "text/plain"))]).json()[0]["id"]
    wait(client, doc_id)
    assert client.post(f"/api/documents/{doc_id}/reprocess").status_code == 202
    assert wait(client, doc_id)["status"] == "extracted"
    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_samples(client):
    names = client.get("/api/samples").json()
    assert names and all(n.endswith((".pdf", ".png", ".eml")) for n in names)
    doc = wait(client, client.post(f"/api/samples/{names[0]}").json()["id"])
    assert doc["filename"] == names[0]
    assert client.post("/api/samples/nope.pdf").status_code == 404


def test_the_demo_limits_documents_and_deletes(tmp_path):
    with make_client(tmp_path, demo=True, max_documents=1) as c:
        first = c.post("/api/documents", files=[("files", ("a.txt", invoice_text().encode(), "text/plain"))]).json()[0]
        assert c.post("/api/documents", files=[("files", ("b.txt", b"more", "text/plain"))]).status_code == 409
        assert c.delete(f"/api/documents/{first['id']}").status_code == 403
        status = c.get("/api/status").json()
        assert status["demo"] and status["max_documents"] == 1


def test_status_reports_an_unreachable_model(tmp_path):
    with make_client(tmp_path, model_base_url="http://127.0.0.1:9/v1") as c:
        status = c.get("/api/status").json()
        assert status["model_reachable"] is False and "can't reach" in status["model_error"]
        assert c.get("/healthz").json() == {"status": "ok"}


def test_documents_waiting_when_the_app_stopped_are_resumed(tmp_path):
    settings = make_settings(tmp_path)
    model = ScriptedModel(answer())
    flow = DocFlow(settings, model.model(settings))
    doc = flow.add(invoice_text().encode(), "a.txt")  # queued, never processed
    with TestClient(create_app(settings, DocFlow(settings, model.model(settings)))) as c:
        assert wait(c, doc.id)["status"] == "extracted"
