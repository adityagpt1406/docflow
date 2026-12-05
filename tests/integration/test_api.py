import json

import pytest
from fastapi.testclient import TestClient

from docflow.api.app import create_app
from docflow.config import InsecureConfigError, Settings
from docflow.connectors import ExportError, WebhookConnector
from docflow.worker import Worker
from tests.conftest import ADMIN, INGEST, REVIEWER, invoice_text, make_components, make_settings, upload


def test_authentication_and_roles(client):
    assert client.get("/api/documents").status_code == 401
    assert client.get("/api/documents", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/documents", headers=INGEST).status_code == 403  # ingest keys can only upload
    assert client.get("/api/documents", headers=REVIEWER).status_code == 200
    assert client.get("/api/me", headers=REVIEWER).json() == {
        "name": "Rita Reviewer", "role": "reviewer", "permissions": ["ingest", "read", "review"]}


def test_health_metrics_and_security_headers(client):
    response = client.get("/healthz")
    assert response.json() == {"status": "ok"}
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'self'" in response.headers["content-security-policy"]
    assert response.headers["x-request-id"]
    assert client.get("/readyz").status_code == 200
    assert "docflow_documents_ingested_total" in client.get("/metrics").text


def test_clean_invoice_flows_straight_through_to_export(client, worker, settings):
    result = upload(client, "northwind.txt", invoice_text().encode())
    assert result["accepted"] and not result["duplicate"]
    worker.drain()
    doc = client.get(f"/api/documents/{result['document_id']}", headers=REVIEWER).json()
    assert (doc["status"], doc["route"]) == ("exported", "auto_approve")
    assert doc["external_id"].startswith("FILE-") and doc["confidence"] >= 0.9
    assert doc["extraction"]["data"]["fields"]["total"]["value"] == "196.35"
    assert [a["action"] for a in reversed(doc["audit"])] == ["uploaded", "processed", "auto_approved", "exported"]
    exported = list(settings.export_dir.glob("*.json"))
    assert len(exported) == 1 and json.loads(exported[0].read_text())["total"] == "196.35"


def test_reupload_is_idempotent_and_unsafe_files_are_rejected(client):
    first = upload(client, "a.txt", invoice_text().encode())
    again = upload(client, "copy.txt", invoice_text().encode())
    assert again["duplicate"] and again["document_id"] == first["document_id"]
    rejected = upload(client, "evil.exe", b"MZ\x90\x00payload")
    assert not rejected["accepted"] and rejected["error_code"] == "unsupported_type"


def test_review_correct_override_and_export(client, worker):
    text = invoice_text(vendor="Globex Industrial Supply Co.", vat="DE111111111", iban=None, po=None)
    doc_id = upload(client, "globex.txt", text.encode())["document_id"]
    worker.drain()
    url = f"/api/documents/{doc_id}"
    doc = client.get(url, headers=REVIEWER).json()
    assert doc["status"] == "needs_review" and "validation:unknown_vendor" in doc["route_reasons"]

    blocked = client.post(f"{url}/approve", json={}, headers=REVIEWER)
    assert blocked.status_code == 422 and blocked.json()["code"] == "blocking_issues"
    stale = client.put(f"{url}/fields", json={"base_version": 0, "fields": {"invoice_number": "GX-1"}}, headers=REVIEWER)
    assert stale.status_code == 409
    invalid = client.put(f"{url}/fields", json={"base_version": doc["current_version"], "fields": {"total": "abc"}},
                         headers=REVIEWER)
    assert invalid.status_code == 400

    saved = client.put(f"{url}/fields", json={"base_version": doc["current_version"],
                                              "fields": {"invoice_number": "GX-42"}}, headers=REVIEWER).json()
    assert saved["current_version"] == doc["current_version"] + 1 and saved["invoice_number"] == "GX-42"
    assert saved["extraction"]["source"] == "human" and saved["model_extraction"]["source"] == "model"
    assert saved["audit"][0]["action"] == "fields_corrected"
    assert saved["audit"][0]["details"]["changes"]["invoice_number"] == ["NW-1001", "GX-42"]

    approved = client.post(f"{url}/approve", json={"override_reason": "Supplier onboarded today"}, headers=REVIEWER)
    assert approved.status_code == 200 and approved.json()["reviewed_by"] == "Rita Reviewer"
    worker.drain()
    assert client.get(url, headers=REVIEWER).json()["status"] == "exported"


def test_reject_state_rules_and_permissions(client, worker):
    doc_id = upload(client, "wrong-total.txt", invoice_text(total="999.00").encode())["document_id"]
    worker.drain()
    url = f"/api/documents/{doc_id}"
    assert "validation:total_mismatch" in client.get(url, headers=REVIEWER).json()["route_reasons"]
    assert client.post(f"{url}/reprocess", headers=REVIEWER).status_code == 403
    assert client.post(f"{url}/reject", json={"reason": ""}, headers=REVIEWER).status_code == 422
    assert client.post(f"{url}/reject", json={"reason": "Total does not add up"}, headers=REVIEWER).json()["status"] == "rejected"
    assert client.post(f"{url}/approve", json={}, headers=REVIEWER).status_code == 409


def test_listing_filters_search_and_reprocess(client, worker):
    upload(client, "clean.txt", invoice_text().encode())
    review_id = upload(client, "bad.txt", invoice_text(number="NW-2002", total="1.00").encode())["document_id"]
    worker.drain()
    queue = client.get("/api/documents?status=needs_review&sort=priority", headers=REVIEWER).json()
    assert queue["total"] == 1 and queue["items"][0]["id"] == review_id and queue["items"][0]["error_count"] >= 1
    assert client.get("/api/documents?q=NW-2002", headers=REVIEWER).json()["total"] == 1
    reprocessed = client.post(f"/api/documents/{review_id}/reprocess", headers=ADMIN).json()
    assert reprocessed["status"] == "received"
    worker.drain()
    assert client.get(f"/api/documents/{review_id}", headers=REVIEWER).json()["current_version"] == 2


def test_dashboard_config_evals_and_feedback(client, worker, settings):
    upload(client, "clean.txt", invoice_text().encode())
    doc_id = upload(client, "unknown.txt", invoice_text(vendor="Globex Industrial Supply Co.", iban=None,
                                                         po=None).encode())["document_id"]
    worker.drain()
    url = f"/api/documents/{doc_id}"
    version = client.get(url, headers=REVIEWER).json()["current_version"]
    client.put(f"{url}/fields", json={"base_version": version, "fields": {"invoice_number": "GX-7"}}, headers=REVIEWER)
    client.post(f"{url}/approve", json={"override_reason": "verified"}, headers=REVIEWER)

    dash = client.get("/api/dashboard", headers=REVIEWER).json()
    assert dash["totals"]["documents"] == 2 and dash["stp_rate"] == 0.5
    assert dash["online_accuracy"]["reviewed_documents"] == 1
    assert dash["online_accuracy"]["corrections_by_field"][0]["field"] == "vendor_name" or dash["online_accuracy"]["field_accuracy"] < 1

    config = client.get("/api/config", headers=REVIEWER).json()
    assert "iban_mismatch" in config["rules"] and config["extractors"][0]["name"] == "heuristic"

    assert client.get("/api/evals/latest", headers=REVIEWER).status_code == 404
    settings.eval_report_path.write_text(json.dumps({"meta": {"documents": 3}}))
    assert client.get("/api/evals/latest", headers=REVIEWER).json()["meta"]["documents"] == 3

    assert client.get("/api/feedback/export", headers=REVIEWER).status_code == 403
    record = json.loads(client.get("/api/feedback/export", headers=ADMIN).text.splitlines()[0])
    assert record["corrected_fields"] == ["invoice_number"] and "text" not in record


def test_original_files_are_served_without_rendering_html(client):
    eml = b"From: a@b.example\nSubject: Invoice\n\n<script>alert(1)</script> Invoice Number: X-1"
    doc_id = upload(client, "mail.eml", eml)["document_id"]
    response = client.get(f"/api/documents/{doc_id}/file", headers=REVIEWER)
    assert response.content == eml and response.headers["content-type"].startswith("text/plain")


def test_upload_rate_limit(tmp_path):
    settings = make_settings(tmp_path, upload_rate_per_minute=2)
    with TestClient(create_app(settings, make_components(settings))) as client:
        for i in range(2):
            upload(client, f"{i}.txt", invoice_text(number=f"NW-{i}").encode())
        response = client.post("/api/documents", files=[("files", ("x.txt", b"Invoice Number: 1"))], headers=INGEST)
        assert response.status_code == 429 and response.headers["retry-after"] == "60"


def test_failed_exports_dead_letter_and_admins_can_retry(tmp_path):
    class BrokenErp:
        name = "broken"

        def send(self, payload, key):
            raise ExportError("ERP rejected the payload: unknown cost centre", retryable=False)

    settings = make_settings(tmp_path)
    components = make_components(settings, connector=BrokenErp())
    with TestClient(create_app(settings, components)) as client:
        doc_id = upload(client, "a.txt", invoice_text().encode())["document_id"]
        Worker(components).drain()
        dead = client.get("/api/jobs?status=dead", headers=ADMIN).json()["items"]
        assert len(dead) == 1 and dead[0]["kind"] == "export" and "unknown cost centre" in dead[0]["last_error"]
        assert client.get(f"/api/documents/{doc_id}", headers=REVIEWER).json()["status"] == "approved"
        assert client.post(f"/api/jobs/{dead[0]['id']}/retry", headers=REVIEWER).status_code == 403
        assert client.post(f"/api/jobs/{dead[0]['id']}/retry", headers=ADMIN).json()["status"] == "queued"


def test_webhook_export_to_mock_erp_is_signed_and_idempotent(client, settings):
    connector = WebhookConnector("http://testserver/mock-erp/invoices", settings.webhook_secret.get_secret_value(),
                                 client=client)
    first = connector.send({"invoice_number": "X-1"}, "export:doc1:v1")
    again = connector.send({"invoice_number": "X-1"}, "export:doc1:v1")
    assert first.external_id == again.external_id == "ERP-000001"
    forged = client.post("/mock-erp/invoices", content=b"{}", headers={
        "idempotency-key": "k", "x-docflow-timestamp": "1", "x-docflow-signature": "sha256=00"})
    assert forged.status_code == 401


def test_production_refuses_insecure_defaults():
    with pytest.raises(InsecureConfigError, match="development API keys"):
        Settings(_env_file=None, env="prod").assert_production_safe()


# -- public demo deployment (DOCFLOW_ENV=demo) ------------------------------------------------------------
from pathlib import Path  # noqa: E402

from docflow.demo import seed_demo_if_empty  # noqa: E402

DATASET = Path(__file__).resolve().parents[2] / "evals" / "datasets" / "invoices_v1"
DEMO = {"env": "demo", "api_keys": "owner-secret:admin:Owner,demo-visitor:reviewer:Demo visitor",
        "demo_public_key": "demo-visitor", "mock_erp_enabled": False}


def test_demo_info_is_off_unless_configured(client):
    assert client.get("/api/demo").json() == {"enabled": False}
    response = client.get("/healthz")
    assert response.headers["x-frame-options"] == "SAMEORIGIN"
    assert "frame-ancestors 'self';" in response.headers["content-security-policy"]


def test_public_demo_loads_samples_and_shares_only_a_reviewer_key(tmp_path):
    import time

    settings = make_settings(tmp_path, **DEMO, demo_seed_documents=3, demo_dataset=DATASET, max_documents=50,
                             frame_ancestors="https://huggingface.co")
    with TestClient(create_app(settings, make_components(settings))) as client:
        info = client.get("/api/demo").json()
        assert info == {"enabled": True, "key": "demo-visitor", "max_upload_mb": 20.0, "max_documents": 50}
        visitor = {"X-API-Key": info["key"]}
        assert client.get("/api/me", headers=visitor).json()["role"] == "reviewer"
        assert client.get("/api/feedback/export", headers=visitor).status_code == 403
        deadline = time.time() + 15
        while client.get("/api/documents", headers=visitor).json()["total"] < 3 and time.time() < deadline:
            time.sleep(0.1)
        assert client.get("/api/documents", headers=visitor).json()["total"] == 3
        response = client.get("/healthz")
        assert "frame-ancestors 'self' https://huggingface.co;" in response.headers["content-security-policy"]
        assert "x-frame-options" not in response.headers  # Hugging Face shows the app in a frame


def test_demo_samples_are_not_loaded_twice(tmp_path):
    settings = make_settings(tmp_path, demo_seed_documents=2, demo_dataset=DATASET)
    components = make_components(settings)
    assert seed_demo_if_empty(components) == 2
    assert seed_demo_if_empty(components) == 0  # a restart with data keeps it


@pytest.mark.parametrize("overrides,problem", [
    ({"api_keys": "dev-admin-key:admin:Admin,demo-visitor:reviewer:Demo"}, "development API keys"),
    ({"demo_public_key": ""}, "DOCFLOW_DEMO_PUBLIC_KEY is not set"),
    ({"demo_public_key": "unknown"}, "not one of the keys"),
    ({"api_keys": "owner-secret:admin:Owner,demo-visitor:admin:Oops"}, "reviewer role"),
    ({"mock_erp_enabled": True}, "mock ERP"),
    ({"export_connector": "webhook"}, "export to files"),
])
def test_public_demo_refuses_unsafe_settings(overrides, problem):
    with pytest.raises(InsecureConfigError, match=problem):
        Settings(_env_file=None, **(DEMO | overrides)).assert_production_safe()


def test_frame_ancestors_must_be_plain_origins():
    Settings(_env_file=None, frame_ancestors="https://huggingface.co, http://localhost:3000").assert_production_safe()
    with pytest.raises(ValueError, match="not an origin"):
        Settings(_env_file=None, frame_ancestors="https://ok.example 'unsafe-inline'").assert_production_safe()


def test_uploads_stop_at_the_document_cap(tmp_path):
    settings = make_settings(tmp_path, max_documents=1)
    with TestClient(create_app(settings, make_components(settings))) as client:
        assert upload(client, "a.txt", invoice_text().encode())["accepted"]
        second = upload(client, "b.txt", invoice_text(number="NW-2").encode())
        assert (second["accepted"], second["error_code"]) == (False, "storage_full")
