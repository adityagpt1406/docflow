import json
import time
from datetime import datetime, timedelta

import httpx
import pytest

from docflow.classify import classify
from docflow.connectors import ExportError, FileConnector, WebhookConnector, sign, verify_signature
from docflow.models import Job
from docflow.queue import JobQueue


# -- queue ---------------------------------------------------------------------------------
def make_queue(settings, now, **overrides):
    return JobQueue(settings.model_copy(update=overrides), clock=lambda: now[0])


def test_enqueue_with_idempotency_key_returns_the_same_job(components):
    queue = components.queue
    with components.db.session() as s:
        first = queue.enqueue(s, "export", None, idempotency_key="export:doc:v1")
        second = queue.enqueue(s, "export", None, idempotency_key="export:doc:v1")
        assert first.id == second.id


def test_claim_is_exclusive_and_failures_back_off_then_dead_letter(settings, components):
    now = [datetime(2026, 11, 15, 9, 0)]
    queue = make_queue(settings, now, job_backoff_base_s=10, job_backoff_max_s=300, job_max_attempts=2)
    db = components.db
    with db.session() as s:
        job_id = queue.enqueue(s, "process", None).id
    with db.session() as s:
        assert queue.claim(s, "w1").id == job_id
    with db.session() as s:
        assert queue.claim(s, "w2") is None  # running jobs are never handed out twice
    with db.session() as s:
        job = s.get(Job, job_id)
        assert queue.fail(s, job, "boom") == "retry"
        assert job.status == "queued" and job.run_after > now[0]
    with db.session() as s:
        assert queue.claim(s, "w1") is None  # backoff not elapsed yet
    now[0] += timedelta(seconds=30)
    with db.session() as s:
        assert queue.claim(s, "w1").attempts == 2
    with db.session() as s:
        job = s.get(Job, job_id)
        assert queue.fail(s, job, "boom again") == "dead"
    with db.session() as s:
        assert queue.stats(s)["dead"] == 1
        job = s.get(Job, job_id)
        queue.retry_dead(s, job)
        assert (job.status, job.attempts) == ("queued", 0)


def test_non_retryable_failures_dead_letter_immediately(settings, components):
    now = [datetime(2026, 11, 15)]
    queue = make_queue(settings, now)
    with components.db.session() as s:
        job_id = queue.enqueue(s, "export", None).id
    with components.db.session() as s:
        queue.claim(s, "w1")
    with components.db.session() as s:
        assert queue.fail(s, s.get(Job, job_id), "400 bad payload", retryable=False) == "dead"


def test_jobs_of_crashed_workers_are_recovered_after_the_lease(settings, components):
    now = [datetime(2026, 11, 15)]
    queue = make_queue(settings, now, job_lease_s=60)
    with components.db.session() as s:
        job_id = queue.enqueue(s, "process", None).id
    with components.db.session() as s:
        queue.claim(s, "crashed-worker")
    now[0] += timedelta(seconds=61)
    with components.db.session() as s:
        job = queue.claim(s, "healthy-worker")
        assert job.id == job_id and job.locked_by == "healthy-worker" and job.attempts == 2


# -- connectors ----------------------------------------------------------------------------
def test_signatures_reject_tampering_replay_and_wrong_secret():
    body, ts = b'{"total":"10.00"}', str(int(time.time()))
    signature = "sha256=" + sign("s3cret", ts, body)
    assert verify_signature("s3cret", ts, body, signature)
    assert not verify_signature("s3cret", ts, b'{"total":"99.00"}', signature)
    assert not verify_signature("other", ts, body, signature)
    old = str(int(time.time()) - 3600)
    assert not verify_signature("s3cret", old, body, "sha256=" + sign("s3cret", old, body))
    assert not verify_signature("s3cret", None, body, None)


def test_file_connector_is_idempotent(tmp_path):
    connector = FileConnector(tmp_path)
    first = connector.send({"total": "10.00"}, "export:doc1:v1")
    second = connector.send({"total": "10.00"}, "export:doc1:v1")
    assert first.external_id == second.external_id and len(list(tmp_path.glob("*.json"))) == 1


@pytest.mark.parametrize("status,body,retryable", [(503, {}, True), (429, {}, True), (400, {}, False), (200, {}, False)])
def test_webhook_error_mapping(status, body, retryable):
    connector = WebhookConnector("https://erp.test/invoices", "s", client=httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body))))
    with pytest.raises(ExportError) as exc:
        connector.send({"a": 1}, "k")
    assert exc.value.retryable is retryable


def test_webhook_sends_signed_idempotent_request():
    seen = {}

    def handler(request):
        seen["headers"], seen["body"] = request.headers, request.content
        return httpx.Response(201, json={"id": "ERP-1"})

    connector = WebhookConnector("https://erp.test/invoices", "s3cret", client=httpx.Client(
        transport=httpx.MockTransport(handler)))
    assert connector.send({"total": "10.00"}, "export:doc1:v1").external_id == "ERP-1"
    h = seen["headers"]
    assert h["idempotency-key"] == "export:doc1:v1"
    assert verify_signature("s3cret", h["x-docflow-timestamp"], seen["body"], h["x-docflow-signature"])
    assert json.loads(seen["body"]) == {"total": "10.00"}


# -- classification ------------------------------------------------------------------------
@pytest.mark.parametrize("text,expected", [
    ("INVOICE\nInvoice Number: 1\nTotal Due 10.00\nSubtotal 10.00", "invoice"),
    ("Inv # AW-1\nDate 01/02/2026\nItem Qty Price Total\nNet Total 5.00\nAmount Due 5.00\nTax ID: 12-3456789", "invoice"),
    ("RECHNUNG\nRechnungsnummer: 7\nGesamtbetrag 10,00 €", "invoice"),
    ("This Agreement is made... WHEREAS the parties... hereinafter the Supplier", "contract"),
    ("RECEIPT\nTotal paid 10.50\nThank you for your purchase!", "receipt"),
    ("CREDIT NOTE\nInvoice reference INV-1\nCredit amount 50.00", "credit_note"),
    ("STATEMENT OF ACCOUNT\nInvoice INV-1 100.00\nInvoice INV-2 50.00", "statement"),
    ("Hello, just checking in.", "other"),
])
def test_classification(text, expected):
    assert classify(text)[0] == expected
