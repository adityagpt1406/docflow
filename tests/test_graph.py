"""The LangGraph agent end to end, with a scripted model."""

from __future__ import annotations

from tests.conftest import invoice_text, make_app
from tests.fakes import ScriptedModel, answer

NET_TOTAL = invoice_text(subtotal_label="Net Total")


def outcomes(doc):
    return [s.get("outcome", s["step"]) for s in doc.steps]


def test_a_clean_read_is_extracted_in_one_call(tmp_path):
    model = ScriptedModel(answer())
    doc = make_app(tmp_path, model).process_file(invoice_text().encode(), "a.txt")
    assert doc.status == "extracted" and doc.model_calls == 1 and outcomes(doc) == ["read"]
    assert str(doc.invoice.total) == "196.35" and doc.invoice.invoice_date.isoformat() == "2026-11-02"
    assert [li.description for li in doc.invoice.line_items] == ["Printer paper A4 (500 sheets)", "Toner cartridge black"]
    assert doc.invoice.details["total"]["evidence"] is not None and doc.problems == []


def test_the_agent_gets_a_missed_value_on_revision(tmp_path):
    model = ScriptedModel(answer(subtotal=None), answer())
    doc = make_app(tmp_path, model).process_file(NET_TOTAL.encode(), "a.txt")
    assert doc.status == "extracted" and outcomes(doc) == ["read", "kept"]
    assert doc.steps[1]["changes"] == [{"field": "subtotal", "before": None, "after": "165.00"}]
    assert "Net Total 165.00 EUR" in model.feedback(1) and str(doc.invoice.subtotal) == "165.00"
    assert doc.steps[0]["fields"]["subtotal"] is None  # the first reading is kept in the trace
    assert (doc.model_calls, doc.tokens_in) == (2, 3000)


def test_a_worse_revision_is_discarded(tmp_path):
    # The model "fixes" the arithmetic by inventing values that aren't printed anywhere.
    model = ScriptedModel(answer(subtotal=None), answer(subtotal=None, total="165.00", tax_amount=None))
    doc = make_app(tmp_path, model).process_file(NET_TOTAL.encode(), "a.txt")
    assert outcomes(doc) == ["read", "discarded"] and doc.status == "needs_attention"
    assert str(doc.invoice.total) == "196.35" and doc.invoice.subtotal is None
    assert doc.problems[0]["code"] == "amount_not_captured"


def test_an_honest_blank_beats_an_invented_value(tmp_path):
    """Real run 1, doc_0003: the invoice prints no number, the model made one up, and the agent must accept the
    revision that leaves it empty (the document is still flagged: every invoice should have a number)."""
    text = invoice_text(number="")
    model = ScriptedModel(answer(invoice_number="INV-1001"), answer(invoice_number=None))
    doc = make_app(tmp_path, model).process_file(text.encode(), "a.txt")
    assert outcomes(doc)[:2] == ["read", "kept"] and doc.invoice.invoice_number is None
    assert doc.status == "needs_attention" and doc.problems[0]["code"] == "missing_required"


def test_the_po_number_is_not_taken_as_the_invoice_number(tmp_path):
    """Real run, doc_0003: no invoice number printed, and the model used the PO number. It is printed on the page,
    so only the same-value check catches it; the revision that leaves the invoice number empty is kept."""
    text = invoice_text(number="")
    model = ScriptedModel(answer(invoice_number="PO-4500012345"), answer(invoice_number=None))
    doc = make_app(tmp_path, model).process_file(text.encode(), "a.txt")
    assert "misused_value" in [p["code"] for p in doc.steps[0]["problems"]]
    assert outcomes(doc)[:2] == ["read", "kept"] and doc.invoice.invoice_number is None
    assert doc.invoice.po_number == "PO-4500012345" and doc.status == "needs_attention"


def test_a_date_is_not_taken_as_the_invoice_number(tmp_path):
    """Real run, doc_0003 again: the first read rightly left the invoice number empty; asked to look again, the
    model filled it with the invoice date. That revision must be discarded."""
    text = invoice_text(number="")
    model = ScriptedModel(answer(invoice_number=None), answer(invoice_number="2026-11-02"))
    doc = make_app(tmp_path, model).process_file(text.encode(), "a.txt")
    assert outcomes(doc) == ["read", "discarded"] and doc.invoice.invoice_number is None
    assert doc.steps[1]["problems"][0]["code"] == "misused_value"
    assert "keep null: that is a correct answer" in model.feedback(1)


def test_a_document_that_does_not_add_up_keeps_the_printed_values(tmp_path):
    text = invoice_text(total="199.35")
    model = ScriptedModel(answer(total="199.35"))
    doc = make_app(tmp_path, model).process_file(text.encode(), "a.txt")
    assert doc.status == "needs_attention" and str(doc.invoice.total) == "199.35"
    assert outcomes(doc) == ["read", "discarded"] and doc.problems[0]["code"] == "amounts_do_not_add_up"


def test_rounds_stop_at_the_limit(tmp_path):
    model = ScriptedModel(answer(subtotal=None, vendor_bank_account=None), answer(subtotal=None), answer())
    doc = make_app(tmp_path, model, max_revisions=1).process_file(NET_TOTAL.encode(), "a.txt")
    assert outcomes(doc) == ["read", "kept"] and len(model.requests) == 2 and doc.status == "needs_attention"
    once = ScriptedModel(answer(subtotal=None))
    doc = make_app(tmp_path / "once", once, max_revisions=0).process_file(NET_TOTAL.encode(), "a.txt")
    assert len(once.requests) == 1 and doc.status == "needs_attention"


def test_a_failed_revision_keeps_the_best_reading(tmp_path):
    model = ScriptedModel(answer(subtotal=None), "not JSON at all")
    doc = make_app(tmp_path, model, model_max_retries=0).process_file(NET_TOTAL.encode(), "a.txt")
    assert outcomes(doc) == ["read", "failed"] and str(doc.invoice.total) == "196.35"


def test_a_failed_first_read_fails_the_document(tmp_path):
    doc = make_app(tmp_path, ScriptedModel(status=500), model_max_retries=0).process_file(b"text", "a.txt")
    assert doc.status == "failed" and "HTTP 500" in doc.error and doc.invoice is None


def test_a_non_invoice_records_no_invoice(tmp_path):
    doc = make_app(tmp_path, ScriptedModel(answer({}, [], doc_type="contract"))).process_file(b"A contract", "c.txt")
    assert doc.status == "not_invoice" and doc.document_type == "contract" and doc.invoice is None


def test_reprocessing_replaces_the_invoice(tmp_path):
    model = ScriptedModel(answer())
    app = make_app(tmp_path, model)
    doc = app.process_file(invoice_text().encode(), "a.txt")
    model.answers = (answer(total="196.35", invoice_number="NW-1001"),)
    again = app.process(doc.id)
    assert again.status == "extracted" and again.invoice.id != doc.invoice.id


def test_a_revision_cannot_drop_values_no_check_questioned(tmp_path):
    # The first reading has a wrong PO number (misused: it repeats the invoice number). The revision fixes it but
    # also empties the correct subtotal and due date: those come back, and the fix is kept.
    model = ScriptedModel(answer(po_number="NW-1001"), answer(subtotal=None, due_date=None))
    doc = make_app(tmp_path, model).process_file(invoice_text().encode(), "a.txt")
    assert outcomes(doc) == ["read", "kept"] and doc.status == "extracted"
    assert sorted(doc.steps[1]["restored"]) == ["due_date", "subtotal"]
    assert str(doc.invoice.subtotal) == "165.00" and doc.invoice.po_number == "PO-4500012345"


def test_a_tax_printed_in_parts_is_summed_on_revision(tmp_path):
    text = invoice_text(tax="15.68").replace("Tax (19%) 15.68 EUR", "CGST 9.5% 15.68 EUR\nSGST 9.5% 15.67 EUR")
    model = ScriptedModel(answer(tax_amount="15.68"), answer(tax_amount="31.35"))
    doc = make_app(tmp_path, model).process_file(text.encode(), "a.txt")
    assert outcomes(doc) == ["read", "kept"] and str(doc.invoice.tax_amount) == "31.35"
    assert "15.68 + 15.67 = 31.35" in model.feedback(1)
