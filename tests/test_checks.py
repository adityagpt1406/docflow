"""The agent's checks: every problem they find comes from the document itself."""

from __future__ import annotations

import pytest

from docflow.checks import check, feedback, ground, locate_identifier, weight
from docflow.model import parse_answer
from docflow.normalize import normalize_reading
from tests.conftest import invoice_text
from tests.fakes import ITEMS, answer


def codes(problems):
    return [(p.code, p.field) for p in problems]


def test_a_correct_reading_has_no_problems():
    assert check(parse_answer(answer()), invoice_text()) == []


@pytest.mark.parametrize("change,expected", [
    ({"invoice_number": None}, ("missing_required", "invoice_number")),
    ({"due_date": "2026-12-31"}, ("not_on_page", "due_date")),  # worked out from payment terms
    ({"total": "about two hundred"}, ("unreadable_value", "total")),
    ({"vendor_name": "Southwind Supplies"}, ("not_on_page", "vendor_name")),
    ({"subtotal": None}, ("amount_not_captured", None)),
    ({"vendor_iban": None}, ("bank_account_not_captured", None)),
    ({"invoice_number": "PO-4500012345"}, ("misused_value", "invoice_number")),
    ({"po_number": "DE 287364519"}, ("misused_value", "po_number")),
    ({"invoice_number": "2026-11-02"}, ("misused_value", "invoice_number")),
    ({"invoice_number": "02.11.2026", "invoice_date": "2026-11-02"}, ("misused_value", "invoice_number")),
])
def test_each_kind_of_problem(change, expected):
    assert expected in codes(check(parse_answer(answer(**change)), invoice_text()))


def test_document_numbers_that_merely_look_like_dates_are_fine():
    text = invoice_text(number="12-34-5678")
    assert check(parse_answer(answer(invoice_number="12-34-5678")), text) == []


def test_arithmetic_that_does_not_add_up():
    text = invoice_text(subtotal="175.00", total="206.35")
    problems = check(parse_answer(answer(subtotal="175.00", total="206.35")), text)
    assert ("line_items_do_not_add_up", None) in codes(problems)
    text = invoice_text(total="199.35")
    assert ("amounts_do_not_add_up", None) in codes(check(parse_answer(answer(total="199.35")), text))


def test_values_are_found_in_their_printed_forms():
    text = invoice_text(date="02.11.2026", total="1.196,35", subtotal="1.165,00",
                        items=[("Desk", "1", "1.165,00", "1.165,00")])
    reading = parse_answer(answer(invoice_date="2026-11-02", total="1196.35", subtotal="1165.00", tax_amount="31.35",
                                  items=[{"description": "Desk", "quantity": "1", "unit_price": "1165.00",
                                          "amount": "1165.00"}]))
    assert check(reading, text) == []


def test_a_one_item_invoice_puts_the_subtotal_on_its_own_row():
    text = invoice_text(items=[("Whiteboard markers", "1", "165.00", "165.00")], subtotal_label="Net Total")
    reading = parse_answer(answer(items=[{"description": "Whiteboard markers", "quantity": "1", "unit_price": "165.00",
                                          "amount": "165.00"}]))
    assert check(reading, text) == []
    normalize_reading(reading)
    ground(text, reading)
    sub, item = reading.field("subtotal").evidence, reading.line_items[0].evidence
    assert "Net Total" in text[text.rfind("\n", 0, sub.start):sub.end]
    assert text[item.start:item.end] == "165.00" and text.count("\n", 0, item.start) != text.count("\n", 0, sub.start)


def test_identifiers_are_found_however_they_are_punctuated():
    text = "Tax ID: 81-2093746\nInvoice No. RE 2026 0767\nRef 1234"
    assert locate_identifier(text, "812093746") and locate_identifier(text, "RE-2026-0767")
    assert not locate_identifier(text, "1234")
    assert not locate_identifier("ABC812093746X", "812093746")


def test_without_a_text_layer_only_the_document_independent_checks_run():
    assert check(parse_answer(answer(due_date="2030-01-01")), "") == []
    assert codes(check(parse_answer(answer(total=None)), "")) == [("missing_required", "total")]


def test_documents_that_are_not_invoices_are_not_checked():
    assert check(parse_answer(answer({}, [], doc_type="receipt")), invoice_text()) == []


def test_weight_puts_reading_problems_before_arithmetic():
    missing = check(parse_answer(answer(subtotal=None)), invoice_text(total="199.35"))
    complete = check(parse_answer(answer(total="199.35")), invoice_text(total="199.35"))
    assert codes(complete) == [("amounts_do_not_add_up", None)]
    assert weight(complete) < weight(missing)  # capturing the missed amount is progress, even if it doesn't add up


def test_feedback_quotes_the_page_and_says_not_to_force_the_checks():
    text = feedback(check(parse_answer(answer(subtotal=None)), invoice_text(subtotal_label="Net Total")))
    assert "<excerpt>Net Total 165.00 EUR</excerpt>" in text
    assert "Don't change a value you read correctly just to make a check pass" in text
    assert ITEMS
