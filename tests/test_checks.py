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
    ({"vendor_bank_account": None}, ("bank_account_not_captured", None)),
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


def test_indian_digit_grouping_counts_as_printed():
    from docflow.checks import MONEY_RE, amount_renderings

    assert "1,45,970.00" in amount_renderings("145970.00") and "65,43,416.48" in amount_renderings("6543416.48")
    assert "970.00" in amount_renderings("970") and "1,00,00,000" in amount_renderings("10000000.00")
    found = [m.group() for m in MONEY_RE.finditer("Taxable 1,45,970.00 | Total ₹ 1,63,486.40 | 6,543,416.48")]
    assert found == ["1,45,970.00", "₹ 1,63,486.40", "6,543,416.48"]


def test_two_digit_year_dates_count_as_printed():
    from docflow.checks import date_renderings

    assert {"24-Jul-25", "5-Aug-25", "05/08/25"} <= set(date_renderings("2025-07-24") + date_renderings("2025-08-05"))


def test_a_tax_printed_in_parts_counts_as_printed():
    # India: CGST and SGST on separate lines, no single tax figure. The parts' lines are captured too.
    text = invoice_text(tax="15.68").replace("Tax (19%) 15.68 EUR", "CGST 9% 15.68 EUR\nSGST 9% 15.67 EUR")
    reading = parse_answer(answer(tax_amount="31.35"))
    assert codes(check(reading, text)) == []
    assert ("not_on_page", "tax_amount") in codes(check(parse_answer(answer(tax_amount="31.36")), text))


def test_a_printed_round_off_explains_a_small_difference_in_the_total():
    text = invoice_text(total="196.00") + "Round Off -0.35\n"
    assert codes(check(parse_answer(answer(total="196.00")), text)) == []
    assert ("amounts_do_not_add_up", None) in codes(check(parse_answer(answer(total="196.00")),
                                                          invoice_text(total="196.00")))


def test_repeated_and_zero_amounts_need_no_capturing():
    text = invoice_text(extra="Tax summary: taxable 165.00 tax 31.35\nFreight 0.00 Discount 0.00")
    assert check(parse_answer(answer()), text) == []
    assert ("amount_not_captured", None) in codes(check(parse_answer(answer()), invoice_text(extra="Freight 12.50")))


def test_on_a_scan_a_misread_character_is_tolerated_and_a_missing_value_weighs_little():
    ocr = invoice_text().replace("NW-1001", "NW-10O1").replace("196.35", "196.36").replace("DE287364519", "DE2873645I9")
    reading = parse_answer(answer())
    assert check(reading, ocr, scanned=True) == []  # O for 0, I for 1, one misread digit in a five-digit amount
    assert {("not_on_page", "total"), ("not_on_page", "vendor_vat_id")} <= set(codes(check(reading, ocr)))
    far = invoice_text().replace("Northwind Office Supplies GmbH", "Unreadable smudge").replace("PO-4500012345", "")
    problems = check(reading, far, scanned=True)
    assert set(codes(problems)) == {("not_found_by_ocr", "vendor_name"), ("not_found_by_ocr", "po_number")}
    # A required field OCR can't confirm weighs as much as a blank, so neither replaces the other; an optional
    # one weighs nothing, so the model is never pushed to drop a value it can see.
    assert weight(problems) == (3, 0)
    assert weight(check(parse_answer(answer(vendor_name=None)), far, scanned=True)) == weight(problems)
    assert weight(check(parse_answer(answer(po_number=None)), far, scanned=True)) == weight(problems)


def test_approximate_matching_needs_enough_characters():
    from docflow.checks import locate_approx

    assert locate_approx("Total 196.36 EUR", "19635", 1) and not locate_approx("Total 196.36 EUR", "1963", 1)
    assert not locate_approx("Total 186.38 EUR", "19635", 1)


def test_discount_lines_and_bracketed_rates_need_no_capturing():
    text = invoice_text(extra="Total Discount 12.40\nList price 52.00 (-20%)")
    assert check(parse_answer(answer()), text) == []


def test_a_missed_subtotal_shows_even_when_it_equals_the_only_item():
    text = invoice_text(items=[("Toner cartridge black", "1", "165.00", "165.00")])
    one_item = [{"description": "Toner cartridge black", "quantity": "1", "unit_price": "165.00", "amount": "165.00"}]
    problems = codes(check(parse_answer(answer(items=one_item, subtotal=None)), text))
    assert ("amount_not_captured", None) in problems


def test_a_bank_account_must_look_like_one():
    text = invoice_text(iban=None, extra="Bank: Axis Bank A/c No: 7611465419 UPI: shop@okaxis")
    assert check(parse_answer(answer(vendor_bank_account="A/c No: 7611465419")), text) == []
    for wrong in ("shop@okaxis", "U74999TG2016PTC112959", "1116/HD/AP/96GW"):
        problems = codes(check(parse_answer(answer(vendor_bank_account=wrong)), text + f"{wrong}\n"))
        assert ("misused_value", "vendor_bank_account") in problems


def test_a_labelled_account_number_that_was_not_captured_is_reported():
    text = invoice_text(iban=None, extra="Bank Details: Kotak Mahindra Bank\nAccount #: 1146860541\nIFSC: KKBK0000725")
    problems = check(parse_answer(answer(vendor_bank_account=None)), text)
    assert codes(problems) == [("bank_account_not_captured", None)] and "1146860541" in problems[0].message
    # the buyer's own account number is not the seller's
    text = invoice_text(iban=None, extra="Customer account no. 55501234")
    assert check(parse_answer(answer(vendor_bank_account=None)), text) == []


def test_an_item_code_is_not_the_invoice_number():
    items = [("669353 Might job order concern.", "6", "95.06", "570.36")]
    text = invoice_text(number=None, items=items, subtotal="570.36", tax="0.00", total="570.36")
    lines = [{"description": "Might job order concern.", "quantity": "6", "unit_price": "95.06", "amount": "570.36"}]
    reading = parse_answer(answer(items=lines, invoice_number="669353", subtotal="570.36", tax_amount="0.00",
                                  total="570.36"))
    assert ("misused_value", "invoice_number") in codes(check(reading, text))


def test_the_arithmetic_problem_points_at_printed_amounts_that_add_up():
    # A GST invoice: the model took the total as the subtotal and one IGST line as the tax.
    text = invoice_text(subtotal_label="Taxable Amount", subtotal="165.00", tax="20.00", total="196.35").replace(
        "Tax (19%) 20.00 EUR", "IGST 12% 20.00 EUR\nIGST 18% 11.35 EUR")
    problems = check(parse_answer(answer(subtotal="196.35", tax_amount="20.00")), text)
    messages = " ".join(p.message for p in problems)
    assert ("tax_in_parts", "tax_amount") in codes(problems) and "20.00 + 11.35 = 31.35" in messages
    assert "165.00 + 31.35 = 196.35" in messages and "may be the subtotal" in messages


def test_the_line_item_problem_points_at_the_amounts_before_tax():
    items = [("Printer paper A4 (500 sheets)", "10", "45.00", "53.55"), ("Toner cartridge black", "2", "120.00", "142.80")]
    lines = [{"description": "Printer paper A4 (500 sheets)", "quantity": "10", "amount": "53.55"},
             {"description": "Toner cartridge black", "quantity": "2", "amount": "142.80"}]
    problems = check(parse_answer(answer(items=lines)), invoice_text(items=items))
    hint = next(p.message for p in problems if p.code == "line_items_do_not_add_up")
    assert "45.00, 120.00" in hint and "before tax" in hint


def test_a_bank_account_needs_a_bank_label():
    text = invoice_text(iban=None, extra="Ack No. : 112526156507263")
    problems = codes(check(parse_answer(answer(vendor_bank_account="112526156507263")), text))
    assert ("misused_value", "vendor_bank_account") in problems
    text = invoice_text(iban=None, extra="Bank Details:\nHDFC Bank\n112526156507263")
    assert check(parse_answer(answer(vendor_bank_account="112526156507263")), text) == []


def test_an_amount_copied_from_the_wrong_line_is_reported():
    gst = invoice_text(subtotal_label="Taxable Amount", tax="15.68", total="196.35").replace(
        "Tax (19%) 15.68 EUR", "CGST 9.5% 15.68 EUR\nSGST 9.5% 15.67 EUR\nTotal Discount 22.80 EUR\nRound Off 0.04")
    tax_from_discount = check(parse_answer(answer(tax_amount="22.80")), gst)
    message = next(p.message for p in tax_from_discount if p.code == "misused_value")
    assert "Total Discount 22.80 EUR" in message and "15.68 + 15.67 = 31.35" in message
    assert ("misused_value", "tax_amount") in codes(check(parse_answer(answer(tax_amount="0.04")), gst))
    assert ("misused_value", "tax_amount") in codes(check(parse_answer(answer(tax_amount="165.00")), gst))


def test_a_total_taken_from_an_item_row_is_reported():
    # A GST row prints the line's amount with tax; the Total line prints the rounded total.
    items = [("Toner cartridge black", "1", "165.00", "196.36")]
    text = invoice_text(items=items, subtotal="165.00", tax="31.35", total="196.00") + "Round Off -0.35\n"
    lines = [{"description": "Toner cartridge black", "quantity": "1", "unit_price": "165.00", "amount": "196.36"}]
    problems = check(parse_answer(answer(items=lines, total="196.36")), text)
    message = next(p.message for p in problems if p.code == "misused_value")
    assert "isn't the document's total" in message and "Total Due 196.00 EUR" in message


def test_a_calculated_total_is_pointed_at_the_printed_one():
    problems = check(parse_answer(answer(total="200.00")), invoice_text())
    message = next(p.message for p in problems if p.code == "not_on_page")
    assert "Lines that print a total: <excerpt>Total Due 196.35 EUR</excerpt>" in message
