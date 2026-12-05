from datetime import date
from decimal import Decimal

import pytest

from docflow.extraction.base import ExtractionResult, FieldValue, InvoiceView, LineItem
from docflow.guardrails.injection import InjectionResult
from docflow.routing import decide
from docflow.scoring import compute_agreement, score_result
from docflow.validation.reference import POInfo, VendorMatch, VendorRecord, match_vendor, normalize_vendor_name
from docflow.validation.rules import RULE_CATALOG, RuleContext, run_rules
from tests.conftest import make_settings

TODAY = date(2026, 11, 15)
VENDOR = VendorRecord("V001", "Northwind Office Supplies GmbH", ["Northwind"], "DE287364519",
                      "DE89370400440532013000", "DE", "EUR")
CLEAN = {"vendor_name": "Northwind Office Supplies GmbH", "vendor_vat_id": "DE287364519",
         "vendor_iban": "DE89370400440532013000", "invoice_number": "NW-1", "invoice_date": "2026-11-02",
         "due_date": "2026-12-02", "po_number": None, "currency": "EUR", "subtotal": "100.00",
         "tax_amount": "19.00", "total": "119.00"}


def make_result(confidence=0.95, items=(("Widget", "2", "50.00", "100.00"),), **changes) -> ExtractionResult:
    result = ExtractionResult.empty("test")
    for name, value in (CLEAN | changes).items():
        result.fields[name] = FieldValue(value=value, raw=value, confidence=confidence if value else 0.0)
    result.line_items = [LineItem(description=d, quantity=q, unit_price=u, amount=a, confidence=0.9)
                         for d, q, u, a in items]
    return result


def ctx(**kw) -> RuleContext:
    base = dict(today=TODAY, vendor_match=VendorMatch(VENDOR, 100.0, "name"), po=None, duplicates=[], similar=[],
                allowed_currencies={"EUR", "USD", "GBP"}, tolerance=Decimal("0.02"), max_age_days=365)
    return RuleContext(**(base | kw))


def codes(result, context=None):
    return {i.code for i in run_rules(InvoiceView(result), context or ctx())}


def test_clean_invoice_raises_nothing():
    assert codes(make_result()) == set()


@pytest.mark.parametrize("changes,context,expected", [
    ({"invoice_number": None}, {}, "missing_required_field"),
    ({"total": "120.00"}, {}, "total_mismatch"),
    ({"tax_amount": None, "total": "150.00"}, {}, "total_mismatch"),
    ({"subtotal": "90.00", "total": "109.00"}, {}, "line_items_sum_mismatch"),
    ({"invoice_date": "2027-01-01", "due_date": "2027-02-01"}, {}, "future_invoice_date"),
    ({"invoice_date": "2024-01-01", "due_date": "2024-02-01"}, {}, "stale_invoice_date"),
    ({"due_date": "2026-10-01"}, {}, "due_before_invoice_date"),
    ({"currency": "SEK"}, {}, "unsupported_currency"),
    ({"currency": "USD"}, {}, "currency_differs_from_vendor"),
    ({}, {"vendor_match": None}, "unknown_vendor"),
    ({"vendor_vat_id": "DE12345"}, {}, "vat_id_invalid_format"),
    ({"vendor_vat_id": "DE999999999"}, {}, "vat_id_mismatch"),
    ({"vendor_iban": "DE89370400440532013001"}, {}, "iban_invalid_checksum"),
    ({"vendor_iban": "GB15MIDL40051512345678"}, {}, "iban_mismatch"),
    ({}, {"duplicates": ["d1"]}, "duplicate_invoice"),
    ({}, {"similar": ["d1"]}, "possible_duplicate"),
    ({"po_number": "PO-1"}, {}, "po_not_found"),
    ({"po_number": "PO-1"}, {"po": POInfo("PO-1", "V999", Decimal("500"), Decimal(0), "EUR", "open")}, "po_vendor_mismatch"),
    ({"po_number": "PO-1"}, {"po": POInfo("PO-1", "V001", Decimal("500"), Decimal(0), "EUR", "closed")}, "po_closed"),
    ({"po_number": "PO-1"}, {"po": POInfo("PO-1", "V001", Decimal("100"), Decimal(0), "EUR", "open")}, "po_amount_exceeded"),
    ({"subtotal": "-100.00", "tax_amount": "0.00", "total": "-100.00"}, {}, "negative_total"),
    ({"tax_amount": "40.00", "total": "140.00"}, {}, "tax_rate_unusual"),
])
def test_each_rule_fires(changes, context, expected):
    items = (("Widget", "1", "-100.00", "-100.00"),) if expected == "negative_total" else (("Widget", "2", "50.00", "100.00"),)
    assert expected in codes(make_result(items=items, **changes), ctx(**context))


def test_iban_not_on_file_for_vendor_without_bank_details():
    vendor = VendorRecord("V002", "Contoso", [], None, None, "US", "USD")
    assert "iban_not_on_file" in codes(make_result(currency="USD"), ctx(vendor_match=VendorMatch(vendor, 100, "name")))


def test_line_item_math_warning_and_catalog():
    result = make_result(items=(("Widget", "2", "40.00", "100.00"),))
    assert "line_item_math" in codes(result)
    assert all({"severity", "category", "description"} <= set(meta) for meta in RULE_CATALOG.values())


def test_vendor_matching():
    assert normalize_vendor_name("Northwind Office Supplies GmbH") == "northwind office supplies"
    assert match_vendor("NORTHWIND OFFICE SUPPLIES", None, [VENDOR], 88).vendor.id == "V001"
    assert match_vendor("Globex Industrial", None, [VENDOR], 88) is None
    renamed = match_vendor("Northwind Group", "DE 287 364 519", [VENDOR], 88)
    assert renamed.method == "vat_id"


# -- scoring ---------------------------------------------------------------------------
def test_scoring_boosts_consistent_amounts_and_caps_inconsistent_ones():
    good = make_result(confidence=0.85)
    grounding = {k: True for k in CLEAN}
    score_result(good, [], grounding, {}, VendorMatch(VENDOR, 100, "name"), None, Decimal("0.02"))
    assert good.fields["total"].confidence == 0.97 and "arithmetic_consistent" in good.fields["total"].reasons
    assert good.fields["vendor_name"].confidence == 0.97

    bad = make_result(total="120.00")
    issues = run_rules(InvoiceView(bad), ctx())
    doc_conf = score_result(bad, issues, grounding, {}, VendorMatch(VENDOR, 100, "name"), None, Decimal("0.02"))
    assert bad.fields["total"].confidence == 0.5 and doc_conf == 0.5


def test_business_errors_do_not_change_extraction_confidence():
    result = make_result(confidence=0.95)
    issues = run_rules(InvoiceView(result), ctx(duplicates=["d1"]))
    score_result(result, issues, {k: True for k in CLEAN}, {}, VendorMatch(VENDOR, 100, "name"), None, Decimal("0.02"))
    assert result.fields["invoice_number"].confidence == 0.95


def test_ungrounded_values_are_halved_and_human_values_untouched():
    result = make_result(confidence=0.9)
    result.fields["po_number"] = FieldValue(value="PO-77", confidence=0.9)
    result.fields["due_date"].source = "human"
    grounding = {k: True for k in CLEAN} | {"po_number": False, "due_date": False}
    score_result(result, [], grounding, {}, VendorMatch(VENDOR, 100, "name"), None, Decimal("0.02"))
    assert result.fields["po_number"].confidence == 0.45
    assert result.fields["due_date"].confidence == 0.9


def test_agreement_between_extractors():
    primary, other = make_result(confidence=0.8), make_result(confidence=0.8, invoice_number="NW-2")
    agreement = compute_agreement(primary, other)
    assert agreement["total"] is True and agreement["invoice_number"] is False
    score_result(primary, [], {k: True for k in CLEAN}, agreement, VendorMatch(VENDOR, 100, "name"), None,
                 Decimal("0.02"))
    assert primary.fields["invoice_date"].confidence == 0.95
    assert primary.fields["invoice_number"].confidence == pytest.approx(0.56)


# -- routing ---------------------------------------------------------------------------
NO_INJECTION = InjectionResult(False, 0)


def route(result, tmp_path, issues=(), injection=NO_INJECTION, doc_type="invoice", **settings):
    return decide(doc_type, result, list(issues), injection, make_settings(tmp_path, **settings), today=TODAY)


def test_clean_high_confidence_invoice_is_auto_approved(tmp_path):
    decision = route(make_result(), tmp_path)
    assert (decision.route, decision.reasons) == ("auto_approve", [])


@pytest.mark.parametrize("kwargs,reason", [
    ({"result": make_result(confidence=0.7)}, "low_confidence:vendor_name"),
    ({"result": make_result(subtotal="20000.00", tax_amount="0.00", total="20000.00")}, "amount_over_approval_limit"),
    ({"result": make_result(), "injection": InjectionResult(True, 5)}, "prompt_injection_suspected"),
    ({"result": None, "doc_type": "contract"}, "unsupported_document_type:contract"),
])
def test_review_reasons(tmp_path, kwargs, reason):
    assert reason in route(tmp_path=tmp_path, **kwargs).reasons


def test_degraded_extraction_and_missing_values_force_review(tmp_path):
    result = make_result()
    result.degraded = True
    result.fields["due_date"] = FieldValue(value=None, reasons=["label_found_value_missing"])
    reasons = route(result, tmp_path).reasons
    assert "degraded_extraction" in reasons and "missing_value:due_date" in reasons


def test_shadow_mode_records_what_would_have_happened(tmp_path):
    decision = route(make_result(), tmp_path, shadow_mode=True)
    assert (decision.route, decision.would_route) == ("review", "auto_approve")
    assert "shadow_mode" in decision.reasons


def test_fraud_signals_and_large_amounts_raise_priority(tmp_path):
    small = route(make_result(confidence=0.7), tmp_path).priority
    fraud = route(make_result(confidence=0.7), tmp_path, injection=InjectionResult(True, 5)).priority
    big = route(make_result(subtotal="9000.00", tax_amount="0.00", total="9000.00", confidence=0.7), tmp_path).priority
    assert fraud > small and big > small


# -- regressions found by running the model path (see notebooks/docflow_colab.ipynb) -----------------
def test_vendor_found_only_by_vat_id_does_not_vouch_for_the_name():
    # A model returned the sender's e-mail address as the vendor name; the VAT ID still matched the master.
    result = make_result(confidence=0.95, vendor_name="billing@northwind.example")
    vat_match = VendorMatch(VENDOR, 100.0, "vat_id")
    issues = run_rules(InvoiceView(result), ctx(vendor_match=vat_match))
    assert "vendor_name_mismatch" in {i.code for i in issues}
    score_result(result, issues, {k: True for k in CLEAN}, {}, vat_match, None, Decimal("0.02"))
    assert result.fields["vendor_name"].confidence <= 0.5
    assert "name_differs_from_vendor_master" in result.fields["vendor_name"].reasons


def test_no_signal_can_lift_a_value_that_is_not_on_the_page():
    result = make_result(confidence=0.95)
    grounding = {k: True for k in CLEAN} | {"currency": False, "invoice_number": False}
    agreement = {"invoice_number": True}  # even a second extractor agreeing
    score_result(result, [], grounding, agreement, VendorMatch(VENDOR, 100, "name"), None, Decimal("0.02"))
    assert result.fields["currency"].confidence == 0.5  # matches the vendor's usual currency, still capped
    assert result.fields["invoice_number"].confidence == 0.5


def test_a_filled_value_never_counts_as_the_extractors_agreeing():
    from docflow.extraction.postprocess import FILLED_REASON

    primary, other = make_result(confidence=0.8), make_result(confidence=0.8)
    primary.fields["subtotal"].reasons.append(FILLED_REASON)
    agreement = compute_agreement(primary, other)
    assert "subtotal" not in agreement and agreement["total"] is True
