"""Confidence scoring: combine independent signals into per-field and document confidence.

Signals (each recorded as a human-readable reason shown in the review UI):
* extractor confidence (label specificity for the heuristic, self-report for LLMs)
* grounding: value found in the source text (else x0.5 and never above 0.5: possible hallucination)
* consistency: arithmetic adds up (amounts boosted) or fails (amounts capped)
* reference data: vendor / IBAN / VAT / PO verified against master data
* agreement: an independent extractor produced the same value (boost) or a different one (penalty)

Document confidence = the minimum over required fields (weakest-link), which is the right
aggregate for straight-through processing: one wrong field makes the whole posting wrong.
"""

from __future__ import annotations

from decimal import Decimal

from docflow.extraction.base import REQUIRED_FIELDS, ExtractionResult, InvoiceView
from docflow.extraction.postprocess import FILLED_REASON
from docflow.normalize import DAYFIRST_BY_CURRENCY, compact_upper
from docflow.validation.reference import POInfo, VendorMatch
from docflow.validation.rules import CONSISTENCY, ERROR, Issue


def compute_agreement(primary: ExtractionResult, other: ExtractionResult | None) -> dict[str, bool]:
    if other is None:
        return {}
    agreement: dict[str, bool] = {}
    for name, fv in primary.fields.items():
        if FILLED_REASON in fv.reasons:
            continue  # the value came from `other`; agreeing with itself would be a free boost
        theirs = other.fields.get(name)
        if fv.value is None and theirs is not None and theirs.value is not None:
            fv.reasons.append("other_extractor_found_value")
            continue
        if fv.value is None or theirs is None or theirs.value is None:
            continue
        agreement[name] = fv.value.casefold() == theirs.value.casefold()
    return agreement


def score_result(result: ExtractionResult, issues: list[Issue], grounding: dict[str, bool],
                 agreement: dict[str, bool], vendor_match: VendorMatch | None, po: POInfo | None,
                 tolerance: Decimal) -> float:
    inconsistent = {f for i in issues if i.category == CONSISTENCY and i.severity == ERROR for f in i.fields}
    soft = {f for i in issues if i.category == CONSISTENCY and i.severity != ERROR for f in i.fields}
    inv = InvoiceView(result)

    for name, fv in result.fields.items():
        if fv.value is None or fv.source == "human":
            continue
        if grounding.get(name) is False:
            fv.penalize(0.5, "not_found_in_document")
        if name in agreement:
            if agreement[name]:
                fv.boost(0.95, "independent_extractor_agrees")
            else:
                fv.penalize(0.7, "independent_extractor_disagrees")

    grounded_amounts = all(grounding.get(n, False) for n in ("subtotal", "tax_amount", "total"))
    sub, tax, total = inv.amount("subtotal"), inv.amount("tax_amount"), inv.amount("total")
    lines = inv.line_amounts()
    if sub is not None and tax is not None and total is not None and grounded_amounts \
            and abs(sub + tax - total) <= tolerance:
        for name in ("subtotal", "tax_amount", "total"):
            result.field(name).boost(0.97, "arithmetic_consistent")
    elif total is not None and grounding.get("total") and lines and tax is None and sub is None \
            and abs(sum(lines, Decimal("0")) - total) <= tolerance * len(lines):
        result.field("total").boost(0.95, "line_items_sum_to_total")

    vendor_fv = result.field("vendor_name")
    if vendor_fv.value is not None and vendor_fv.source != "human":
        if vendor_match is None:
            vendor_fv.cap(0.5, "vendor_not_in_master")
        elif vendor_match.method != "name":
            # The vendor was found through its VAT ID, so the *name* read from the page is unconfirmed: a model
            # may return the buyer's name or an e-mail address here. A person checks it.
            vendor_fv.cap(0.5, "name_differs_from_vendor_master")
        elif vendor_match.score >= 95 and grounding.get("vendor_name"):
            vendor_fv.boost(0.97, "vendor_master_match")
    if vendor_match:
        iban, vat = result.field("vendor_iban"), result.field("vendor_vat_id")
        master = vendor_match.vendor
        if iban.value and master.iban and compact_upper(iban.value) == compact_upper(master.iban):
            iban.boost(0.98, "matches_vendor_master")
        if vat.value and master.vat_id and compact_upper(vat.value) == compact_upper(master.vat_id):
            vat.boost(0.98, "matches_vendor_master")
        currency_fv = result.field("currency")
        if currency_fv.value and currency_fv.value == vendor_match.vendor.default_currency:
            currency_fv.boost(0.95, "matches_vendor_currency")
        if vendor_match.vendor.country and currency_fv.value:
            vendor_dayfirst = None if vendor_match.vendor.country == "CA" else vendor_match.vendor.country != "US"
            if vendor_dayfirst is not None and DAYFIRST_BY_CURRENCY.get(currency_fv.value) == vendor_dayfirst:
                for name in ("invoice_date", "due_date"):
                    fv = result.field(name)
                    if "day_month_order_from_currency_locale" in fv.reasons and fv.value:
                        fv.confidence = min(0.96, round(fv.confidence / 0.97, 4))
                        fv.reasons.append("date_order_matches_vendor_country")
        po_fv = result.field("po_number")
        if po_fv.value and po and po.vendor_id == vendor_match.vendor.id:
            po_fv.boost(0.97, "po_verified")

    for name, fv in result.fields.items():
        if fv.value is None or fv.source == "human":
            continue
        if name in inconsistent:
            fv.cap(0.5, "inconsistent_with_other_fields")
        elif name in soft:
            fv.penalize(0.9, "validation_warning")
        if grounding.get(name) is False:
            fv.cap(0.5, "not_found_in_document")  # invariant: no other signal can vouch for a value not on the page
        fv.confidence = round(min(max(fv.confidence, 0.0), 1.0), 4)

    return round(min(result.field(name).confidence for name in REQUIRED_FIELDS), 4)
