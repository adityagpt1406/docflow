"""Business and consistency rules.

Two categories, because they mean different things:
* ``consistency`` rules detect extraction errors (arithmetic does not add up, impossible dates,
  bad checksums). They lower the confidence of the fields involved.
* ``business`` rules detect documents that are correctly read but must not be paid blindly
  (unknown vendor, changed bank details, duplicates, PO overruns). They never touch field
  confidence; they block auto-approval.

Every rule is registered in ``RULE_CATALOG`` (code -> severity, category, description), which is
served to the UI and documented in the README.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from decimal import Decimal

from docflow.extraction.base import REQUIRED_FIELDS, InvoiceView
from docflow.guardrails.pii import iban_ok
from docflow.validation.reference import POInfo, VendorMatch

ERROR, WARNING = "error", "warning"
CONSISTENCY, BUSINESS = "consistency", "business"

RULE_CATALOG: dict[str, dict[str, str]] = {}


def _register(code: str, severity: str, category: str, description: str) -> None:
    RULE_CATALOG[code] = {"severity": severity, "category": category, "description": description}


_register("missing_required_field", ERROR, CONSISTENCY, "A required field could not be extracted")
_register("total_mismatch", ERROR, CONSISTENCY, "Subtotal + tax does not equal the total")
_register("line_items_sum_mismatch", ERROR, CONSISTENCY, "Line items do not add up to the subtotal")
_register("line_item_math", WARNING, CONSISTENCY, "Quantity x unit price does not equal the line amount")
_register("future_invoice_date", ERROR, CONSISTENCY, "Invoice date is in the future")
_register("due_before_invoice_date", ERROR, CONSISTENCY, "Due date is before the invoice date")
_register("iban_invalid_checksum", ERROR, CONSISTENCY, "IBAN fails the ISO 13616 mod-97 checksum")
_register("vat_id_invalid_format", WARNING, CONSISTENCY, "VAT ID does not match its country format")
_register("unsupported_currency", ERROR, BUSINESS, "Currency is not accepted for payment")
_register("negative_total", ERROR, BUSINESS, "Total is negative (credit notes are handled manually)")
_register("tax_rate_unusual", WARNING, BUSINESS, "Tax is more than 30% of the subtotal")
_register("stale_invoice_date", WARNING, BUSINESS, "Invoice is older than the configured maximum age")
_register("unknown_vendor", ERROR, BUSINESS, "Vendor is not in the vendor master")
_register("vendor_name_mismatch", WARNING, CONSISTENCY,
          "Vendor name differs from the vendor master record with the same VAT ID")
_register("vendor_match_ambiguous", WARNING, BUSINESS, "Vendor name matches more than one master record")
_register("currency_differs_from_vendor", WARNING, BUSINESS, "Currency differs from the vendor's usual currency")
_register("vat_id_mismatch", ERROR, BUSINESS, "VAT ID differs from the vendor master record")
_register("iban_mismatch", ERROR, BUSINESS,
          "Bank details differ from the vendor master record (common payment-fraud pattern)")
_register("iban_not_on_file", ERROR, BUSINESS,
          "Invoice shows bank details but the vendor master has none on file (verify before paying)")
_register("duplicate_invoice", ERROR, BUSINESS, "Same vendor and invoice number was already received")
_register("possible_duplicate", WARNING, BUSINESS, "Same vendor, date and total as another invoice")
_register("po_not_found", ERROR, BUSINESS, "Referenced purchase order does not exist")
_register("po_vendor_mismatch", ERROR, BUSINESS, "Purchase order belongs to a different vendor")
_register("po_closed", ERROR, BUSINESS, "Purchase order is not open")
_register("po_amount_exceeded", ERROR, BUSINESS, "Invoice total exceeds the remaining purchase-order amount")

VAT_FORMATS = {
    "DE": r"DE\d{9}", "AT": r"ATU\d{8}", "FR": r"FR[0-9A-Z]{2}\d{9}", "NL": r"NL\d{9}B\d{2}",
    "IT": r"IT\d{11}", "ES": r"ES[0-9A-Z]\d{7}[0-9A-Z]", "BE": r"BE[01]\d{9}", "GB": r"GB(\d{9}|\d{12})",
    "IE": r"IE\d[0-9A-Z+*]\d{5}[A-W][A-I]?", "PL": r"PL\d{10}", "SE": r"SE\d{12}", "DK": r"DK\d{8}",
}
FIELD_LABELS = {
    "vendor_name": "Vendor", "invoice_number": "Invoice number", "invoice_date": "Invoice date",
    "currency": "Currency", "total": "Total",
}


@dataclass
class Issue:
    code: str
    message: str
    fields: list[str] = field(default_factory=list)
    severity: str = ""
    category: str = ""

    def __post_init__(self) -> None:
        meta = RULE_CATALOG[self.code]
        self.severity = self.severity or meta["severity"]
        self.category = self.category or meta["category"]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class RuleContext:
    today: date
    vendor_match: VendorMatch | None
    po: POInfo | None
    duplicates: list[str]
    similar: list[str]
    allowed_currencies: set[str]
    tolerance: Decimal
    max_age_days: int
    po_tolerance_pct: Decimal = Decimal("5")


Rule = Callable[[InvoiceView, RuleContext], list[Issue]]


def _compact(value: str | None) -> str:
    return re.sub(r"[\s.\-]", "", value or "").upper()


def rule_required(inv: InvoiceView, ctx: RuleContext) -> list[Issue]:
    return [Issue("missing_required_field", f"{FIELD_LABELS[name]} is missing", [name])
            for name in REQUIRED_FIELDS if inv.str(name) is None]


def rule_amounts(inv: InvoiceView, ctx: RuleContext) -> list[Issue]:
    issues: list[Issue] = []
    sub, tax, total = inv.amount("subtotal"), inv.amount("tax_amount"), inv.amount("total")
    if sub is not None and tax is not None and total is not None and abs(sub + tax - total) > ctx.tolerance:
        issues.append(Issue("total_mismatch", f"Subtotal {sub} + tax {tax} = {sub + tax}, but the total is {total}",
                            ["subtotal", "tax_amount", "total"]))
    elif sub is not None and tax is None and total is not None and abs(sub - total) > ctx.tolerance:
        issues.append(Issue("total_mismatch", f"No tax is shown, but the subtotal {sub} differs from the total {total}",
                            ["subtotal", "total"]))
    lines = inv.line_amounts()
    if lines:
        line_sum = sum(lines, Decimal("0"))
        target = sub if sub is not None else (total - tax if total is not None and tax is not None else None)
        if target is None and total is not None and tax is None:
            target = total
        if target is not None and abs(line_sum - target) > ctx.tolerance * max(1, len(lines)):
            issues.append(Issue("line_items_sum_mismatch",
                                f"Line items add up to {line_sum}, but the subtotal is {target}",
                                ["subtotal" if sub is not None else "total"]))
    for i, li in enumerate(inv.result.line_items):
        if li.quantity and li.unit_price and li.amount:
            expected = Decimal(li.quantity) * Decimal(li.unit_price)
            if abs(expected - Decimal(li.amount)) > ctx.tolerance:
                issues.append(Issue("line_item_math",
                                    f"Line {i + 1}: {li.quantity} x {li.unit_price} = {expected:.2f}, "
                                    f"but the line amount is {li.amount}", [f"line_items.{i}"]))
    if total is not None and total < 0:
        issues.append(Issue("negative_total", f"Total is negative ({total})", ["total"]))
    if sub is not None and tax is not None and sub > 0 and tax / sub > Decimal("0.30"):
        issues.append(Issue("tax_rate_unusual", f"Tax is {tax / sub:.1%} of the subtotal", ["tax_amount"]))
    return issues


def rule_dates(inv: InvoiceView, ctx: RuleContext) -> list[Issue]:
    issues: list[Issue] = []
    issued, due = inv.date("invoice_date"), inv.date("due_date")
    if issued and issued > ctx.today + timedelta(days=1):
        issues.append(Issue("future_invoice_date", f"Invoice date {issued} is in the future", ["invoice_date"]))
    if issued and (ctx.today - issued).days > ctx.max_age_days:
        issues.append(Issue("stale_invoice_date", f"Invoice is {(ctx.today - issued).days} days old",
                            ["invoice_date"]))
    if issued and due and due < issued:
        issues.append(Issue("due_before_invoice_date", f"Due date {due} is before the invoice date {issued}",
                            ["due_date", "invoice_date"]))
    return issues


def rule_currency(inv: InvoiceView, ctx: RuleContext) -> list[Issue]:
    issues: list[Issue] = []
    currency = inv.str("currency")
    if currency and currency not in ctx.allowed_currencies:
        issues.append(Issue("unsupported_currency", f"{currency} is not an accepted currency", ["currency"]))
    vm = ctx.vendor_match
    if currency and vm and vm.vendor.default_currency and currency != vm.vendor.default_currency:
        issues.append(Issue("currency_differs_from_vendor",
                            f"{vm.vendor.name} usually invoices in {vm.vendor.default_currency}", ["currency"]))
    return issues


def rule_vendor(inv: InvoiceView, ctx: RuleContext) -> list[Issue]:
    issues: list[Issue] = []
    vm = ctx.vendor_match
    if inv.str("vendor_name") and vm is None:
        issues.append(Issue("unknown_vendor", f"'{inv.str('vendor_name')}' is not in the vendor master",
                            ["vendor_name"]))
    if vm and vm.method == "vat_id" and inv.str("vendor_name"):
        issues.append(Issue("vendor_name_mismatch", f"'{inv.str('vendor_name')}' doesn't match {vm.vendor.name}, the "
                            "vendor on file for this VAT ID", ["vendor_name"]))
    if vm and vm.method == "name" and vm.runner_up_score >= vm.score - 3:
        issues.append(Issue("vendor_match_ambiguous", "Vendor name is close to more than one master record",
                            ["vendor_name"]))
    vat = inv.str("vendor_vat_id")
    if vat:
        compact = _compact(vat)
        pattern = VAT_FORMATS.get(compact[:2])
        if pattern and not re.fullmatch(pattern, compact):
            issues.append(Issue("vat_id_invalid_format", f"{vat} does not match the {compact[:2]} VAT format",
                                ["vendor_vat_id"]))
        if vm and vm.vendor.vat_id and compact != _compact(vm.vendor.vat_id):
            issues.append(Issue("vat_id_mismatch", f"VAT ID {vat} differs from the master record "
                                f"({vm.vendor.vat_id})", ["vendor_vat_id"]))
    iban = inv.str("vendor_iban")
    if iban:
        if not iban_ok(iban):
            issues.append(Issue("iban_invalid_checksum", f"{iban} is not a valid IBAN", ["vendor_iban"]))
        elif vm and vm.vendor.iban and _compact(iban) != _compact(vm.vendor.iban):
            issues.append(Issue("iban_mismatch", "Bank details differ from the vendor master record. Confirm the "
                                "change with the vendor through a known contact before paying.", ["vendor_iban"]))
        elif vm and not vm.vendor.iban:
            issues.append(Issue("iban_not_on_file", "The invoice shows bank details, but none are on file for this "
                                "vendor. Verify them through a known contact before paying.", ["vendor_iban"]))
    return issues


def rule_duplicates(inv: InvoiceView, ctx: RuleContext) -> list[Issue]:
    if ctx.duplicates:
        return [Issue("duplicate_invoice", f"Invoice {inv.str('invoice_number')} from this vendor was already "
                      f"received ({len(ctx.duplicates)} earlier document(s))", ["invoice_number"])]
    if ctx.similar:
        return [Issue("possible_duplicate", "Another invoice from this vendor has the same date and total",
                      ["total", "invoice_date"])]
    return []


def rule_purchase_order(inv: InvoiceView, ctx: RuleContext) -> list[Issue]:
    po_number = inv.str("po_number")
    if not po_number:
        return []
    po = ctx.po
    if po is None:
        return [Issue("po_not_found", f"Purchase order {po_number} does not exist", ["po_number"])]
    issues: list[Issue] = []
    if ctx.vendor_match and po.vendor_id != ctx.vendor_match.vendor.id:
        issues.append(Issue("po_vendor_mismatch", f"Purchase order {po_number} belongs to another vendor",
                            ["po_number"]))
    if po.status != "open":
        issues.append(Issue("po_closed", f"Purchase order {po_number} is {po.status}", ["po_number"]))
    total = inv.amount("total")
    allowed = po.remaining * (1 + ctx.po_tolerance_pct / 100) + ctx.tolerance
    if total is not None and inv.str("currency") == po.currency and total > allowed:
        issues.append(Issue("po_amount_exceeded", f"Total {total} exceeds the remaining PO amount {po.remaining}",
                            ["total", "po_number"]))
    return issues


RULES: tuple[Rule, ...] = (rule_required, rule_amounts, rule_dates, rule_currency, rule_vendor,
                           rule_duplicates, rule_purchase_order)


def run_rules(inv: InvoiceView, ctx: RuleContext) -> list[Issue]:
    issues: list[Issue] = []
    for rule in RULES:
        issues.extend(rule(inv, ctx))
    return issues
