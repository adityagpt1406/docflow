"""Completeness guardrail: everything that looks like invoice data must be accounted for.

Every money amount, date, tax ID, IBAN and purchase-order reference printed on an invoice has to be covered by
an extracted field or line item (or sit on a line we deliberately ignore, such as "Delivery date").
Anything left over means the extractor missed something: a discount line, an unrecognised
due-date label, a PO reference in an unfamiliar format. The document then goes to review, so
missing data can never be silently auto-approved. Works for every extractor (heuristic or LLM)
because it only relies on evidence spans.
"""

from __future__ import annotations

import re
from typing import Any

from docflow.extraction.base import AMOUNT_FIELDS, DATE_FIELDS, ExtractionResult
from docflow.extraction.heuristic import IGNORE, label_occurrences
from docflow.guardrails.pii import find_ibans
from docflow.normalize import find_date
from docflow.validation.rules import VAT_FORMATS

TAX_ID_RE = re.compile(r"\b(?:[A-Z]{2}[0-9A-Z]{8,12}|\d{2}-\d{7})\b")

MONEY_RE = re.compile(r"(?<![\w.,/-])-?\(?(?:[$€£₹¥]\s?)?\d{1,3}(?:[.,'\u00a0]\d{3})*[.,]\d{2}\)?(?![\d.,]*\d)(?!\s?%)")


def _compact(value: str | None) -> str:
    return re.sub(r"[^A-Z0-9]", "", (value or "").upper())


def check_completeness(text: str, result: ExtractionResult, po_pattern: str | None,
                       own_vat_ids: set[str] | None = None) -> dict[str, list[str]]:
    """Coverage is type-specific: only amount fields/line items account for amounts, only date
    fields account for dates (a currency symbol on a line must not 'cover' an unread subtotal)."""
    def spans(names: frozenset[str] | set[str]) -> list:
        return [fv.evidence for n, fv in result.fields.items()
                if n in names and fv.evidence is not None and fv.value is not None]

    amount_spans = spans(AMOUNT_FIELDS) + [li.evidence for li in result.line_items if li.evidence is not None]
    date_spans = spans(DATE_FIELDS)
    lines: list[tuple[int, int, str]] = []
    pos = 0
    for line in text.split("\n"):
        lines.append((pos, pos + len(line), line))
        pos += len(line) + 1
    ignored = {o.start for o in label_occurrences(text) if o.field == IGNORE}
    findings: dict[str, list[str]] = {"amounts": [], "dates": [], "po_references": [], "tax_ids": [], "ibans": []}
    for start, end, line in lines:
        if any(start <= i <= end for i in ignored):
            continue
        if MONEY_RE.search(line) and not any(start <= s.start <= end for s in amount_spans):
            findings["amounts"].append(line.strip()[:120])
        if find_date(line) and not any(start <= s.start <= end for s in date_spans):
            findings["dates"].append(line.strip()[:120])
    if po_pattern:
        extracted = _compact(result.field("po_number").value)
        findings["po_references"] = [m.group(0) for m in re.finditer(po_pattern, text)
                                     if _compact(m.group(0)) != extracted]
    known_tax_ids = {_compact(result.field("vendor_vat_id").value)} | {_compact(v) for v in (own_vat_ids or set())}
    for m in TAX_ID_RE.finditer(text):
        token = _compact(m.group(0))
        pattern = VAT_FORMATS.get(token[:2])
        is_tax_id = bool(pattern and re.fullmatch(pattern, token)) or bool(re.fullmatch(r"\d{2}-\d{7}", m.group(0)))
        if is_tax_id and token not in known_tax_ids:
            findings["tax_ids"].append(m.group(0))
    extracted_iban = _compact(result.field("vendor_iban").value)
    findings["ibans"] = [f.value for f in find_ibans(text) if _compact(f.value) != extracted_iban]
    return findings


def completeness_reasons(findings: dict[str, Any]) -> list[str]:
    names = {"amounts": "unaccounted_amounts", "dates": "unaccounted_dates",
             "po_references": "unaccounted_po_reference",
             "tax_ids": "unaccounted_tax_id", "ibans": "unaccounted_iban"}
    return [f"completeness:{names[k]}" for k, v in findings.items() if v]
