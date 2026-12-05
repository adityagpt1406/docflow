"""Canonicalise raw extractor output (any provider) into typed, comparable values."""

from __future__ import annotations

import re

from docflow.extraction.base import AMOUNT_FIELDS, DATE_FIELDS, FIELD_NAMES, ExtractionResult
from docflow.guardrails.pii import find_ibans
from docflow.normalize import (
    DAYFIRST_BY_CURRENCY,
    compact_upper,
    normalize_currency,
    normalize_identifier,
    parse_amount,
    parse_date,
)


def normalize_result(result: ExtractionResult) -> None:
    currency_fv = result.field("currency")
    currency = normalize_currency(currency_fv.raw or currency_fv.value)
    currency_fv.value = currency
    if currency is None and (currency_fv.raw or "").strip():
        currency_fv.cap(0.3, "unrecognised_currency")
    dayfirst = DAYFIRST_BY_CURRENCY.get(currency) if currency else None

    for name, fv in result.fields.items():
        if name == "currency":
            continue
        source = fv.raw if fv.raw is not None else fv.value
        if source is None or not str(source).strip():
            fv.value = None
            fv.confidence = 0.0
            continue
        source = str(source)
        if name in AMOUNT_FIELDS:
            amount = parse_amount(source)
            fv.value = str(amount) if amount is not None else None
            if amount is None:
                fv.cap(0.0, "unparseable_amount")
        elif name in DATE_FIELDS:
            parsed = parse_date(source, dayfirst)
            fv.value = parsed.value.isoformat() if parsed.value else None
            if parsed.value is None:
                fv.cap(0.0, "unparseable_date")
            elif parsed.ambiguous:
                fv.cap(0.6, "ambiguous_day_month_order")
            elif parsed.assumed_order:
                fv.penalize(0.97, "day_month_order_from_currency_locale")
        elif name == "vendor_iban":
            fv.value = normalize_iban(source)
        elif name == "vendor_vat_id":
            fv.value = compact_upper(source)
        else:
            fv.value = normalize_identifier(source)

    for item in result.line_items:
        for attr in ("quantity", "unit_price", "amount"):
            raw = getattr(item, attr)
            if raw is not None:
                parsed = parse_amount(raw)
                setattr(item, attr, str(parsed) if parsed is not None else None)


IBAN_LABEL_RE = re.compile(r"^\s*(?:iban|i\.b\.a\.n\.?)\s*[:#.\-]?\s*", re.IGNORECASE)
FILLED_REASON = "filled_from_offline_extractor"


def normalize_iban(raw: str) -> str | None:
    """'IBAN DE89 3704 ...' or 'IBAN: DE89...' becomes 'DE89370400440532013000'.

    Models sometimes copy the label with the value. A checksum-valid IBAN inside the value wins; otherwise a
    leading label word is stripped and the rest compacted, so the checksum rule can still flag a bad value."""
    found = find_ibans(raw.upper())
    if found:
        return compact_upper(found[0].value)
    return compact_upper(IBAN_LABEL_RE.sub("", raw))


def fill_missing_from(result: ExtractionResult, other: ExtractionResult | None) -> list[str]:
    """Fill fields the primary extractor left empty with values the independent offline extractor found on the page.

    The copied value keeps the offline extractor's own confidence and evidence span, then goes through exactly the
    same grounding, validation, scoring and completeness checks as any other value. It never counts as the two
    extractors agreeing (see scoring.compute_agreement): one extractor cannot confirm its own reading."""
    if other is None:
        return []
    filled: list[str] = []
    for name in FIELD_NAMES:
        theirs = other.fields.get(name)
        if result.field(name).value is not None or theirs is None or theirs.value is None or theirs.evidence is None:
            continue
        copy = theirs.model_copy(deep=True)
        copy.reasons = [*copy.reasons, FILLED_REASON]
        result.fields[name] = copy
        filled.append(name)
    return filled
