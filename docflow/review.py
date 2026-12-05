"""Human-in-the-loop corrections: versioned, validated, audited, and re-scored."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from sqlalchemy.orm import Session

from docflow.config import Settings
from docflow.extraction.base import AMOUNT_FIELDS, DATE_FIELDS, FIELD_NAMES, ExtractionResult, FieldValue, LineItem
from docflow.models import DocStatus, Document, Extraction
from docflow.normalize import ISO_CURRENCIES, compact_upper, normalize_identifier, parse_amount
from docflow.pipeline import apply_summary, evaluate
from docflow.services import DomainError, InvalidStateError, VersionConflictError, audit, latest_extraction


def _canonical(name: str, value: str | None) -> str | None:
    if value is None or not str(value).strip():
        return None
    value = str(value).strip()
    if name in AMOUNT_FIELDS:
        amount = parse_amount(value)
        if amount is None:
            raise DomainError(f"{name}: '{value}' is not a valid amount")
        return str(amount)
    if name in DATE_FIELDS:
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError as exc:
            raise DomainError(f"{name}: dates must be YYYY-MM-DD") from exc
    if name == "currency":
        if value.upper() not in ISO_CURRENCIES:
            raise DomainError(f"currency: '{value}' is not a supported ISO 4217 code")
        return value.upper()
    if name in ("vendor_iban", "vendor_vat_id"):
        return compact_upper(value)
    return normalize_identifier(value)


def save_corrections(session: Session, settings: Settings, doc: Document, actor: str, fields: dict[str, Any],
                     line_items: list[dict[str, Any]] | None, base_version: int) -> Extraction:
    if doc.status != DocStatus.NEEDS_REVIEW:
        raise InvalidStateError(f"Only documents in review can be edited (status is {doc.status})")
    if base_version != doc.current_version:
        raise VersionConflictError("This document changed since you opened it. Reload to see the latest version.",
                                   {"current_version": doc.current_version})
    unknown = set(fields) - set(FIELD_NAMES)
    if unknown:
        raise DomainError(f"Unknown fields: {', '.join(sorted(unknown))}")
    previous = latest_extraction(session, doc.id)
    result = (ExtractionResult.model_validate(previous.data) if previous
              else ExtractionResult.empty("human"))
    for fv in result.fields.values():  # reset derived evidence; it is recomputed below
        fv.reasons = [r for r in fv.reasons if r == "human_verified"]

    diff: dict[str, list[str | None]] = {}
    for name, raw in fields.items():
        new_value = _canonical(name, raw)
        old_value = result.field(name).value
        if new_value != old_value:
            diff[name] = [old_value, new_value]
            result.fields[name] = FieldValue(value=new_value, raw=new_value, confidence=1.0 if new_value else 0.0,
                                             source="human", reasons=["human_verified"])
    if line_items is not None:
        cleaned: list[LineItem] = []
        for li in line_items:
            amount = parse_amount(li.get("amount"))
            if not str(li.get("description") or "").strip() or amount is None:
                raise DomainError("Every line item needs a description and an amount")
            qty, unit = parse_amount(li.get("quantity")), parse_amount(li.get("unit_price"))
            cleaned.append(LineItem(description=str(li["description"]).strip()[:300], amount=str(amount),
                                    quantity=str(qty) if qty is not None else None,
                                    unit_price=str(unit) if unit is not None else None, confidence=1.0))
        old_sum = sum((Decimal(li.amount) for li in result.line_items if li.amount), Decimal(0))
        new_sum = sum((Decimal(li.amount) for li in cleaned if li.amount), Decimal(0))
        if len(cleaned) != len(result.line_items) or old_sum != new_sum or any(
                a.description != b.description for a, b in zip(cleaned, result.line_items, strict=False)):
            diff["line_items"] = [f"{len(result.line_items)} items / {old_sum}", f"{len(cleaned)} items / {new_sum}"]
        result.line_items = cleaned

    timings: dict[str, float] = {}
    evaluation = evaluate(session, settings, doc, result, doc.text or "", timings)
    version = doc.current_version + 1
    extraction = Extraction(document_id=doc.id, version=version, source="human",
                            data=result.model_dump(mode="json"), created_by=actor)
    session.add(extraction)
    doc.current_version = version
    apply_summary(doc, result, evaluation.vendor_match)
    doc.issues = [i.to_dict() for i in evaluation.issues]
    doc.confidence = evaluation.doc_confidence
    flags = dict(doc.flags or {})
    flags["grounding"] = evaluation.grounding
    doc.flags = flags
    audit(session, doc.id, actor, "fields_corrected", {"version": version, "changes": diff})
    return extraction
