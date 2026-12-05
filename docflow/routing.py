"""Routing policy: straight-through (auto-approve) or human review, with reasons and priority.

The default is conservative: a document is auto-approved only when *every* check passes.
``shadow_mode`` records what would have happened while sending everything to people, which is
how you measure auto-approve precision on real traffic before turning automation on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from docflow.config import Settings
from docflow.extraction.base import REQUIRED_FIELDS, ExtractionResult, InvoiceView
from docflow.guardrails.injection import InjectionResult
from docflow.validation.rules import ERROR, Issue

AUTO_APPROVE, REVIEW = "auto_approve", "review"
FRAUD_SIGNALS = {"validation:iban_mismatch", "validation:vat_id_mismatch", "validation:duplicate_invoice",
                 "prompt_injection_suspected"}


@dataclass
class RouteDecision:
    route: str
    would_route: str
    reasons: list[str] = field(default_factory=list)
    priority: float = 0.0


def decide(doc_type: str | None, result: ExtractionResult | None, issues: list[Issue],
           injection: InjectionResult | None, settings: Settings, extra_reasons: list[str] | None = None,
           today: date | None = None) -> RouteDecision:
    reasons: list[str] = list(extra_reasons or [])
    if doc_type != "invoice":
        reasons.append(f"unsupported_document_type:{doc_type or 'unknown'}")
    total: Decimal | None = None
    if result is None:
        if doc_type == "invoice":
            reasons.append("extraction_unavailable")
    else:
        if (injection and injection.detected) or result.suspicious_instructions:
            reasons.append("prompt_injection_suspected")
        if result.degraded and settings.review_on_degraded:
            reasons.append("degraded_extraction")
        reasons += [f"validation:{i.code}" for i in issues if i.severity == ERROR]
        for name, fv in result.fields.items():
            if fv.value is None:
                if {"label_found_value_missing", "other_extractor_found_value"} & set(fv.reasons):
                    reasons.append(f"missing_value:{name}")
                continue
            threshold = (settings.auto_approve_min_confidence if name in REQUIRED_FIELDS
                         else settings.optional_field_min_confidence)
            if fv.confidence < threshold:
                reasons.append(f"low_confidence:{name}")
        total = InvoiceView(result).amount("total")
        if total is not None and total > settings.approval_amount_limit:
            reasons.append("amount_over_approval_limit")

    reasons = list(dict.fromkeys(reasons))
    would = REVIEW if reasons else AUTO_APPROVE
    route = would
    if settings.shadow_mode and would == AUTO_APPROVE:
        route = REVIEW
        reasons.append("shadow_mode")
    return RouteDecision(route, would, reasons, _priority(reasons, total, result, settings, today or date.today()))


def _priority(reasons: list[str], total: Decimal | None, result: ExtractionResult | None, settings: Settings,
              today: date) -> float:
    score = 0.0
    if total is not None and settings.approval_amount_limit > 0:
        score += min(float(total / settings.approval_amount_limit), 3.0) * 10
    if FRAUD_SIGNALS.intersection(reasons):
        score += 25
    score += 3 * sum(r.startswith("validation:") for r in reasons)
    if result is not None:
        due = InvoiceView(result).date("due_date")
        if due is not None and (due - today).days <= 7:
            score += 10  # pay on time: late-payment fees and supplier relationships
    return round(score, 2)
