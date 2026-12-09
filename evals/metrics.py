"""Accuracy metrics for invoice reading. The harness is code too, so these are unit-tested."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from statistics import median
from typing import Any

from docflow.schema import AMOUNT_FIELDS, FIELD_NAMES

LEGAL_SUFFIX_RE = re.compile(r"\b(gmbh|ag|inc|ltd|llc|limited|corp|corporation|co|bv|b\.v|sa|sarl|plc|kg|oy|ab)\b\.?")


@dataclass
class Record:
    id: str
    template: str
    format: str
    tags: list[str]
    expected_type: str
    predicted_type: str | None
    status: str
    expected_fields: dict[str, Any] | None
    predicted_fields: dict[str, Any]
    expected_items: list[dict[str, Any]] | None = field(default_factory=list)  # None: line items not labelled
    predicted_items: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0
    model_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    revisions: int = 0
    revisions_kept: int = 0
    first_fields: dict[str, Any] = field(default_factory=dict)  # the first reading, normalised
    error: str | None = None

    @property
    def is_invoice(self) -> bool:
        return self.expected_type == "invoice"


def _compact(value: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def vendor_key(name: str) -> str:
    s = LEGAL_SUFFIX_RE.sub(" ", name.lower().replace("&", " and "))
    return re.sub(r"\s+", " ", re.sub(r"[^\w ]", " ", s)).strip()


def field_equal(name: str, expected: Any, predicted: Any) -> bool:
    if expected is None or predicted is None:
        return expected is None and predicted is None
    if name in AMOUNT_FIELDS:
        try:
            return Decimal(str(expected)) == Decimal(str(predicted))
        except InvalidOperation:
            return False
    if name == "vendor_name":
        return vendor_key(str(expected)) == vendor_key(str(predicted))
    if name in ("vendor_bank_account", "vendor_vat_id", "invoice_number", "po_number"):
        return _compact(expected) == _compact(predicted)
    return str(expected).strip().upper() == str(predicted).strip().upper()


def _ratio(a: int | float, b: int | float) -> float:
    return round(a / b, 4) if b else 0.0


def labelled_fields(r: Record) -> list[str]:
    """The fields this document's answer key covers. A key may label only some fields (a dataset that annotates
    totals but not bank details); the others are not scored, rather than counted as "should be empty"."""
    return [n for n in FIELD_NAMES if r.expected_fields is not None and n in r.expected_fields]


def all_fields_right(r: Record) -> bool:
    return r.expected_fields is not None and all(
        field_equal(n, r.expected_fields.get(n), r.predicted_fields.get(n)) for n in labelled_fields(r))


def field_accuracy(records: list[Record]) -> dict[str, Any]:
    invoices = [r for r in records if r.is_invoice and r.expected_fields is not None and r.status != "failed"]
    per_field: dict[str, float] = {}
    for n in FIELD_NAMES:
        scored = [r for r in invoices if n in labelled_fields(r)]
        if scored:
            per_field[n] = _ratio(sum(field_equal(n, r.expected_fields.get(n), r.predicted_fields.get(n))
                                      for r in scored), len(scored))
    return {"documents": len(invoices), "per_field": per_field,
            "macro": round(sum(per_field.values()) / len(per_field), 4) if per_field else 0.0,
            "all_fields_right": _ratio(sum(all_fields_right(r) for r in invoices), len(invoices))}


def line_item_metrics(records: list[Record]) -> dict[str, Any]:
    """An item counts when a predicted row has a similar description (>= 0.8) and the same amount."""
    tp = n_pred = n_exp = 0
    for r in records:
        if not r.is_invoice or r.status == "failed" or r.expected_items is None:
            continue
        n_pred += len(r.predicted_items)
        n_exp += len(r.expected_items)
        unused = list(range(len(r.predicted_items)))
        for exp in r.expected_items:
            scored = [(SequenceMatcher(None, str(exp["description"]).lower(),
                                       str(r.predicted_items[i].get("description", "")).lower()).ratio(), i)
                      for i in unused]
            if not scored:
                break
            score, best = max(scored)
            if score >= 0.8 and field_equal("total", exp["amount"], r.predicted_items[best].get("amount")):
                tp += 1
                unused.remove(best)
    precision, recall = _ratio(tp, n_pred), _ratio(tp, n_exp)
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "expected": n_exp, "predicted": n_pred}


def classification(records: list[Record]) -> dict[str, Any]:
    done = [r for r in records if r.status != "failed"]
    correct = sum((r.predicted_type == "invoice") == r.is_invoice for r in done)
    missed = [r.id for r in done if r.is_invoice and r.predicted_type != "invoice"]
    false_invoice = [r.id for r in done if not r.is_invoice and r.predicted_type == "invoice"]
    return {"accuracy": _ratio(correct, len(done)), "invoices_missed": missed,
            "non_invoices_read_as_invoice": false_invoice}


def agent_metrics(records: list[Record]) -> dict[str, Any]:
    """What the check-and-revise rounds did, judged against the answer key: a *fix* is a field that was wrong in
    the first reading and right at the end; a *breakage* the opposite."""
    invoices = [r for r in records if r.is_invoice and r.expected_fields is not None and r.status != "failed"]
    fixed = broken = 0
    for r in invoices:
        if not r.revisions_kept:
            continue
        for n in labelled_fields(r):
            was = field_equal(n, r.expected_fields.get(n), r.first_fields.get(n))
            now = field_equal(n, r.expected_fields.get(n), r.predicted_fields.get(n))
            fixed += (not was) and now
            broken += was and not now
    checked = [r for r in invoices if r.status == "extracted"]
    trusted_wrong = [r.id for r in checked if not all_fields_right(r)]
    flagged = [r for r in invoices if r.status == "needs_attention"]
    return {
        "documents_revised": sum(r.revisions > 0 for r in invoices),
        "revisions": sum(r.revisions for r in invoices), "revisions_kept": sum(r.revisions_kept for r in invoices),
        "fields_fixed": fixed, "fields_broken": broken,
        "passed_all_checks": _ratio(len(checked), len(invoices)),
        # The number that matters for trusting the data: invoices that passed every check but have a wrong field.
        "passed_checks_but_wrong": trusted_wrong,
        "precision_when_checks_pass": _ratio(len(checked) - len(trusted_wrong), len(checked)),
        "flagged_and_actually_wrong": _ratio(sum(not all_fields_right(r) for r in flagged), len(flagged)),
    }


def breakdown(records: list[Record], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        if r.is_invoice and r.expected_fields is not None:  # documents without an answer key can't be scored
            groups[getattr(r, key)].append(r)
    return {k: {"documents": len(v), **{m: field_accuracy(v)[m] for m in ("macro", "all_fields_right")}}
            for k, v in sorted(groups.items())}


def performance(records: list[Record]) -> dict[str, Any]:
    secs = sorted(r.seconds for r in records if r.status != "failed")
    p95 = secs[min(len(secs) - 1, int(len(secs) * 0.95))] if secs else 0.0
    return {"seconds_p50": round(median(secs), 2) if secs else 0.0, "seconds_p95": round(p95, 2),
            "model_calls_per_document": _ratio(sum(r.model_calls for r in records), len(records)),
            "tokens_in_per_document": round(sum(r.tokens_in for r in records) / max(len(records), 1)),
            "tokens_out_per_document": round(sum(r.tokens_out for r in records) / max(len(records), 1)),
            "failed": [f"{r.id}: {r.error}" for r in records if r.status == "failed"]}


def statuses(records: list[Record]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for r in records:
        out[r.status] += 1
    return dict(sorted(out.items()))


def report(records: list[Record]) -> dict[str, Any]:
    return {"statuses": statuses(records), "fields": field_accuracy(records), "line_items": line_item_metrics(records),
            "classification": classification(records), "agent": agent_metrics(records),
            "by_template": breakdown(records, "template"), "by_format": breakdown(records, "format"),
            "performance": performance(records)}
