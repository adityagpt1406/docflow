"""Pure metric functions for the eval harness (unit-tested in tests/unit/test_eval_metrics.py)."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from rapidfuzz import fuzz

from docflow.extraction.base import AMOUNT_FIELDS, FIELD_NAMES
from docflow.validation.reference import normalize_vendor_name

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98)


@dataclass
class Record:
    id: str
    tags: list[str]
    template: str
    format: str
    expected_type: str
    predicted_type: str | None
    expected_route: str
    route: str | None
    reasons: list[str]
    issue_codes: list[str]
    expected_signals: list[str]
    expected_fields: dict[str, Any] | None
    predicted_fields: dict[str, dict[str, Any]] = field(default_factory=dict)  # name -> {value, confidence, grounded}
    expected_items: list[dict[str, Any]] = field(default_factory=list)
    predicted_items: list[dict[str, Any]] = field(default_factory=list)
    doc_confidence: float = 0.0
    latency_ms: float = 0.0
    stage_timings: dict[str, float] = field(default_factory=dict)
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    provider: str | None = None
    filled: int = 0  # fields the offline extractor filled in (DocFlow 1.1 reports; 1.2 has no such step)
    agent_rounds: int = 0  # revision rounds the agent ran after its first read
    agent_kept: int = 0  # rounds whose revision was kept
    agent_changes: list[dict[str, Any]] = field(default_factory=list)  # kept changes, normalised: field/before/after

    @property
    def is_invoice(self) -> bool:
        return self.expected_type == "invoice"


def _compact(value: Any) -> str:
    return "".join(ch for ch in str(value) if ch.isalnum()).upper()


def field_equal(name: str, expected: Any, predicted: Any) -> bool:
    if expected is None or predicted is None:
        return expected is None and predicted is None
    if name in AMOUNT_FIELDS:
        try:
            return Decimal(str(expected)) == Decimal(str(predicted))
        except InvalidOperation:
            return False
    if name == "vendor_name":
        return normalize_vendor_name(str(expected)) == normalize_vendor_name(str(predicted))
    if name in ("vendor_iban", "vendor_vat_id", "invoice_number", "po_number"):
        return _compact(expected) == _compact(predicted)
    return str(expected).strip() == str(predicted).strip()


def predicted_value(rec: Record, name: str) -> Any:
    return (rec.predicted_fields.get(name) or {}).get("value")


def doc_fields_correct(rec: Record) -> bool:
    if not rec.is_invoice or rec.expected_fields is None:
        return rec.route != "auto_approve"
    return all(field_equal(n, rec.expected_fields.get(n), predicted_value(rec, n)) for n in FIELD_NAMES)


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def field_metrics(records: list[Record]) -> dict[str, Any]:
    per_field: dict[str, Any] = {}
    invoices = [r for r in records if r.is_invoice and r.expected_fields is not None]
    for name in FIELD_NAMES:
        correct = predicted_nonnull = expected_nonnull = correct_nonnull = 0
        for r in invoices:
            exp, pred = r.expected_fields.get(name), predicted_value(r, name)
            ok = field_equal(name, exp, pred)
            correct += ok
            predicted_nonnull += pred is not None
            expected_nonnull += exp is not None
            correct_nonnull += ok and exp is not None
        precision = _ratio(correct_nonnull, predicted_nonnull)
        recall = _ratio(correct_nonnull, expected_nonnull)
        f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall else 0.0
        per_field[name] = {"accuracy": _ratio(correct, len(invoices)), "precision": precision, "recall": recall,
                           "f1": f1, "support": expected_nonnull}
    accuracies = [m["accuracy"] for m in per_field.values() if m["accuracy"] is not None]
    exact = [doc_fields_correct(r) for r in invoices]
    return {"per_field": per_field, "macro_accuracy": round(statistics.fmean(accuracies), 4) if accuracies else None,
            "document_exact_match": _ratio(sum(exact), len(exact)), "invoices": len(invoices)}


def line_item_metrics(records: list[Record]) -> dict[str, Any]:
    tp = n_pred = n_exp = 0
    for r in records:
        if not r.is_invoice:
            continue
        n_pred += len(r.predicted_items)
        n_exp += len(r.expected_items)
        unused = list(range(len(r.predicted_items)))
        for exp in r.expected_items:
            best, best_score = None, 0.0
            for idx in unused:
                pred = r.predicted_items[idx]
                score = fuzz.ratio(str(exp["description"]).lower(), str(pred.get("description", "")).lower())
                if score > best_score:
                    best, best_score = idx, score
            if best is not None and best_score >= 80 and field_equal("total", exp["amount"],
                                                                      r.predicted_items[best].get("amount")):
                tp += 1
                unused.remove(best)
    precision, recall = _ratio(tp, n_pred), _ratio(tp, n_exp)
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision and recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "expected": n_exp, "predicted": n_pred}


def routing_metrics(records: list[Record]) -> dict[str, Any]:
    auto = [r for r in records if r.route == "auto_approve"]
    silent = [r for r in auto if r.expected_route != "auto_approve" or not doc_fields_correct(r)]
    eligible = [r for r in records if r.expected_route == "auto_approve"]
    confusion = Counter((r.expected_route, r.route or "none") for r in records)
    signal_hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in records:
        for signal in r.expected_signals:
            signal_hits[signal][1] += 1
            signal_hits[signal][0] += any(reason.startswith(signal) for reason in r.reasons)
    total_hits = sum(h for h, _ in signal_hits.values())
    total_signals = sum(n for _, n in signal_hits.values())
    lost = Counter(reason.split(":")[0] if reason.startswith("low_confidence") else reason
                   for r in eligible if r.route != "auto_approve" for reason in r.reasons)
    false_alarms = [r for r in eligible if any(x.startswith("validation:") for x in r.reasons)]
    return {
        "documents": len(records),
        "auto_approved": len(auto),
        "stp_rate": _ratio(len(auto), len(records)),
        "stp_rate_eligible": _ratio(sum(r.route == "auto_approve" for r in eligible), len(eligible)),
        "auto_approve_precision": _ratio(len(auto) - len(silent), len(auto)),
        "silent_errors": len(silent),
        "silent_error_ids": [r.id for r in silent],
        "signal_recall": _ratio(total_hits, total_signals),
        "signal_recall_by_type": {k: {"caught": h, "total": n, "recall": _ratio(h, n)}
                                  for k, (h, n) in sorted(signal_hits.items())},
        "false_alarm_rate": _ratio(len(false_alarms), len(eligible)),
        "confusion": {f"{exp}->{pred}": n for (exp, pred), n in sorted(confusion.items())},
        "lost_stp_reasons": dict(lost.most_common(10)),
    }


def calibration(records: list[Record], bins: int = 10) -> dict[str, Any]:
    pairs: list[tuple[float, bool]] = []
    for r in records:
        if not r.is_invoice or r.expected_fields is None:
            continue
        for name, pred in r.predicted_fields.items():
            if pred.get("value") is None:
                continue
            pairs.append((float(pred.get("confidence") or 0.0),
                          field_equal(name, r.expected_fields.get(name), pred.get("value"))))
    buckets: list[dict[str, Any]] = []
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        inside = [(c, ok) for c, ok in pairs if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
        if not inside:
            continue
        conf = statistics.fmean(c for c, _ in inside)
        acc = sum(ok for _, ok in inside) / len(inside)
        ece += len(inside) / len(pairs) * abs(conf - acc)
        buckets.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": len(inside), "avg_confidence": round(conf, 4),
                        "accuracy": round(acc, 4)})
    return {"ece": round(ece, 4) if pairs else None, "predictions": len(pairs), "bins": buckets}


def threshold_sweep(records: list[Record], target_precision: float = 0.99) -> dict[str, Any]:
    """Replay routing with different confidence thresholds (all other checks unchanged)."""
    rows = []
    for t in THRESHOLDS:
        auto = []
        for r in records:
            other_blockers = [x for x in r.reasons if not x.startswith("low_confidence")]
            if other_blockers or not r.is_invoice:
                continue
            values = [(n, p) for n, p in r.predicted_fields.items() if p.get("value") is not None]
            required_ok = r.doc_confidence >= t
            optional_ok = all(p.get("confidence", 0) >= min(t, 0.8) for _, p in values)
            if required_ok and optional_ok:
                auto.append(r)
        correct = sum(doc_fields_correct(r) and r.expected_route == "auto_approve" for r in auto)
        rows.append({"threshold": t, "auto_approved": len(auto), "precision": _ratio(correct, len(auto)),
                     "stp_rate": _ratio(len(auto), len(records))})
    ok = [row for row in rows if row["precision"] is not None and row["precision"] >= target_precision]
    best = min(ok, key=lambda row: row["threshold"]) if ok else None
    return {"target_precision": target_precision, "rows": rows,
            "recommended_threshold": best["threshold"] if best else None}


def classification_metrics(records: list[Record]) -> dict[str, Any]:
    correct = sum((r.predicted_type == "invoice") == r.is_invoice for r in records)
    confusion = Counter(f"{'invoice' if r.is_invoice else 'other'}->{r.predicted_type}" for r in records)
    return {"accuracy": _ratio(correct, len(records)), "confusion": dict(sorted(confusion.items()))}


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 2)


def performance_metrics(records: list[Record]) -> dict[str, Any]:
    latencies = [r.latency_ms for r in records]
    stages: dict[str, list[float]] = defaultdict(list)
    for r in records:
        for stage_name, ms in r.stage_timings.items():
            stages[stage_name].append(ms)
    cost = sum(r.cost_usd for r in records)
    return {
        "latency_p50_ms": percentile(latencies, 0.5), "latency_p95_ms": percentile(latencies, 0.95),
        "latency_max_ms": max(latencies) if latencies else None,
        "stages": {k: {"p50_ms": percentile(v, 0.5), "p95_ms": percentile(v, 0.95)} for k, v in sorted(stages.items())},
        "cost_total_usd": round(cost, 6), "cost_per_document_usd": round(cost / len(records), 6) if records else None,
        "tokens_in": sum(r.tokens_in for r in records), "tokens_out": sum(r.tokens_out for r in records),
    }


def slices(records: list[Record], key: str) -> dict[str, Any]:
    groups: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        values = r.tags if key == "tag" else [getattr(r, key)]
        for v in values:
            groups[v].append(r)
    out = {}
    for name, group in sorted(groups.items()):
        fm = field_metrics(group)
        out[name] = {"documents": len(group), "field_accuracy": fm["macro_accuracy"],
                     "stp_rate": _ratio(sum(r.route == "auto_approve" for r in group), len(group)),
                     "routed_as_expected": _ratio(sum(r.route == r.expected_route for r in group), len(group))}
    return out


def extraction_metrics(records: list[Record]) -> dict[str, Any]:
    """Which extractor actually read each invoice. A model run where many documents fell back to the
    offline extractor is measuring the fallback, not the model, so this belongs next to every result."""
    invoices = [r for r in records if r.predicted_type == "invoice"]
    by_provider = Counter(r.provider or "none" for r in invoices)
    degraded = sum("degraded_extraction" in r.reasons for r in invoices)
    return {"invoices_extracted": len(invoices), "by_provider": dict(by_provider.most_common()),
            "fallbacks": degraded, "fallback_rate": _ratio(degraded, len(invoices)),
            "fields_filled_from_offline": sum(r.filled for r in invoices),
            "documents_with_filled_fields": sum(r.filled > 0 for r in invoices)}


def agent_metrics(records: list[Record]) -> dict[str, Any]:
    """What the agent's check-and-revise rounds did. A change is a *fix* when the first reading was wrong and the
    revised one is right, and a *breakage* when it was right and the revision made it wrong."""
    invoices = [r for r in records if r.predicted_type == "invoice"]
    revised = [r for r in invoices if r.agent_rounds]
    fixed = broken = other = 0
    for r in revised:
        for change in r.agent_changes:
            if r.expected_fields is None:
                continue
            expected = r.expected_fields.get(change["field"])
            was_right = field_equal(change["field"], expected, change["before"])
            now_right = field_equal(change["field"], expected, change["after"])
            fixed += (not was_right) and now_right
            broken += was_right and not now_right
            other += was_right == now_right
    rounds = sum(r.agent_rounds for r in invoices)
    return {"documents_revised": len(revised), "revision_rate": _ratio(len(revised), len(invoices)),
            "rounds": rounds, "rounds_kept": sum(r.agent_kept for r in invoices),
            "fields_fixed": fixed, "fields_broken": broken, "fields_changed_no_effect": other}


def field_errors(records: list[Record], limit: int = 40) -> list[dict[str, Any]]:
    errors = []
    for r in records:
        if not r.is_invoice or r.expected_fields is None:
            continue
        for name in FIELD_NAMES:
            exp, pred = r.expected_fields.get(name), predicted_value(r, name)
            if not field_equal(name, exp, pred):
                errors.append({"document": r.id, "template": r.template, "format": r.format, "field": name,
                               "expected": exp, "predicted": pred,
                               "confidence": (r.predicted_fields.get(name) or {}).get("confidence"),
                               "route": r.route})
    errors.sort(key=lambda e: -(e["confidence"] or 0))  # confident mistakes first: they are the dangerous ones
    return errors[:limit]
