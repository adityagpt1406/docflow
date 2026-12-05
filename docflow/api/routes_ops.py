"""Operations: dashboard KPIs, eval report, dead-letter queue, configuration and feedback export."""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from datetime import timedelta
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select

from docflow import __version__
from docflow.api.schemas import job_out
from docflow.api.security import Principal, get_principal, require
from docflow.extraction.base import FIELD_NAMES
from docflow.models import DocStatus, Document, Extraction, Job, utcnow
from docflow.services import audit
from docflow.validation.rules import RULE_CATALOG

router = APIRouter(prefix="/api", tags=["operations"])


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 1)


def _field_values(data: dict[str, Any]) -> dict[str, Any]:
    return {name: ((data.get("fields") or {}).get(name) or {}).get("value") for name in FIELD_NAMES}


@router.get("/me")
def whoami(principal: Principal = Depends(get_principal)) -> dict[str, Any]:
    return {"name": principal.name, "role": principal.role, "permissions": sorted(principal.permissions)}


@router.get("/dashboard")
def dashboard(request: Request, days: int = Query(14, ge=1, le=90), _: Principal = Depends(require("read"))) -> dict:
    c = request.app.state.components
    now = utcnow()
    since = now - timedelta(days=max(days, 30))
    cols = (Document.id, Document.status, Document.route, Document.would_route, Document.confidence,
            Document.cost_usd, Document.tokens_in, Document.tokens_out, Document.latency_ms, Document.created_at,
            Document.route_reasons, Document.provider, Document.reviewed_by)
    with c.db.session() as session:
        rows = session.execute(select(*cols).where(Document.created_at >= since)).all()
        queue_stats = c.queue.stats(session)
        reviewed_ids = [r.id for r in rows if r.reviewed_by and r.status in (DocStatus.APPROVED, DocStatus.EXPORTED)]
        extractions = session.scalars(select(Extraction).where(Extraction.document_id.in_(reviewed_ids))).all() \
            if reviewed_ids else []

    status_counts = Counter(r.status for r in rows)
    processed = [r for r in rows if r.route]
    auto = [r for r in processed if r.route == "auto_approve"]
    would_auto = [r for r in processed if r.would_route == "auto_approve"]
    confidences = [r.confidence for r in processed if r.confidence is not None]
    latencies = [float(r.latency_ms) for r in processed if r.latency_ms is not None]
    total_cost = round(sum(r.cost_usd or 0 for r in rows), 4)

    day_keys = [(now - timedelta(days=i)).date().isoformat() for i in range(days - 1, -1, -1)]
    throughput: dict[str, Counter[str]] = {d: Counter() for d in day_keys}
    for r in rows:
        key = r.created_at.date().isoformat()
        if key not in throughput:
            continue
        if r.route == "auto_approve":
            bucket = "auto_approved"
        elif r.status in (DocStatus.APPROVED, DocStatus.EXPORTED):
            bucket = "human_approved"
        elif r.status == DocStatus.NEEDS_REVIEW:
            bucket = "in_review"
        elif r.status == DocStatus.REJECTED:
            bucket = "rejected"
        elif r.status == DocStatus.FAILED:
            bucket = "failed"
        else:
            bucket = "processing"
        throughput[key][bucket] += 1

    histogram = [0] * 10
    for value in confidences:
        histogram[min(int(value * 10), 9)] += 1

    reasons = Counter(reason for r in processed if r.route == "review" for reason in (r.route_reasons or []))
    review_rows = [r for r in rows if r.status == DocStatus.NEEDS_REVIEW]
    oldest = min((r.created_at for r in review_rows), default=None)

    by_doc: dict[str, list[Extraction]] = defaultdict(list)
    for ext in extractions:
        by_doc[ext.document_id].append(ext)
    corrected: Counter[str] = Counter()
    compared: Counter[str] = Counter()
    for versions in by_doc.values():
        model = max((e for e in versions if e.source == "model"), key=lambda e: e.version, default=None)
        final = max(versions, key=lambda e: e.version)
        if model is None:
            continue
        before, after = _field_values(model.data), _field_values(final.data)
        for name in FIELD_NAMES:
            if before[name] is None and after[name] is None:
                continue
            compared[name] += 1
            if before[name] != after[name]:
                corrected[name] += 1
    total_compared = sum(compared.values())

    return {
        "window_days": days,
        "totals": {"documents": len(rows), "processed": len(processed), **{s: status_counts.get(s, 0)
                                                                          for s in DocStatus.ALL}},
        "stp_rate": round(len(auto) / len(processed), 4) if processed else None,
        "would_stp_rate": round(len(would_auto) / len(processed), 4) if processed else None,
        "avg_confidence": round(statistics.fmean(confidences), 4) if confidences else None,
        "cost": {"total_usd": total_cost,
                 "per_document_usd": round(total_cost / len(processed), 6) if processed else None,
                 "tokens_in": sum(r.tokens_in or 0 for r in rows), "tokens_out": sum(r.tokens_out or 0 for r in rows)},
        "latency_ms": {"p50": _percentile(latencies, 0.5), "p95": _percentile(latencies, 0.95)},
        "throughput": [{"date": d, **{k: throughput[d].get(k, 0) for k in
                        ("auto_approved", "human_approved", "in_review", "rejected", "failed", "processing")}}
                       for d in day_keys],
        "confidence_histogram": [{"bucket": f"{i / 10:.1f}", "count": n} for i, n in enumerate(histogram)],
        "review_reasons": [{"reason": k, "count": v} for k, v in reasons.most_common(8)],
        "providers": [{"provider": k, "count": v} for k, v in Counter(r.provider for r in processed
                                                                         if r.provider).most_common()],
        "review_queue": {"size": len(review_rows),
                         "oldest_age_hours": round((now - oldest).total_seconds() / 3600, 1) if oldest else None},
        "online_accuracy": {
            "reviewed_documents": len(by_doc),
            "field_accuracy": round(1 - sum(corrected.values()) / total_compared, 4) if total_compared else None,
            "corrections_by_field": [{"field": f, "corrected": corrected[f], "compared": compared[f]}
                                     for f in FIELD_NAMES if compared[f]],
        },
        "queue": queue_stats,
    }


@router.get("/evals/latest")
def latest_eval(request: Request, _: Principal = Depends(require("read"))) -> dict:
    path = request.app.state.settings.eval_report_path
    if not path.exists():
        raise HTTPException(404, "No eval report yet. Run `make eval` to create one.")
    return json.loads(path.read_text())


@router.get("/config")
def config(request: Request, _: Principal = Depends(require("read"))) -> dict:
    s = request.app.state.settings
    c = request.app.state.components
    return {
        "version": __version__, "env": s.env, "extractors": c.router.describe(),
        "escalate_below_confidence": s.escalate_below_confidence,
        "cross_check_with_heuristic": s.cross_check_with_heuristic,
        "auto_approve_min_confidence": s.auto_approve_min_confidence,
        "optional_field_min_confidence": s.optional_field_min_confidence,
        "approval_amount_limit": str(s.approval_amount_limit), "shadow_mode": s.shadow_mode,
        "allowed_currencies": sorted(s.currencies()), "export_connector": s.export_connector,
        "max_upload_mb": s.max_upload_mb, "max_pages": s.max_pages, "rules": RULE_CATALOG,
    }


@router.get("/jobs")
def list_jobs(request: Request, status: str | None = None, limit: int = Query(50, ge=1, le=500),
              _: Principal = Depends(require("read"))) -> dict:
    c = request.app.state.components
    stmt = select(Job).order_by(Job.updated_at.desc()).limit(limit)
    if status:
        stmt = stmt.where(Job.status == status)
    with c.db.session() as session:
        return {"items": [job_out(j) for j in session.scalars(stmt).all()], "stats": c.queue.stats(session)}


@router.post("/jobs/{job_id}/retry")
def retry_job(request: Request, job_id: str, principal: Principal = Depends(require("admin"))) -> dict:
    c = request.app.state.components
    with c.db.session() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        if job.status != "dead":
            raise HTTPException(409, "Only dead-lettered jobs can be retried")
        c.queue.retry_dead(session, job)
        doc = session.get(Document, job.document_id) if job.document_id else None
        if doc is not None and job.kind == "process" and doc.status == DocStatus.FAILED:
            doc.status = DocStatus.RECEIVED
        audit(session, job.document_id, principal.name, "job_retried", {"job_id": job.id, "kind": job.kind})
        session.flush()
        return job_out(job)


@router.get("/feedback/export")
def export_feedback(request: Request, include_text: bool = False,
                    principal: Principal = Depends(require("admin"))) -> StreamingResponse:
    """Human corrections as JSONL: the raw material for eval sets and fine-tuning."""
    c = request.app.state.components
    with c.db.session() as session:
        human_doc_ids = session.scalars(select(Extraction.document_id).where(Extraction.source == "human")
                                        .distinct()).all()
        records = []
        for doc_id in human_doc_ids:
            versions = session.scalars(select(Extraction).where(Extraction.document_id == doc_id)
                                       .order_by(Extraction.version)).all()
            model = next((v for v in reversed(versions) if v.source == "model"), None)
            final = versions[-1]
            doc = session.get(Document, doc_id)
            before = _field_values(model.data) if model else {}
            after = _field_values(final.data)
            record = {"document_id": doc_id, "sha256": doc.sha256, "provider": model.created_by if model else None,
                      "model": before, "final": after,
                      "corrected_fields": [f for f in FIELD_NAMES if before.get(f) != after.get(f)],
                      "final_line_items": final.data.get("line_items", [])}
            if include_text:
                record["text"] = doc.text
            records.append(json.dumps(record))
        audit(session, None, principal.name, "feedback_exported", {"records": len(records), "with_text": include_text})
    return StreamingResponse(iter(line + "\n" for line in records), media_type="application/x-ndjson",
                             headers={"Content-Disposition": 'attachment; filename="feedback.jsonl"'})
