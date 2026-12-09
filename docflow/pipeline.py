"""Pipeline orchestration: text -> guardrails -> AI agent (classify, read, self-check, revise) -> normalise ->
ground -> validate -> score -> route -> persist. Every stage is timed (stored per document and exported to
Prometheus) so the UI can show a per-document trace.

The model decides what the document is and reads it; everything after that is deterministic and independent
of the model, so a model mistake or a successful prompt injection can't approve a payment on its own."""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from sqlalchemy import text as sql_text
from sqlalchemy.orm import Session

from docflow.classify import classify
from docflow.config import Settings
from docflow.extraction.base import ExtractionInput, ExtractionResult, InvoiceView, PageImage
from docflow.extraction.postprocess import normalize_result
from docflow.extraction.router import ExtractorRouter
from docflow.guardrails.completeness import check_completeness, completeness_reasons
from docflow.guardrails.grounding import ground_result
from docflow.guardrails.injection import InjectionResult, detect_injection
from docflow.guardrails.pii import PIIVault
from docflow.ingest.text import extract_text, page_images
from docflow.models import DocStatus, Document, Extraction, utcnow
from docflow.normalize import invoice_number_key
from docflow.observability import DOCS_ROUTED, GUARDRAIL_HITS, REVIEW_REASONS, STAGE_LATENCY, document_id_var
from docflow.queue import JobQueue
from docflow.routing import AUTO_APPROVE, RouteDecision, decide
from docflow.scoring import compute_agreement, score_result
from docflow.services import approve_document, audit
from docflow.storage import LocalStorage
from docflow.validation.reference import DbReferenceData, VendorMatch, match_vendor
from docflow.validation.rules import Issue, RuleContext, run_rules

log = logging.getLogger(__name__)


@contextmanager
def stage(timings: dict[str, float], name: str) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        timings[name] = round(timings.get(name, 0.0) + elapsed * 1000, 2)
        STAGE_LATENCY.labels(name).observe(elapsed)


@dataclass
class Evaluation:
    issues: list[Issue]
    grounding: dict[str, bool]
    vendor_match: VendorMatch | None
    doc_confidence: float
    agreement: dict[str, bool] = field(default_factory=dict)


def evaluate(session: Session, settings: Settings, doc: Document, result: ExtractionResult, text: str,
             timings: dict[str, float], cross_check: ExtractionResult | None = None,
             today: date | None = None) -> Evaluation:
    """Grounding, validation and scoring for an already-normalised extraction."""
    ref = DbReferenceData(session)
    with stage(timings, "grounding"):
        grounding = ground_result(text, result)
    with stage(timings, "validation"):
        inv = InvoiceView(result)
        vendor_match = match_vendor(inv.str("vendor_name"), inv.str("vendor_vat_id"), ref.vendors(),
                                    settings.vendor_match_threshold)
        vendor_id = vendor_match.vendor.id if vendor_match else None
        key = invoice_number_key(inv.str("invoice_number"))
        if session.get_bind().dialect.name == "postgresql" and vendor_id and key:
            # Serialise concurrent workers on the same (vendor, invoice number) so duplicates can't race.
            lock_id = int(hashlib.sha256(f"{vendor_id}:{key}".encode()).hexdigest()[:15], 16)
            session.execute(sql_text("SELECT pg_advisory_xact_lock(:k)"), {"k": lock_id})
        ctx = RuleContext(
            today=today or date.today(),
            vendor_match=vendor_match,
            po=ref.find_po(inv.str("po_number")),
            duplicates=ref.find_duplicates(vendor_id, key, doc.id),
            similar=ref.find_similar(vendor_id, inv.amount("total"), inv.str("invoice_date"), doc.id),
            allowed_currencies=settings.currencies(),
            tolerance=settings.amount_tolerance,
            max_age_days=settings.max_invoice_age_days,
            po_tolerance_pct=settings.po_overrun_tolerance_pct,
        )
        issues = run_rules(inv, ctx)
    with stage(timings, "scoring"):
        agreement = compute_agreement(result, cross_check)
        doc_conf = score_result(result, issues, grounding, agreement, vendor_match, ctx.po, settings.amount_tolerance)
    return Evaluation(issues, grounding, vendor_match, doc_conf, agreement)


def apply_summary(doc: Document, result: ExtractionResult, vendor_match: VendorMatch | None) -> None:
    inv = InvoiceView(result)
    doc.vendor_id = vendor_match.vendor.id if vendor_match else None
    doc.vendor_name = vendor_match.vendor.name if vendor_match else inv.str("vendor_name")
    doc.invoice_number = inv.str("invoice_number")
    doc.invoice_number_norm = invoice_number_key(inv.str("invoice_number"))
    doc.invoice_date = inv.str("invoice_date")
    doc.currency = inv.str("currency")
    total = inv.amount("total")
    doc.total = Decimal(total) if total is not None else None


class Pipeline:
    def __init__(self, settings: Settings, router: ExtractorRouter, storage: LocalStorage, queue: JobQueue,
                 today_fn: Callable[[], date] = date.today):
        self.settings = settings
        self.router = router
        self.storage = storage
        self.queue = queue
        self.today_fn = today_fn  # injectable so evals are reproducible on any calendar day

    def process(self, session: Session, doc: Document, today: date | None = None) -> RouteDecision:
        token = document_id_var.set(doc.id)
        try:
            return self._process(session, doc, today)
        finally:
            document_id_var.reset(token)

    def _process(self, session: Session, doc: Document, today: date | None) -> RouteDecision:
        today = today or self.today_fn()
        started = time.perf_counter()
        timings: dict[str, float] = {}
        flags = dict(doc.flags or {})

        with stage(timings, "text_extraction"):
            original = self.storage.get(doc.storage_key)
            extracted = extract_text(original, doc.content_type)
        doc.text, doc.page_count, doc.text_method = extracted.text, extracted.pages, extracted.method
        flags["text_warnings"] = extracted.warnings

        with stage(timings, "guardrails"):
            injection: InjectionResult = detect_injection(extracted.text, extracted.zero_width_removed)
            vault = PIIVault()
            safe_text = vault.tokenize(extracted.text)
        flags["injection"] = injection.to_dict()
        flags["pii_tokenized"] = vault.summary()
        if injection.detected:
            GUARDRAIL_HITS.labels("prompt_injection").inc()
        if vault.counts:
            GUARDRAIL_HITS.labels("pii_tokenized").inc()

        result: ExtractionResult | None = None
        evaluation: Evaluation | None = None
        extra_reasons: list[str] = []
        doc_type: str | None = None
        if not extracted.text.strip():
            extra_reasons.append("no_text_extracted")
            doc_type = "unknown"
        else:
            images: list[PageImage] = []
            if self.settings.llm_send_page_images and self.router.has_remote:
                with stage(timings, "page_images"):
                    images = [PageImage(png) for png in page_images(
                        original, doc.content_type, self.settings.llm_image_dpi, self.settings.llm_max_images)]
                flags["page_images_sent"] = len(images)
            ref = DbReferenceData(session)
            with stage(timings, "extraction"):
                out = self.router.extract(ExtractionInput(extracted.text, safe_text, vault, ref.vendor_names(),
                                                          images))
            result = out.result
            # The agent decides what the document is. Only when no model answered (offline fallback) do
            # keyword rules decide, and those results always go to a person when a model was configured.
            doc_type = result.document_type
            if doc_type is None or result.provider == "heuristic":  # no model decided: keyword rules do
                doc_type, flags["classification_confidence"] = classify(extracted.text)
            flags["classification"] = {"document_type": doc_type, "by": result.provider}
            if doc_type == "invoice" and result.provider != "heuristic":
                # A second, rule-based opinion can only send a document to a person, never approve one: if the
                # keyword rules clearly recognise another kind of document, someone checks the model's call.
                rule_type, rule_confidence = classify(extracted.text)
                flags["classification"]["rules"] = {"document_type": rule_type, "confidence": rule_confidence}
                if rule_type not in ("invoice", "other"):
                    extra_reasons.append(f"unsupported_document_type_suspected:{rule_type}")
            flags["agent"] = result.agent_steps
            flags["provider_attempts"] = result.attempts
            flags["extraction_warnings"] = result.warnings
            doc.provider = result.provider
            doc.tokens_in, doc.tokens_out = result.usage.input_tokens, result.usage.output_tokens
            doc.cost_usd = result.usage.cost_usd
            if doc_type != "invoice":
                result = None  # not something to pay: a person decides what to do with it
            else:
                with stage(timings, "normalization"):
                    normalize_result(result)
                    if out.cross_check is not None:
                        normalize_result(out.cross_check)
                evaluation = evaluate(session, self.settings, doc, result, extracted.text, timings,
                                      out.cross_check, today)
                with stage(timings, "completeness"):
                    findings = check_completeness(extracted.text, result, self.settings.po_number_pattern,
                                                  self.settings.own_vat_id_set())
                flags["completeness"] = findings
                extra_reasons += completeness_reasons(findings)
                if result.suspicious_instructions:
                    GUARDRAIL_HITS.labels("llm_reported_injection").inc()
                flags["grounding"] = evaluation.grounding
                flags["agreement"] = evaluation.agreement
        doc.doc_type = doc_type

        issues = evaluation.issues if evaluation else []
        decision = decide(doc_type, result, issues, injection, self.settings, extra_reasons, today)

        if result is not None and evaluation is not None:
            version = doc.current_version + 1
            session.add(Extraction(document_id=doc.id, version=version, source="model",
                                   data=result.model_dump(mode="json"), created_by=result.provider))
            doc.current_version = version
            apply_summary(doc, result, evaluation.vendor_match)

        doc.issues = [i.to_dict() for i in issues]
        doc.flags = flags
        doc.confidence = evaluation.doc_confidence if evaluation else 0.0
        doc.route, doc.would_route = decision.route, decision.would_route
        doc.route_reasons = decision.reasons
        doc.priority = decision.priority
        doc.stage_timings = timings
        doc.latency_ms = int((time.perf_counter() - started) * 1000)
        doc.processed_at = utcnow()
        doc.error = None

        DOCS_ROUTED.labels(decision.route).inc()
        for reason in decision.reasons:
            REVIEW_REASONS.labels(reason.split(":")[0] if reason.startswith("low_confidence") else reason).inc()

        audit(session, doc.id, "system", "processed", {
            "route": decision.route, "would_route": decision.would_route, "reasons": decision.reasons,
            "confidence": doc.confidence, "provider": doc.provider, "latency_ms": doc.latency_ms,
        })
        if decision.route == AUTO_APPROVE:
            approve_document(session, self.queue, doc, actor="system", system=True)
        else:
            doc.status = DocStatus.NEEDS_REVIEW
        log.info("document processed", extra={"route": decision.route, "confidence": doc.confidence,
                                               "latency_ms": doc.latency_ms})
        return decision
