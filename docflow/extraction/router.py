"""Provider chain: cost-aware cascade of extraction agents with circuit breakers and graceful degradation.

Chain "anthropic:claude-haiku-5-5,anthropic:claude-sonnet-5-5,heuristic" means:
1. The agent runs on the cheap model (read, check, revise: see ``docflow.extraction.agent``).
2. If its document confidence is below ``escalate_below_confidence``, the agent runs again on the stronger model.
3. If every model provider fails (outage, rate limit, auth), fall back to the offline rule-based extractor and
   mark the result ``degraded`` so routing sends it to a person. Rules never auto-approve on their own when a
   model is configured.
A provider that keeps failing trips its circuit breaker and is skipped during the cool-down,
so an outage costs one timeout per cool-down period instead of one per document.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from docflow.config import Settings
from docflow.extraction.agent import DraftChecker
from docflow.extraction.base import AllProvidersFailedError, ExtractionInput, ExtractionResult, Extractor, ProviderError
from docflow.extraction.heuristic import HeuristicExtractor
from docflow.extraction.llm import AnthropicExtractor, OpenAICompatibleExtractor
from docflow.observability import LLM_COST, LLM_TOKENS, PROVIDER_CALLS

log = logging.getLogger(__name__)


class CircuitBreaker:
    def __init__(self, failure_threshold: int, cooldown_s: float, clock: Callable[[], float] = time.monotonic):
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.failures = 0
        self.opened_at: float | None = None
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.clock() - self.opened_at >= self.cooldown_s else "open"

    def allow(self) -> bool:
        return self.state != "open"

    def record_success(self) -> None:
        with self._lock:
            self.failures = 0
            self.opened_at = None

    def record_failure(self) -> None:
        with self._lock:
            self.failures += 1
            if self.failures >= self.failure_threshold:
                self.opened_at = self.clock()


@dataclass
class RouterOutput:
    result: ExtractionResult
    cross_check: ExtractionResult | None


class ExtractorRouter:
    def __init__(self, extractors: list[Extractor], escalate_below: float, cross_check: bool,
                 breaker_failures: int = 5, breaker_cooldown_s: float = 60.0):
        if not extractors:
            raise ValueError("At least one extractor is required")
        self.extractors = extractors
        self.escalate_below = escalate_below
        self.has_remote = any(e.remote for e in extractors)
        for e in extractors:  # local extractors are fallbacks when remote ones exist
            if self.has_remote and not e.remote:
                e.fallback_only = True
        self.cross_checker = HeuristicExtractor() if (cross_check and self.has_remote) else None
        self.breakers = {e.name: CircuitBreaker(breaker_failures, breaker_cooldown_s) for e in extractors}

    def describe(self) -> list[dict[str, Any]]:
        return [{"name": e.name, "remote": e.remote, "fallback_only": e.fallback_only,
                 "circuit": self.breakers[e.name].state} for e in self.extractors]

    def extract(self, inp: ExtractionInput) -> RouterOutput:
        attempts: list[dict[str, Any]] = []
        best: ExtractionResult | None = None
        remote_failed = False
        total_usage = None
        for idx, extractor in enumerate(self.extractors):
            if extractor.fallback_only and best is not None:
                break
            breaker = self.breakers[extractor.name]
            if not breaker.allow():
                attempts.append({"provider": extractor.name, "outcome": "skipped_circuit_open"})
                PROVIDER_CALLS.labels(extractor.name, "circuit_open").inc()
                remote_failed = remote_failed or extractor.remote
                continue
            started = time.perf_counter()
            try:
                result = extractor.extract(inp)
            except ProviderError as exc:
                breaker.record_failure()
                remote_failed = remote_failed or extractor.remote
                attempts.append({"provider": extractor.name, "outcome": "error", "error": str(exc)[:300],
                                 "latency_ms": round((time.perf_counter() - started) * 1000, 1)})
                PROVIDER_CALLS.labels(extractor.name, "error").inc()
                log.warning("extractor failed", extra={"provider": extractor.name, "error": str(exc)[:200]})
                continue
            breaker.record_success()
            PROVIDER_CALLS.labels(extractor.name, "ok").inc()
            LLM_TOKENS.labels(extractor.name, "in").inc(result.usage.input_tokens)
            LLM_TOKENS.labels(extractor.name, "out").inc(result.usage.output_tokens)
            LLM_COST.labels(extractor.name).inc(result.usage.cost_usd)
            confidence = result.doc_confidence()
            attempts.append({"provider": extractor.name, "outcome": "ok", "doc_confidence": confidence,
                             "latency_ms": round((time.perf_counter() - started) * 1000, 1)})
            if total_usage is None:
                total_usage = result.usage.model_copy()
            else:
                total_usage.add(result.usage)
            if best is None or confidence > best.doc_confidence():
                best = result
            remaining_primary = [e for e in self.extractors[idx + 1:] if not e.fallback_only]
            if confidence >= self.escalate_below or not remaining_primary:
                break
            attempts[-1]["escalated"] = True
        if best is None:
            raise AllProvidersFailedError(attempts)
        best.attempts = attempts
        if total_usage is not None:
            best.usage = total_usage
        best.degraded = remote_failed and not best.provider.startswith(("anthropic:", "openai:"))
        cross = self.cross_checker.extract(inp) if self.cross_checker and best.provider != "heuristic" else None
        return RouterOutput(best, cross)


def build_router(settings: Settings, client_factory: Callable[[], Any] | None = None) -> ExtractorRouter:
    extractors: list[Extractor] = []
    prices = settings.price_table()
    common = {
        "timeout_s": settings.llm_timeout_s,
        "max_retries": settings.llm_max_retries,
        "max_input_chars": settings.llm_max_input_chars,
        "max_output_tokens": settings.llm_max_output_tokens,
        "temperature": settings.llm_temperature,
        "prices": prices,
        "request_evidence": settings.llm_request_evidence,
        "max_revisions": settings.agent_max_revisions,
        "checker": DraftChecker(settings.po_number_pattern, settings.own_vat_id_set(), settings.amount_tolerance),
    }
    for spec in settings.chain():
        kind, _, model = spec.partition(":")
        client = client_factory() if client_factory else None
        if kind == "heuristic":
            extractors.append(HeuristicExtractor())
        elif kind == "anthropic":
            key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key else None
            if not key:
                raise ValueError("DOCFLOW_ANTHROPIC_API_KEY is required for anthropic providers")
            extractors.append(AnthropicExtractor(model, key, settings.anthropic_base_url, client=client,
                                                 api_version=settings.anthropic_version, **common))
        elif kind == "openai":
            key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
            extractors.append(OpenAICompatibleExtractor(model, key, settings.openai_base_url, client=client,
                                                        json_mode=settings.openai_json_mode, **common))
        else:
            raise ValueError(f"Unknown extractor '{spec}' in DOCFLOW_EXTRACTOR_CHAIN")
    return ExtractorRouter(extractors, settings.escalate_below_confidence, settings.cross_check_with_heuristic,
                           settings.circuit_breaker_failures, settings.circuit_breaker_cooldown_s)
