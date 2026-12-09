"""A scripted stand-in for a model server, so the agent's conversation can be tested without a GPU or a key."""

from __future__ import annotations

import json
from typing import Any

import httpx

from docflow.extraction.agent import DraftChecker
from docflow.extraction.llm import AnthropicExtractor, OpenAICompatibleExtractor

ITEMS = [{"description": "Printer paper A4 (500 sheets)", "quantity": "10", "unit_price": "4.50", "amount": "45.00"},
         {"description": "Toner cartridge black", "quantity": "2", "unit_price": "60.00", "amount": "120.00"}]
FULL_FIELDS = {"vendor_name": "Northwind Office Supplies GmbH", "vendor_vat_id": "DE287364519",
               "vendor_iban": "[[IBAN_1]]", "invoice_number": "NW-1001", "invoice_date": "2026-11-02",
               "due_date": "2026-12-02", "po_number": "PO-4500012345", "currency": "EUR", "subtotal": "165.00",
               "tax_amount": "31.35", "total": "196.35"}


def payload(fields: dict[str, Any], items: list[dict] | None = None, doc_type: str = "invoice",
            suspicious: bool = False, confidence: float = 0.95) -> dict[str, Any]:
    return {"document_type": doc_type, "suspicious_instructions": suspicious,
            "line_items": ITEMS if items is None else items,
            "fields": {k: {"value": v, "confidence": confidence} for k, v in fields.items()}}


class ScriptedModel:
    """Answers round n of a conversation with ``answers[n]`` (the last answer repeats).

    The round is the number of model answers already in the conversation, so the fake behaves like a real
    model that sees its earlier answer and the agent's feedback. Every request body is kept for assertions."""

    def __init__(self, *answers: dict[str, Any] | str, usage: tuple[int, int] = (1600, 500)):
        self.answers = answers
        self.usage = usage
        self.requests: list[dict[str, Any]] = []

    def _round(self, body: dict[str, Any]) -> int:
        return sum(1 for m in body.get("messages", []) if m.get("role") == "assistant")

    def _answer(self, body: dict[str, Any]) -> dict[str, Any] | str:
        self.requests.append(body)
        return self.answers[min(self._round(body), len(self.answers) - 1)]

    def openai_handler(self, request: httpx.Request) -> httpx.Response:
        answer = self._answer(json.loads(request.content))
        content = answer if isinstance(answer, str) else json.dumps(answer)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": self.usage[0],
                                                   "completion_tokens": self.usage[1]}})

    def anthropic_handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        answer = self._answer(body)
        n = self._round(body)
        return httpx.Response(200, json={
            "content": [{"type": "tool_use", "id": f"toolu_{n}", "name": "record_invoice", "input": answer}],
            "stop_reason": "tool_use", "usage": {"input_tokens": self.usage[0], "output_tokens": self.usage[1]}})

    def feedback(self, round_no: int = 1) -> str:
        """The agent's feedback in the request for the given round, as text."""
        last = self.requests[round_no]["messages"][-1]["content"]
        return last if isinstance(last, str) else json.dumps(last)


def openai_model(scripted: ScriptedModel, max_revisions: int = 2, **kw: Any) -> OpenAICompatibleExtractor:
    return OpenAICompatibleExtractor(
        model="docflow-llm", api_key=None, base_url="http://127.0.0.1:11434/v1", timeout_s=5, max_retries=0,
        max_input_chars=60_000, max_output_tokens=2048, temperature=0.0, prices={},
        client=httpx.Client(transport=httpx.MockTransport(scripted.openai_handler)),
        max_revisions=max_revisions, checker=kw.pop("checker", DraftChecker(r"\bPO-?\d{6,12}\b")), **kw)


def anthropic_model(scripted: ScriptedModel, max_revisions: int = 2) -> AnthropicExtractor:
    return AnthropicExtractor(
        model="claude-haiku-5-5", api_key="sk-test", base_url="https://api.test", timeout_s=5, max_retries=0,
        max_input_chars=60_000, max_output_tokens=1024, temperature=0.0, prices={"claude-haiku-5-5": (1.0, 5.0)},
        client=httpx.Client(transport=httpx.MockTransport(scripted.anthropic_handler)), sleep=lambda s: None,
        max_revisions=max_revisions, checker=DraftChecker(r"\bPO-?\d{6,12}\b"))
