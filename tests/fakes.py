"""A scripted stand-in for the model server, so the agent can be tested without a model."""

from __future__ import annotations

import json
from typing import Any

import httpx

from docflow.config import Settings
from docflow.model import ChatModel

ITEMS = [{"description": "Printer paper A4 (500 sheets)", "quantity": "10", "unit_price": "4.50", "amount": "45.00"},
         {"description": "Toner cartridge black", "quantity": "2", "unit_price": "60.00", "amount": "120.00"}]
FIELDS = {"vendor_name": "Northwind Office Supplies GmbH", "vendor_vat_id": "DE287364519",
          "vendor_bank_account": "DE89 3704 0044 0532 0130 00", "invoice_number": "NW-1001", "invoice_date": "2026-11-02",
          "due_date": "2026-12-02", "po_number": "PO-4500012345", "currency": "EUR", "subtotal": "165.00",
          "tax_amount": "31.35", "total": "196.35"}


def answer(fields: dict[str, Any] | None = None, items: list[dict] | None = None, doc_type: str = "invoice",
           confidence: float = 0.95, **changes: Any) -> dict[str, Any]:
    values = (FIELDS if fields is None else fields) | changes
    return {"document_type": doc_type, "suspicious_instructions": False,
            "line_items": ITEMS if items is None else items,
            "fields": {k: {"value": v, "confidence": confidence} for k, v in values.items()}}


class ScriptedModel:
    """Answers round n of the conversation with answers[n] (the last one repeats). Keeps every request."""

    def __init__(self, *answers: dict[str, Any] | str, status: int = 200):
        self.answers = answers
        self.status = status
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if self.status != 200:
            return httpx.Response(self.status, text="model unavailable")
        n = sum(1 for m in body["messages"] if m["role"] == "assistant")
        reply = self.answers[min(n, len(self.answers) - 1)]
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 1500, "completion_tokens": 400}})

    def model(self, settings: Settings) -> ChatModel:
        return ChatModel(settings, client=httpx.Client(transport=httpx.MockTransport(self.handler)),
                         sleep=lambda s: None)

    def feedback(self, request_no: int = 1) -> str:
        return self.requests[request_no]["messages"][-1]["content"]
