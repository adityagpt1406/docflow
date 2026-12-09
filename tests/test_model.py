"""The model client: request shape, tolerant parsing, structured-output fallback, retries."""

from __future__ import annotations

import json

import httpx
import pytest

from docflow.model import ChatModel, ModelError, load_json_object, parse_answer, system_prompt
from tests.conftest import make_settings
from tests.fakes import FIELDS, ScriptedModel, answer


def client(handler, **settings):
    return ChatModel(make_settings_obj(**settings), client=httpx.Client(transport=httpx.MockTransport(handler)),
                     sleep=lambda s: None)


def make_settings_obj(**overrides):
    import tempfile
    from pathlib import Path

    return make_settings(Path(tempfile.mkdtemp()), **overrides)


def test_a_read_sends_images_text_and_the_schema():
    model = ScriptedModel(answer())
    chat = model.model(make_settings_obj())
    result = chat.read("ACME invoice text", [b"\x89PNG one", b"\x89PNG two"])
    body = model.requests[0]
    assert body["model"] == "qwen2.5vl:7b" and body["temperature"] == 0
    assert body["response_format"]["type"] == "json_schema"
    parts = body["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["image_url", "image_url", "text"]
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "<document>\nACME invoice text\n</document>" in parts[2]["text"]
    assert result.reading.field("total").raw == "196.35" and result.usage.calls == 1


def test_text_only_and_image_only_documents():
    model = ScriptedModel(answer())
    chat = model.model(make_settings_obj())
    chat.read("just text", [])
    assert isinstance(model.requests[0]["messages"][1]["content"], str)
    chat.read("", [b"img"])
    assert "no text layer" in model.requests[1]["messages"][1]["content"][1]["text"]


def test_a_revision_sends_only_the_latest_answer_and_the_feedback():
    model = ScriptedModel(answer())
    model.model(make_settings_obj()).revise("text", [], '{"previous": 1}', "Fix the subtotal.")
    roles = [m["role"] for m in model.requests[0]["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert model.requests[0]["messages"][2]["content"] == '{"previous": 1}'
    assert model.requests[0]["messages"][3]["content"].startswith("Fix the subtotal.")


def test_servers_without_structured_output_fall_back_to_json_mode():
    calls = []

    def handler(request):
        body = json.loads(request.content)
        calls.append(body)
        if body.get("response_format", {}).get("type") == "json_schema":
            return httpx.Response(400, text="unsupported response_format type json_schema")
        content = "```json\n" + json.dumps(answer()) + "\n```"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

    chat = client(handler)
    result = chat.read("text", [])
    assert [c.get("response_format", {}).get("type") for c in calls] == ["json_schema", "json_object"]
    assert "matches this schema" in calls[1]["messages"][0]["content"]
    assert result.reading.field("invoice_number").raw == "NW-1001" and chat.response_format == "json_object"


def test_retries_transient_errors_and_honours_retry_after():
    responses = [httpx.Response(429, headers={"retry-after": "3"}), httpx.Response(503),
                 httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(answer())}}]})]
    slept = []
    chat = ChatModel(make_settings_obj(), client=httpx.Client(transport=httpx.MockTransport(lambda r: responses.pop(0))),
                     sleep=slept.append)
    assert chat.read("text", []).reading.field("total").raw == "196.35"
    assert len(slept) == 2 and 1.5 <= slept[0] <= 3


@pytest.mark.parametrize("handler,message", [
    (lambda r: httpx.Response(401, text="bad key"), "HTTP 401"),
    (lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")), "can't reach the model"),
    (lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "{}"}, "finish_reason": "length"}]}),
     "cut off"),
    (lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "sorry, I can't"}}]}), "not valid JSON"),
])
def test_failures_are_model_errors(handler, message):
    with pytest.raises(ModelError, match=message):
        client(handler, model_max_retries=1).read("text", [])


def test_parsing_is_tolerant_about_shape_and_strict_about_meaning():
    flat = {"vendor_name": "ACME", "total": 12.5, "invoice_number": "n/a", "document_type": "Credit Note"}
    reading = parse_answer(flat)
    assert reading.field("vendor_name").raw == "ACME" and reading.field("vendor_name").confidence == 0.6
    assert reading.field("total").raw == "12.5" and reading.field("invoice_number").raw is None
    assert reading.document_type == "credit_note"
    assert parse_answer({"fields": {"total": {"value": "1", "confidence": 95}}}).field("total").confidence == 0.95
    assert parse_answer({"document_type": "banana", "fields": {}}).document_type == "other"
    with pytest.raises(ModelError):
        parse_answer({"something": "else"})
    with pytest.raises(ModelError):
        parse_answer({"fields": {"total": ["a", "list"]}})
    assert load_json_object('Here you go: {"a": 1} hope that helps') == {"a": 1}
    with pytest.raises(ValueError):
        load_json_object("[1, 2]")


def test_line_items_without_a_description_are_dropped():
    reading = parse_answer(answer(items=[{"description": "", "amount": "1"}, {"description": "Bolt", "amount": "2"}]))
    assert [li.description for li in reading.line_items] == ["Bolt"]


def test_the_prompt_reads_by_meaning_and_never_calculates():
    prompt = system_prompt()
    assert "by what it means" in prompt and '"Net 30"' in prompt and "document_type" in prompt
    assert FIELDS  # the fake's answer key is the clean invoice in conftest


HOLDOUT_LABELS = ("Goods value", "To pay", "Document no", "Issued", "Payment expected by", "Customer reference",
                  "Remit to account", "Tax registration", "Line total", "Article")


def test_the_holdout_layouts_wording_stays_out_of_everything_the_model_reads():
    """The freeform layout measures unseen layouts only if none of its labels leak into the prompt or feedback."""
    import inspect

    from docflow import checks
    from docflow.schema import FIELD_DESCRIPTIONS

    everything = system_prompt() + json.dumps(FIELD_DESCRIPTIONS) + inspect.getsource(checks)
    assert not [label for label in HOLDOUT_LABELS if label.lower() in everything.lower()]
