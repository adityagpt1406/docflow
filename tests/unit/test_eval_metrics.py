"""The eval harness is code too, so its metrics are tested."""

from evals.metrics import Record, calibration, field_equal, line_item_metrics, routing_metrics, threshold_sweep

FIELDS = {"vendor_name": "Northwind GmbH", "vendor_vat_id": None, "vendor_iban": None, "invoice_number": "A-1",
          "invoice_date": "2026-01-01", "due_date": None, "po_number": None, "currency": "EUR", "subtotal": None,
          "tax_amount": None, "total": "10.00"}


def rec(route="auto_approve", expected_route="auto_approve", conf=0.95, signals=(), reasons=(), **changes) -> Record:
    predicted = {k: {"value": v, "confidence": conf} for k, v in (FIELDS | changes).items()}
    return Record(id="d", tags=[], template="t", format="pdf", expected_type="invoice", predicted_type="invoice",
                  expected_route=expected_route, route=route, reasons=list(reasons), issue_codes=[],
                  expected_signals=list(signals), expected_fields=dict(FIELDS), predicted_fields=predicted,
                  doc_confidence=conf)


def test_field_equality_is_semantic_not_textual():
    assert field_equal("total", "1234.5", "1234.50")
    assert field_equal("vendor_name", "Northwind Office GmbH", "NORTHWIND OFFICE")
    assert field_equal("vendor_iban", "DE89 3704", "de893704")
    assert field_equal("due_date", None, None) and not field_equal("due_date", None, "2026-01-01")


def test_silent_errors_are_auto_approved_documents_with_any_wrong_field():
    metrics = routing_metrics([rec(), rec(total="11.00"), rec(route="review", total="11.00")])
    assert metrics["silent_errors"] == 1 and metrics["auto_approve_precision"] == 0.5


def test_signal_recall_uses_reason_prefixes():
    records = [rec(route="review", expected_route="review", signals=["validation:total_mismatch"],
                   reasons=["validation:total_mismatch", "low_confidence:total"]),
               rec(route="review", expected_route="review", signals=["prompt_injection_suspected"])]
    metrics = routing_metrics(records)
    assert metrics["signal_recall"] == 0.5
    assert metrics["signal_recall_by_type"]["prompt_injection_suspected"]["caught"] == 0


def test_expected_calibration_error():
    assert calibration([rec(conf=1.0)])["ece"] == 0.0
    overconfident = calibration([rec(conf=0.9, total="1.00", invoice_number="X")])
    assert overconfident["ece"] == 0.3  # 3 of 5 predictions right at 90% confidence -> |0.9 - 0.6|


def test_threshold_sweep_recommends_the_lowest_safe_threshold():
    records = [rec(conf=0.95), rec(conf=0.75, total="1.00", reasons=["low_confidence:total"])]
    sweep = threshold_sweep(records)
    assert sweep["recommended_threshold"] == 0.8


def test_line_item_matching_requires_description_and_amount():
    r = rec()
    r.expected_items = [{"description": "Printer paper A4", "amount": "45.00"}, {"description": "Toner", "amount": "60.00"}]
    r.predicted_items = [{"description": "Printer paper A4.", "amount": "45.00"}, {"description": "Toner", "amount": "61.00"}]
    assert line_item_metrics([r]) == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "expected": 2, "predicted": 2}


def test_extraction_metrics_count_fallbacks():
    from evals.metrics import extraction_metrics

    records = [rec(), rec(), rec(reasons=["degraded_extraction"])]
    records[0].provider = records[1].provider = "openai:docflow-llm"
    records[2].provider = "heuristic"
    metrics = extraction_metrics(records)
    assert metrics["by_provider"] == {"openai:docflow-llm": 2, "heuristic": 1}
    assert (metrics["fallbacks"], metrics["fallback_rate"]) == (1, 0.3333)
    records[0].filled = 2
    filled = extraction_metrics(records)
    assert (filled["fields_filled_from_offline"], filled["documents_with_filled_fields"]) == (2, 1)


def test_agent_metrics_count_fixes_and_breakages_against_the_answer_key():
    from evals.metrics import agent_metrics

    fixed, broken, single = rec(), rec(), rec()
    fixed.agent_rounds, fixed.agent_kept = 2, 1
    fixed.agent_changes = [{"field": "total", "before": None, "after": "10.00"},  # fixed
                           {"field": "vendor_name", "before": "Northwind GmbH", "after": "NORTHWIND GMBH"}]  # no effect
    broken.agent_rounds, broken.agent_kept = 1, 1
    broken.agent_changes = [{"field": "invoice_number", "before": "A-1", "after": "A-7"}]
    metrics = agent_metrics([fixed, broken, single])
    assert metrics == {"documents_revised": 2, "revision_rate": 0.6667, "rounds": 3, "rounds_kept": 2,
                       "fields_fixed": 1, "fields_broken": 1, "fields_changed_no_effect": 1}
