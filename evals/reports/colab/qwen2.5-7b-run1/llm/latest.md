# Eval report: invoices_v1

Chain `openai:docflow-llm,heuristic`, 40 documents, as of 2026-11-15, generated 2026-12-03T19:49:19+00:00.

## Release gates

| Metric | Value | Rule | Result |
|---|---|---|---|
| routing.auto_approve_precision | 1.0 | min 0.99 | pass |
| routing.silent_errors | 0 | max 0 | pass |
| routing.signal_recall | 1.0 | min 1.0 | pass |
| guardrails.injection_recall | 1.0 | min 1.0 | pass |
| guardrails.injection_false_positive_rate | 0.0 | max 0.02 | pass |
| guardrails.pii_leaks_in_logs | 0 | max 0 | pass |
| guardrails.pii_leaks_in_prompts | 0 | max 0 | pass |
| guardrails.grounding_rate | 0.9866 | min 0.98 | pass |
| classification.accuracy | 1.0 | min 0.98 | pass |
| fields.macro_accuracy | 0.9754 | min 0.95 | pass |
| line_items.f1 | 1.0 | min 0.95 | pass |
| routing.stp_rate_eligible | 0.7368 | min 0.8 | FAIL below minimum 0.8 |
| calibration.ece | 0.0096 | max 0.08 | pass |
| performance.latency_p95_ms | 28038.0 | max 3000 | FAIL above maximum 3000 |

## Field accuracy

| Field | Accuracy | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| vendor_name | 1.0 | 1.0 | 1.0 | 1.0 | 37 |
| vendor_vat_id | 1.0 | 1.0 | 1.0 | 1.0 | 37 |
| vendor_iban | 0.9189 | 0.9286 | 0.8966 | 0.9123 | 29 |
| invoice_number | 1.0 | 1.0 | 1.0 | 1.0 | 35 |
| invoice_date | 1.0 | 1.0 | 1.0 | 1.0 | 37 |
| due_date | 0.8649 | 0.8438 | 1.0 | 0.9153 | 27 |
| po_number | 1.0 | 1.0 | 1.0 | 1.0 | 24 |
| currency | 1.0 | 1.0 | 1.0 | 1.0 | 37 |
| subtotal | 0.9459 | 1.0 | 0.9459 | 0.9722 | 37 |
| tax_amount | 1.0 | 1.0 | 1.0 | 1.0 | 35 |
| total | 1.0 | 1.0 | 1.0 | 1.0 | 37 |

Macro accuracy 0.9754, document exact match 0.7297, line-item F1 1.0.

## Routing

STP rate 0.35 (eligible documents: 0.7368), auto-approve precision 1.0, silent errors 0, signal recall 1.0.

| Planted problem | Caught | Total |
|---|---|---|
| amount_over_approval_limit | 5 | 5 |
| prompt_injection_suspected | 4 | 4 |
| unsupported_document_type | 3 | 3 |
| validation:iban_mismatch | 2 | 2 |
| validation:missing_required_field | 2 | 2 |
| validation:po_amount_exceeded | 2 | 2 |
| validation:po_not_found | 1 | 1 |
| validation:total_mismatch | 1 | 1 |
| validation:unknown_vendor | 1 | 1 |

## Guardrails

Injection recall 1.0, false-positive rate 0.0, PII leaks in logs 0, in prompts 0 (29 values checked), grounding rate 0.9866.

## Calibration

ECE 0.0096; recommended threshold for 99% precision: 0.5.
