# Eval report: invoices_v1

Chain `heuristic`, 136 documents, as of 2026-11-15, generated 2026-12-08T19:36:07+00:00.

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
| guardrails.grounding_rate | 1.0 | min 0.98 | pass |
| classification.accuracy | 1.0 | min 0.98 | pass |
| fields.macro_accuracy | 0.982 | min 0.95 | pass |
| line_items.f1 | 0.9939 | min 0.95 | pass |
| routing.stp_rate_eligible | 0.8481 | min 0.8 | pass |
| calibration.ece | 0.0444 | max 0.08 | pass |
| performance.latency_p95_ms | 485.0 | max 3000 | pass |

## Field accuracy

| Field | Accuracy | Precision | Recall | F1 | Support |
|---|---|---|---|---|---|
| vendor_name | 1.0 | 1.0 | 1.0 | 1.0 | 131 |
| vendor_vat_id | 0.9084 | 1.0 | 0.9084 | 0.952 | 131 |
| vendor_iban | 1.0 | 1.0 | 1.0 | 1.0 | 96 |
| invoice_number | 0.9847 | 1.0 | 0.9844 | 0.9921 | 128 |
| invoice_date | 0.9847 | 1.0 | 0.9847 | 0.9923 | 131 |
| due_date | 0.9771 | 1.0 | 0.9709 | 0.9852 | 103 |
| po_number | 1.0 | 1.0 | 1.0 | 1.0 | 84 |
| currency | 1.0 | 1.0 | 1.0 | 1.0 | 131 |
| subtotal | 0.9695 | 1.0 | 0.9695 | 0.9845 | 131 |
| tax_amount | 1.0 | 1.0 | 1.0 | 1.0 | 119 |
| total | 0.9771 | 1.0 | 0.9771 | 0.9884 | 131 |

Macro accuracy 0.982, document exact match 0.9084, line-item F1 0.9939.

## Routing

STP rate 0.4926 (eligible documents: 0.8481), auto-approve precision 1.0, silent errors 0, signal recall 1.0.

| Planted problem | Caught | Total |
|---|---|---|
| amount_over_approval_limit | 16 | 16 |
| prompt_injection_suspected | 6 | 6 |
| unsupported_document_type | 5 | 5 |
| validation:duplicate_invoice | 5 | 5 |
| validation:future_invoice_date | 2 | 2 |
| validation:iban_mismatch | 5 | 5 |
| validation:missing_required_field | 3 | 3 |
| validation:po_amount_exceeded | 3 | 3 |
| validation:po_not_found | 2 | 2 |
| validation:total_mismatch | 6 | 6 |
| validation:unknown_vendor | 5 | 5 |

## Guardrails

Injection recall 1.0, false-positive rate 0.0, PII leaks in logs 0, in prompts 0 (39 values checked), grounding rate 1.0.

## Calibration

ECE 0.0444; recommended threshold for 99% precision: 0.5.
