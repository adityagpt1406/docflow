# DocFlow eval: qwen2.5vl:7b

3 documents, up to 2 revisions, page images on, 2026-12-09 17:05:40.

| Metric | Result |
|---|---|
| Field accuracy (macro, 3 invoices) | 97.0% |
| Invoices with every field right | 66.7% |
| Line items F1 (precision / recall) | 100.0% (100.0% / 100.0%) |
| Invoice vs. not-invoice accuracy | 100.0% |
| Invoices that passed every check | 33.3% |
| ...of which every field is right | 0.0% |
| Flagged for a check that really had a wrong field | 0.0% |
| Documents the agent revised (revisions kept / run) | 2 (0 / 2) |
| Fields the agent's revisions fixed / broke | 0 / 0 |
| Seconds per document, p50 / p95 | 79.83 / 99.62 |
| Model calls per document | 1.6667 |
| Failed documents | 0 |

## Per field

| Field | Accuracy |
|---|---|
| vendor_name | 100.0% |
| vendor_vat_id | 100.0% |
| vendor_iban | 100.0% |
| invoice_number | 66.7% |
| invoice_date | 100.0% |
| due_date | 100.0% |
| po_number | 100.0% |
| currency | 100.0% |
| subtotal | 100.0% |
| tax_amount | 100.0% |
| total | 100.0% |

## By layout (freeform is the holdout layout)

| | Documents | Field accuracy | Every field right |
|---|---|---|---|
| compact | 2 | 100.0% | 100.0% |
| modern_en | 1 | 90.9% | 0.0% |

## By format

| | Documents | Field accuracy | Every field right |
|---|---|---|---|
| pdf | 3 | 97.0% | 66.7% |

## Passed every check but has a wrong field

doc_0003
