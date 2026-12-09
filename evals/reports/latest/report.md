# DocFlow eval: qwen2.5vl:7b

20 documents, up to 2 revisions, page images on, 2026-12-09 16:50:04.

| Metric | Result |
|---|---|
| Field accuracy (macro, 20 invoices) | 99.6% |
| Invoices with every field right | 95.0% |
| Line items F1 (precision / recall) | 100.0% (100.0% / 100.0%) |
| Invoice vs. not-invoice accuracy | 100.0% |
| Invoices that passed every check | 85.0% |
| ...of which every field is right | 100.0% |
| Flagged for a check that really had a wrong field | 33.3% |
| Documents the agent revised (revisions kept / run) | 3 (0 / 3) |
| Fields the agent's revisions fixed / broke | 0 / 0 |
| Seconds per document, p50 / p95 | 92.65 / 143.0 |
| Model calls per document | 1.15 |
| Failed documents | 0 |

## Per field

| Field | Accuracy |
|---|---|
| vendor_name | 100.0% |
| vendor_vat_id | 100.0% |
| vendor_iban | 100.0% |
| invoice_number | 95.0% |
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
| compact | 5 | 100.0% | 100.0% |
| german | 5 | 100.0% | 100.0% |
| modern_en | 8 | 98.9% | 87.5% |
| uk_letter | 2 | 100.0% | 100.0% |

## By format

| | Documents | Field accuracy | Every field right |
|---|---|---|---|
| pdf | 20 | 99.6% | 95.0% |
