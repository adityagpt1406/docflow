# DocFlow eval: qwen2.5vl:7b

3 documents, up to 2 revisions, page images on, 2026-12-09 17:48:56.

| Metric | Result |
|---|---|
| Field accuracy (macro, 3 invoices) | 100.0% |
| Invoices with every field right | 100.0% |
| Line items F1 (precision / recall) | 100.0% (100.0% / 100.0%) |
| Invoice vs. not-invoice accuracy | 100.0% |
| Invoices that passed every check | 0.0% |
| ...of which every field is right | 0.0% |
| Flagged for a check that really had a wrong field | 0.0% |
| Documents the agent revised (revisions kept / run) | 3 (0 / 3) |
| Fields the agent's revisions fixed / broke | 0 / 0 |
| Seconds per document, p50 / p95 | 63.68 / 69.01 |
| Model calls per document | 2.0 |
| Failed documents | 0 |

## Per field

| Field | Accuracy |
|---|---|
| vendor_name | 100.0% |
| vendor_vat_id | 100.0% |
| vendor_iban | 100.0% |
| invoice_number | 100.0% |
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
| modern_en | 1 | 100.0% | 100.0% |

## By format

| | Documents | Field accuracy | Every field right |
|---|---|---|---|
| pdf | 3 | 100.0% | 100.0% |
