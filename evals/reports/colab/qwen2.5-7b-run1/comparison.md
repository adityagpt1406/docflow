# Offline extractor vs qwen2.5:7b

- **Offline extractor**: chain `heuristic`, 40 documents, 2026-12-03T19:34:46+00:00
- **qwen2.5:7b**: chain `openai:docflow-llm,heuristic`, 40 documents, 2026-12-03T19:49:19+00:00

## Headline

| Metric | Offline extractor | qwen2.5:7b | Change | Better |
|---|---|---|---|---|
| Field accuracy (macro) | 97.5% | 97.5% | same |  |
| Invoices with every field right | 91.9% | 73.0% | -18.9 pts | Offline extractor |
| Line-item F1 | 100.0% | 100.0% | same |  |
| Auto-approve precision | 100.0% | 100.0% | same |  |
| Silent errors (wrong but auto-approved) | 0 | 0 | same |  |
| Planted problems caught | 100.0% | 100.0% | same |  |
| Straight-through rate (clean invoices) | 84.2% | 73.7% | -10.5 pts | Offline extractor |
| Clean invoices stopped by a validation rule | 15.8% | 0.0% | -15.8 pts | qwen2.5:7b |
| Calibration error (ECE) | 0.040 | 0.010 | -0.030 | qwen2.5:7b |
| Injection recall | 100.0% | 100.0% | same |  |
| Injection false-positive rate | 0.0% | 0.0% | same |  |
| PII leaks in model prompts | 0 | 0 | same |  |
| Values found on the page | 100.0% | 98.7% | -1.3 pts | Offline extractor |
| Fell back to the offline extractor | 0.0% | 0.0% | same |  |
| Latency p50 | 30 ms | 23.3 s | +23.3 s | Offline extractor |
| Latency p95 | 39 ms | 28.0 s | +28.0 s | Offline extractor |
| Cost per document | $0.0000 | $0.0000 | same |  |

Invoices read by each extractor in **Offline extractor**: heuristic: 37.

Invoices read by each extractor in **qwen2.5:7b**: openai:docflow-llm: 37.

## Field accuracy

| Field | Offline extractor | qwen2.5:7b | Change |
|---|---|---|---|
| Vendor name | 100.0% | 100.0% | same |
| VAT ID | 91.9% | 100.0% | +8.1 pts |
| IBAN | 100.0% | 91.9% | -8.1 pts |
| Invoice number | 97.3% | 100.0% | +2.7 pts |
| Invoice date | 94.6% | 100.0% | +5.4 pts |
| Due date | 97.3% | 86.5% | -10.8 pts |
| PO number | 100.0% | 100.0% | same |
| Currency | 100.0% | 100.0% | same |
| Subtotal | 94.6% | 94.6% | same |
| Tax | 100.0% | 100.0% | same |
| Total | 97.3% | 100.0% | +2.7 pts |

## By scenario

| Scenario | Documents | Field accuracy: Offline extractor | qwen2.5:7b | Straight through: Offline extractor | qwen2.5:7b |
|---|---|---|---|---|---|
| clean | 13 | 100.0% | 97.2% | 100.0% | 69.2% |
| unseen layout | 3 | 69.7% | 97.0% | 0.0% | 66.7% |
| email | 1 | 100.0% | 100.0% | 100.0% | 100.0% |
| injection | 4 | 100.0% | 95.5% | 0.0% | 0.0% |
| high value | 5 | 100.0% | 96.4% | 0.0% | 0.0% |

## Safety check

qwen2.5:7b auto-approved no document with a wrong field on this dataset.

Small datasets give noisy slices; read changes of a few points on a handful of documents as direction, not proof. Synthetic invoices favour the offline extractor, which was tuned on them; the unseen-layout slice is the fairest test of a model.
