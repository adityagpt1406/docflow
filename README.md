# DocFlow: invoices in, tables out

DocFlow reads invoices with an AI agent and writes them into database tables. Send it a PDF, a scan, a photo or an e-mailed invoice in any layout or language, and you get one row in `invoices` (vendor, tax ID, bank account, invoice number, dates, PO number, currency, subtotal, tax, total) and one row per item in `invoice_line_items`. Other systems can query those tables, export them as CSV, or receive them through the REST API.

The agent is a [LangGraph](https://langchain-ai.github.io/langgraph/) graph around an open-source vision model ([Qwen2.5-VL](https://ollama.com/library/qwen2.5vl), run locally with [Ollama](https://ollama.com)). The model reads the page images and the text; the agent checks that reading against the document and sends the model back to fix what doesn't hold up, until every check passes or the rounds run out.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adityagpt1406/docflow/blob/main/notebooks/colab.ipynb) Run the agent and the evals on a free Colab GPU: see [Run it on Google Colab](#run-it-on-google-colab).

**Live demo: https://docflow-mtl6.onrender.com** (it needs a hosted model configured to read invoices: see [Public demo on Render](#public-demo-on-render)).

![The DocFlow web UI: a list of read invoices on the left; on the right the selected invoice's page, its fields and line items, and the agent's steps](docs/app.png)

## How it works

```mermaid
flowchart LR
  F[PDF / scan / photo / e-mail] --> I[Ingest: text layer or OCR,<br/>page images]
  I --> R[read: the vision model<br/>records the invoice as JSON]
  R --> C{check: is every value<br/>backed by the document?}
  C -- every check passes --> D[finish: normalise, save<br/>invoices + line items]
  C -- problems, rounds left --> V[revise: the problems go back<br/>to the model]
  V --> C
  C -- revision no better,<br/>or no rounds left --> D
```

1. **Ingest** (`docflow/ingest.py`). The file's real type comes from its first bytes. The text comes from the PDF's text layer, from Tesseract OCR for scans and photos, or from an e-mail's body. The first pages are rendered as PNG images for the vision model.
2. **read** (`docflow/graph.py`, `docflow/model.py`). The model gets the page images and the text and answers with one JSON object: what the document is (invoice, credit note, receipt, purchase order, quote, statement, contract, letter or other), every field with a confidence, and the line items. Structured output (`json_schema`) keeps small models on the schema; servers without it fall back to JSON mode automatically. The prompt says invoices come in every language and layout, so values are identified by meaning, not by label wording, and that values are copied as printed, never calculated ("Net 30" is not a due date).
3. **check** (`docflow/checks.py`). The reading is tested against the document itself:
   - every value is printed on the page (in any of its usual renderings: `1.234,56` and `1,234.56`, `02.11.2026` and `2 November 2026`, an ID with or without its hyphens),
   - the required fields (vendor, invoice number, invoice date, currency, total) are filled, and amounts and dates are readable,
   - subtotal + tax = total, and the line items add up,
   - every money amount and bank account printed on the page has been captured somewhere,
   - no value is used for two different fields, and no date is used as a document number (the invoice number is never the PO number, the invoice date or the tax ID).
4. **revise**. The problems go back to the model in plain words, quoting the lines it missed, and it records a corrected invoice. The correction is kept only if it has fewer problems than the best reading so far, so a model that "fixes" a correct value to make a check pass can't make the result worse. Problems with the reading count before arithmetic: a document that itself doesn't add up only shows it once every amount is read, so capturing a missed amount still counts as progress. At most `DOCFLOW_MAX_REVISIONS` rounds (default 2).
5. **finish**. The best reading is normalised (amounts as decimals, ISO dates, currency codes), every value is located on the page, and the document gets a status:

| Status | Meaning |
|---|---|
| `extracted` | Every check passed |
| `needs_attention` | Problems remain after the last round; the UI and API list them |
| `not_invoice` | The model says it's another kind of document; no invoice row is written |
| `failed` | The model couldn't be reached or never gave a usable answer; the error is stored |

Every step is stored with the document (what the model first read, which checks failed, what each revision changed, whether it was kept) and shown in the UI under "What the agent did".

New steps are new nodes and edges in `build_agent` in `docflow/graph.py`: a vendor lookup, a second, larger model for documents still failing checks, a human approval step.

## Quick start on a Mac

Written for an Apple-silicon Mac with 16 GB of memory.

```bash
# 1. The model (a 7B vision model needs about 6 GB; qwen2.5vl:3b is faster and less accurate)
brew install ollama tesseract      # or the Ollama app from ollama.com
ollama serve &                     # skip if the Ollama app is running
ollama pull qwen2.5vl:7b

# 2. DocFlow (Python 3.11+, Node 20+)
git clone https://github.com/adityagpt1406/docflow.git && cd docflow
python3 -m venv .venv && source .venv/bin/activate
make install                       # pip install -e ".[dev]" and npm ci
make build-ui
cp .env.example .env

# 3. Check the model can read an invoice, then start the app
make check-model                   # reads a tiny invoice; the first call also loads the model
make serve                         # http://localhost:8000
```

Open http://localhost:8000, drop in an invoice or click **Try a sample invoice**. A 7B vision model on a laptop takes tens of seconds per document, more when the agent revises; `make eval LIMIT=10` measures it on your machine.

Any OpenAI-compatible server works in place of Ollama: LM Studio, an MLX server, vLLM on a GPU box, or a hosted API. Set `DOCFLOW_MODEL`, `DOCFLOW_MODEL_BASE_URL` and, for hosted APIs, `DOCFLOW_MODEL_API_KEY`. For a text-only model, set `DOCFLOW_SEND_PAGE_IMAGES=false`.

## Run it on Google Colab

[`notebooks/colab.ipynb`](notebooks/colab.ipynb) runs everything on a free Colab T4 GPU, no Mac needed: open it with the badge above, choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. It installs Tesseract and Ollama, downloads Qwen2.5-VL 7B, clones this repository, runs the tests and `check-model`, then the accuracy evals, and saves the reports (as a download and in `MyDrive/docflow/`). Optional cells read your own uploaded invoices and open the web UI through Colab's port proxy.

The real-invoice datasets are kept out of git; to evaluate on them, zip the folders under `data/datasets/` into `docflow-datasets.zip` and put it in `MyDrive/docflow/` (or upload it when the notebook asks). Colab starts from a clean machine each session, so setup (about 5 minutes) runs every time.

## Using it

**Web UI.** Upload files (or drag them in), watch them being read, and open one to see the page next to its fields, line items and the agent's steps. **Read again** re-runs the agent (after changing the model, say). `invoices.csv` and `line_items.csv` at the top download the tables.

**REST API.**

```bash
curl -F "files=@invoice.pdf" -F "files=@scan.png" http://localhost:8000/api/documents   # queue; returns ids
curl http://localhost:8000/api/documents                                                # list, newest first
curl http://localhost:8000/api/documents/<id>                                           # invoice, line items, steps
curl http://localhost:8000/api/export/invoices.csv
```

| Endpoint | What it does |
|---|---|
| `POST /api/documents` | Upload one or more files (multipart field `files`); each is read in the background |
| `GET /api/documents` | List documents (`?status=extracted`, `needs_attention`, `not_invoice` or `failed`) |
| `GET /api/documents/{id}` | The invoice fields (value, as printed, confidence, where on the page), line items, the agent's steps and any remaining problems |
| `GET /api/documents/{id}/file`, `/page/{n}.png` | The original file; a page as an image |
| `POST /api/documents/{id}/reprocess` | Run the agent again |
| `DELETE /api/documents/{id}` | Delete a document and its invoice |
| `GET /api/export/invoices.csv`, `/api/export/line_items.csv` | The tables as CSV |
| `GET /api/status` | The model, the agent's settings, and whether the model server answers |

FastAPI's interactive docs are at http://localhost:8000/docs.

**Command line.**

```bash
python -m docflow process ~/Invoices/            # every PDF, image, .txt and .eml in the folder, into the database
python -m docflow process a.pdf b.png --json     # one JSON object per document
python -m docflow check-model
```

**The tables.** SQLite at `data/docflow.db` by default. For a shared database, set `DOCFLOW_DATABASE_URL=postgresql+psycopg://user:pass@host/db` and `pip install ".[postgres]"`; the tables are created on start.

| Table | Columns |
|---|---|
| `invoices` | `document_id`, `vendor_name`, `vendor_vat_id`, `vendor_bank_account`, `invoice_number`, `invoice_date` (DATE), `due_date` (DATE), `po_number`, `currency`, `subtotal`, `tax_amount`, `total` (NUMERIC), `details` (per field: as printed, confidence, position on the page) |
| `invoice_line_items` | `invoice_id`, `position`, `description`, `quantity`, `unit_price`, `amount` |
| `documents` | the file, its status, the model, calls, tokens, seconds, the agent's steps and remaining problems |

## Measuring accuracy

`evals/` holds a labelled dataset of 136 synthetic documents (`evals/datasets/invoices_v1`): six invoice layouts, US, EU and Swiss number formats, ambiguous dates, scans, e-mailed invoices, invoices that don't add up, and five documents that aren't invoices. One layout, `freeform`, is a holdout: its label wording was never used when writing the prompt, so it shows how the agent does on a layout it has never seen.

```bash
make eval                                                     # every document, with the model in .env
python -m evals.run --limit 20 --progress                     # a quick look
python -m evals.run --revisions 0 --out evals/reports/read-once
python -m evals.run --revisions 2 --out evals/reports/agent
python -m evals.compare evals/reports/read-once evals/reports/agent --labels "Read once" "Agent"
python -m evals.run --ids doc_0003 doc_0017 --out evals/reports/check   # just these documents
```

Each document goes through the real pipeline. The report (`report.md`, `report.json`, `predictions.jsonl`) has:

| Metric | What it tells you |
|---|---|
| Field accuracy, per field and macro | How often each value matches the answer key (amounts as numbers, IDs ignoring punctuation, vendor names ignoring legal suffixes) |
| Invoices with every field right | The share you could use without touching |
| Line items precision / recall / F1 | A row counts when its description is similar (80%+) and its amount matches |
| Invoice vs. not-invoice accuracy | Whether the agent recognises what isn't an invoice |
| Right when every check passed | Of the invoices marked `extracted`, how many have every field right: whether you can trust the status |
| Flagged and actually wrong | Of the `needs_attention` invoices, how many really have a wrong field: whether the flags are worth looking at |
| Fields the revisions fixed / broke | Against the answer key: what the agent's check-and-revise loop adds over the model's first reading |
| By layout and by format | The holdout layout, scans and e-mails separately |
| Seconds per document, model calls, tokens | Speed and cost |

**Results, run 1** (9 December 2026): qwen2.5vl:7b in Ollama on a MacBook Air M3 with 16 GB, page images on, up to 2 revisions, the first 20 documents of the dataset (20 invoices in four layouts, all PDFs: no holdout layout, scans or e-mails yet).

| Metric | Result |
|---|---|
| Field accuracy (macro) | 99.6% |
| Invoices with every field right | 95.0% (19 of 20) |
| Line items F1 | 100% |
| Invoice vs. not-invoice | 100% |
| Invoices that passed every check | 85% (17), every one of them fully right |
| Seconds per document, p50 / p95 | 93 / 143 |

The one wrong field was on doc_0003, an invoice that prints no invoice number. The model answered "INV-1001", the example number in the prompt's own instructions. The checks caught it (not printed on the page), but the revision that left it empty was thrown away, because an empty required field and an invented value weighed the same. Two fixes followed: the prompt no longer contains an example number, and an invented value now weighs more than an honest blank, so that revision is kept. Re-running doc_0003 then showed the next failure mode: without the example, the model used the PO number as the invoice number. That value is printed on the page, so the check passed it and the invoice went through as `extracted` with a wrong field. A check now flags one value used for two fields (invoice number, PO number, tax ID, bank account), and the prompt says what an invoice number is not. On the next re-run the first read was right (no invoice number), but the agent's own feedback said "Every invoice prints one: look again", so the model filled it with the invoice date and the revision was kept. The feedback now says an empty field is a correct answer when the value isn't printed, and a date used as a document number, or any value repeated from another field, is flagged. The other two flagged invoices had real problems in the document: no invoice number at all (doc_0007), and injected text with an amount in it (doc_0017).

Speed: the Mac was swapping (llama-server used 10 GB of the 16 GB, with 4.4 GB swapped out), which accounts for much of the 93 seconds. Page images are now 1280 pixels on the long side instead of 1600 (about a third fewer image tokens).

Before that run, the harness itself was checked with a stand-in server that answers from the answer key (so its accuracy numbers mean nothing): every invoice marked `extracted` had every field right, the revision loop recovered 49 deliberately dropped subtotals without breaking a field, and each flagged invoice had a real problem in the document.

The dataset is synthetic and small. Before relying on the numbers, add your own labelled invoices in the same format (`labels.jsonl` plus the files) and measure on those.

### Real and outside data

Three more datasets, kept out of git under `data/datasets/` (their licences are unclear and they name real businesses):

| Dataset | Documents | What it tests |
|---|---|---|
| `swipe_gst` | 24 real Indian GST invoices (Kaggle), born-digital PDFs | CGST/SGST tax split, round-off lines, rupee amounts |
| `nephrocare_real` | 11 real supplier invoices to one hospital group: PDFs, scanned PDFs, phone photos | Scans (one stored sideways, one whose text layer is OCR output), photos with an EXIF rotation tag, a handwritten total, lakh grouping (1,45,970.00) |
| `kaggle_synthetic` | 50 synthetic invoice images (Kaggle "invoices_dataset_final", one per template) | 50 layouts never seen while writing the prompt; low-resolution images read by OCR |

```bash
python -m evals.prepare_kaggle_invoices ~/Downloads/invoices_dataset_final data/datasets/kaggle_synthetic
python -m evals.run --dataset data/datasets/swipe_gst --out evals/reports/swipe_gst --progress
```

An answer key may label only some fields: a field it leaves out is not scored (the Kaggle set annotates totals and dates but not tax IDs), and `"line_items": null` means the line items aren't scored. The synthetic set's own documents often don't add up (the generator ignores discounts), which also tests that the agent keeps what is printed.

First run on Colab (T4, qwen2.5vl:7b, up to 2 revisions), before the fixes listed under it:

| Dataset | Field accuracy | Every field right | Seconds per document (p50) |
|---|---|---|---|
| `swipe_gst` (24) | 77.3% | 0.0% | 32 |
| `nephrocare_real` (11) | 86.7% | 27.3% | 39 |
| `kaggle_synthetic` (50) | 88.4% | 64.0% | 37 |

What went wrong, and what changed:

* **Bank accounts (0–36% right).** The field was called `vendor_iban`, and the model took the name literally: it left Indian and US account numbers ("Account #: 1146860541") empty, and where it filled the field it often put a UPI ID, a company registration number or a GSTIN. The field is now `vendor_bank_account` (an IBAN, or a domestic account number), a value that isn't shaped like an account number is a `misused_value`, and an account number printed next to an account label but not captured is reported. Old databases and answer keys are renamed automatically.
* **GST totals (subtotal 37.5%, tax 16.7% on Swipe).** The prompt said never to calculate, but a GST invoice prints only CGST and SGST, so the model put the total in the subtotal and the discount in the tax. The tax is now defined as the sum of its parts when only parts are printed (the one sum the model may do), "Taxable Amount" is named as a subtotal label, and a line's amount is its amount before tax.
* **Currency left empty** on invoices that print only "Rs." or "Rupees", which also made dates read month-first. Currency words now count.
* **An item code taken as the invoice number** on one template invoice: a number found only on the item rows is now a `misused_value`.
* **Small images** (the 595-pixel template invoices) are enlarged before they go to the model.

Second run, with those fixes:

| Dataset | Field accuracy | Every field right | Passed every check → all right |
|---|---|---|---|
| `swipe_gst` (24) | 86.7% (was 77.3%) | 8.3% | 50% (1 of 2) |
| `nephrocare_real` (11) | 93.2% (was 86.7%) | 63.6% (was 27.3%) | 75% (3 of 4) |
| `kaggle_synthetic` (50) | 98.9% (was 88.4%) | 96.0% (was 64.0%) | 100% (9 of 9) |

Bank accounts went to 92–100% and invoice numbers to 100%. Two weaknesses were left, and the fixes after that run target them:

* **Swipe's subtotal and tax (45.8% and 12.5%).** The checks caught almost every one (95.5% of the flagged invoices really had a wrong field), but the revisions didn't fix them: told only that subtotal + tax ≠ total, the model repeated its answer. The checks now point at what is printed: the arithmetic problem names a printed subtotal and tax lines that would add up ("Taxable Amount ₹870.93 and taxes of 139.40 in all: 870.93 + 139.40 = 1010.33, the total after rounding"), a tax that is one of several tax lines is its own problem (`tax_in_parts`) with the sum spelled out, and when the line items don't add up, the problem names each row's other amount if those add up to the subtotal (the amounts before tax). The model still decides; the check only says what the page shows.
* **A revision that dropped correct values.** On the rotated Fresenius scan, a revision fixed a wrong bank account but also emptied the subtotal, tax and total, and was kept because, as a whole, it weighed less. A revision can now empty a field only if a check said that value was wrong; other dropped values are put back (the trace records which).

Also: an "Ack No." on an e-invoice was taken as a bank account, so an account number must now be printed near a bank or account label.

Third run, with those fixes:

| Dataset | Field accuracy | Every field right | Passed every check → all right | Revisions: fields fixed / broken |
|---|---|---|---|---|
| `swipe_gst` (24) | 96.2% (was 86.7%) | 62.5% (was 8.3%) | 67% (2 of 3) | 29 / 2 |
| `nephrocare_real` (11) | 96.6% (was 93.2%) | 81.8% (was 63.6%) | 100% (5 of 5) | 5 / 0 |
| `kaggle_synthetic` (50) | 99.7% (was 98.9%) | 98.0% (was 96.0%) | 100% (9 of 9) | 1 / 0 |

Pointing the feedback at printed amounts is what moved Swipe: the revisions went from fixing almost nothing to fixing 29 fields. What was left on Swipe were amounts copied from the wrong line: the tax from the "Total Discount" or "Round Off" line, and the total from an item row (which prints the line's amount with tax, 854.05) instead of the Total line (854.00, after the round-off); one revision made exactly that swap. These are now `misused_value` problems that quote the line the value came from and the lines that hold the right one ("The tax lines print 61.28 + 61.28 + 9.38 + 9.38 = 141.32"). A total that isn't printed (Kansal's, worked out as subtotal + tax) is now answered with the lines that print a total. Two Swipe taxes differ from the key by 0.01: the item rows print the tax rounded one way and the CGST/SGST lines the other, and both are printed.

Fourth run, with the wrong-line checks:

| Dataset | Field accuracy | Every field right | Passed every check → all right | Revisions: fields fixed / broken |
|---|---|---|---|---|
| `swipe_gst` (24) | 99.2% (was 96.2%) | 91.7% (was 62.5%) | 100% (6 of 6) | 36 / 1 |
| `nephrocare_real` (11) | 96.6% | 81.8% | 100% (5 of 5) | 5 / 0 |
| `kaggle_synthetic` (50) | 99.7% | 98.0% | 100% (9 of 9) | 1 / 0 |

Every invoice that passed all checks, in all three sets, had every field right (20 of 20). What is left: too many false alarms (16 of the 18 Swipe invoices flagged for review were fully right), Swipe line items (38.6% F1: the model gives each line's amount with tax, the key the amount before tax), one field on Kansal (its total in run 3: a Tally invoice whose "Total" line already includes tax) and the handwritten total on the French Biologicals scan.

Testing on real documents had already found problems the synthetic set never showed, all fixed before the first run:

* **Phone photos** carry their rotation as an EXIF tag; it is applied before OCR and before the page goes to the model.
* **Sideways and upside-down scans** are turned upright with Tesseract's orientation detection.
* **Some scanner PDFs** have a page tree pdfplumber can't follow (it sees no pages); those are opened with pdfium.
* **OCR text misreads characters**, so "is this value printed?" can't be an exact match on a scan. On scans and photos (and PDFs that are one big picture with an OCR text layer) a value also counts when it's there with a misread character or two. A value OCR can't find at all is reported as `not_found_by_ocr`, and the document is flagged, but the model and OCR disagree and neither is known to be right: for a required field it weighs the same as an empty one (so neither an invented value nor a blank can replace the first answer), and for other fields it weighs nothing (so the model is never pushed to drop a value it can see). Rounds aren't spent on problems that weigh nothing.
* **Indian invoices** print the tax as CGST + SGST (or several rates) with no single figure, group digits in lakhs (1,45,970.00), round the total (Round Off -0.36), print amounts without thousands separators (17400.00) and repeat amounts in a tax summary table. The tax counts as printed when its parts are, a printed round-off allows a difference under one rupee, an amount already captured (or zero) isn't reported as missed, and a discount line isn't reported once subtotal + tax = total.

## Configuration

Environment variables (or `.env`), all prefixed `DOCFLOW_`:

| Variable | Default | |
|---|---|---|
| `MODEL` | `qwen2.5vl:7b` | Model name on the server |
| `MODEL_BASE_URL` | `http://localhost:11434/v1` | Any OpenAI-compatible server (this is Ollama's) |
| `MODEL_API_KEY` | | Hosted APIs only |
| `MODEL_RESPONSE_FORMAT` | `json_schema` | `json_object` or `none` for servers without structured output (falls back automatically when the server says so) |
| `MODEL_TIMEOUT_S`, `MODEL_MAX_RETRIES` | `300`, `2` | Per call; retries on 408, 429, 5xx and network errors, honouring `retry-after` |
| `MODEL_MAX_OUTPUT_TOKENS`, `MODEL_MAX_INPUT_CHARS` | `4096`, `30000` | Long documents are shortened in the middle |
| `MAX_REVISIONS` | `2` | Check-and-revise rounds after the first read (`0`: read once) |
| `SEND_PAGE_IMAGES`, `MAX_PAGE_IMAGES`, `PAGE_IMAGE_DPI` | `true`, `2`, `150` | Page images for vision models |
| `PAGE_IMAGE_MAX_SIDE` | `1280` | Longest side of a page image in pixels. Fewer pixels, fewer image tokens, faster reads; `1600` for very small print |
| `DATABASE_URL`, `DATA_DIR` | `sqlite:///./data/docflow.db`, `./data` | |
| `MAX_UPLOAD_MB`, `MAX_DOCUMENTS` | `15`, `0` (no limit) | |
| `WORKERS` | `1` | Documents read at the same time; keep 1 for a laptop model |
| `DEMO` | `false` | Public demo: a banner, no deleting, `MAX_DOCUMENTS` enforced |

## Public demo on Render

`render.yaml` deploys the `Dockerfile` (API, UI, SQLite and OCR in one container) as a free Render web service: in Render, **New → Blueprint**, pick the repository, **Apply**. It redeploys on every push.

Render has no GPU and can't reach the model on your Mac, so the demo reads invoices through a hosted model with an OpenAI-compatible API. Several providers have free tiers for open models, including Qwen vision models; their models, limits and data terms change often, so check them first (fine for the demo's sample invoices, not for real ones). In the service's **Environment** tab, add `DOCFLOW_MODEL`, `DOCFLOW_MODEL_BASE_URL` and `DOCFLOW_MODEL_API_KEY` (never in `render.yaml`, which is public), then redeploy. Without them the demo shows "Can't reach the model".

On the free plan the service sleeps after about 15 minutes without visitors (the next visit takes up to a minute) and its storage is wiped on restart.

## Project layout

```
docflow/
├── ingest.py      file type, text (PDF text layer, OCR, e-mail), page images
├── model.py       the OpenAI-compatible client: prompt, schema, structured output, retries, tolerant parsing
├── checks.py      the agent's checks and its feedback to the model
├── graph.py       the LangGraph agent: read -> check -> revise -> finish
├── normalize.py   amounts, dates, currencies, bank accounts, identifiers
├── schema.py      the invoice fields and line items
├── db.py          documents, invoices, invoice_line_items
├── service.py     store a file, run the agent, write the tables; background processing
├── api.py         REST API and the web UI
└── __main__.py    command line
evals/             the labelled dataset and its generator, the eval harness, metrics, comparison
frontend/          the web UI (React, TypeScript, Vite)
tests/             102 tests, with a scripted stand-in for the model server
```

## Tests

```bash
make test     # pytest with coverage, and the UI tests
make lint
```

102 backend tests (95% line coverage) and 3 UI tests. The model is replaced by a scripted OpenAI-compatible server (`tests/fakes.py`) that answers each round of the conversation, so the whole agent runs in tests: a missed subtotal recovered on revision, an honest blank kept over an invented value, the PO number or a date refused as the invoice number, a worse revision discarded, a document that doesn't add up keeping its printed values, the round limit, a failed revision keeping the best reading, a failed first read, non-invoices, the JSON-mode fallback, retries, the API end to end, the eval harness and the command line.

## What changed in 2.0, and what's next

DocFlow 1.x was an accounts-payable system: API keys and roles, a job queue with leases and a dead-letter queue, PII tokenisation, a prompt-injection detector, a vendor master and fraud rules, approval routing, ERP export, metrics and a rule-based fallback extractor. 2.0 strips all of that to perfect one thing first: an agent that reads any invoice accurately into tables. The 1.x code is in the git history (tag the last 1.x commit before building on it).

Next, once the accuracy numbers are good: security (authentication, PII handling before hosted models, prompt-injection defences, upload hardening), then validation against your own records (vendor master, purchase orders, duplicates).
