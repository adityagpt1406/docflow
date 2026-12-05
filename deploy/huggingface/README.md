---
title: DocFlow
emoji: 🧾
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
short_description: Invoice processing with guardrails and evals
---

# DocFlow

DocFlow reads supplier invoices (PDFs, scans and e-mails), extracts the fields an accounts-payable team needs, checks them against business rules and a vendor master, and decides whether each invoice is safe to pay without a person. Everything else goes to a review queue, with the reason highlighted on the page.

**Try it:** open the app above and choose **Try the demo**. Sixty sample invoices load when the demo starts. They include planted problems: changed bank details, duplicates, a prompt injection hidden in white text, totals that don't add up, and an invoice over the approval limit. Open the review queue to see how each one was caught, or upload one of your own sample invoices.

This demo:

- uses only synthetic invoices from fictional vendors, read by the offline extractor without an AI model;
- is shared: other visitors see what you upload, so please don't upload real invoices;
- resets when the Space restarts or wakes from sleep.

What's inside: OCR, a cost-aware chain of LLM providers with circuit breakers, PII redaction before any model call, prompt-injection detection, grounding and completeness checks, 25 validation rules, a durable job queue with a dead-letter queue, signed and idempotent ERP exports, an audit trail, and an eval harness with release gates. The full documentation, with measured results from a free open-source model, is in [PROJECT_README.md](PROJECT_README.md){source_link}.
