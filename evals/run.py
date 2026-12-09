"""Measure how well the agent reads invoices, on a labelled dataset.

    python -m evals.run                         # the configured model (.env), all 136 documents
    python -m evals.run --limit 20 --progress   # a quick look
    python -m evals.run --revisions 0           # the model's first read only: what does the agent add?
    python -m evals.run --ids doc_0003 doc_0017 # just these documents
    python -m evals.run --out evals/reports/qwen2.5vl-7b

Each document goes through the real pipeline (file -> text/OCR + page images -> LangGraph agent -> tables) and
the result is compared with the answer key. The report (report.json, report.md, predictions.jsonl) has field
accuracy, line items, classification, what the agent's revisions fixed and broke, accuracy by layout (the
"freeform" layout is the holdout: wording the prompt was never written against) and by format, and speed.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from docflow.config import Settings
from docflow.db import Document
from docflow.normalize import normalize_reading
from docflow.schema import FieldValue, Reading
from docflow.service import DocFlow
from evals import metrics as m

DATASET = Path("evals/datasets/invoices_v1")


def first_reading(doc: Document) -> dict[str, Any]:
    read = next((s for s in doc.steps or [] if s.get("step") == "read"), None)
    if not read or not read.get("fields"):
        return {}
    reading = Reading(fields={n: FieldValue(raw=v, value=v) for n, v in read["fields"].items()})
    normalize_reading(reading)
    return reading.values()


def record(label: dict[str, Any], doc: Document) -> m.Record:
    inv = doc.invoice
    predicted: dict[str, Any] = {}
    items: list[dict[str, Any]] = []
    if inv is not None:
        for name in m.FIELD_NAMES:
            value = getattr(inv, name)
            predicted[name] = value.isoformat() if hasattr(value, "isoformat") else (str(value) if value is not None
                                                                                     else None)
        items = [{"description": li.description, "amount": str(li.amount) if li.amount is not None else None}
                 for li in inv.line_items]
    revisions = [s for s in doc.steps or [] if s.get("step") == "revise"]
    return m.Record(
        id=label["id"], template=label.get("template", ""), format=label.get("format", ""), tags=label.get("tags", []),
        expected_type=label["doc_type"], predicted_type=doc.document_type, status=doc.status,
        expected_fields=label.get("fields"), predicted_fields=predicted, expected_items=label.get("line_items", []),
        predicted_items=items, seconds=doc.seconds or 0.0, model_calls=doc.model_calls, tokens_in=doc.tokens_in,
        tokens_out=doc.tokens_out, revisions=len(revisions),
        revisions_kept=sum(s.get("outcome") == "kept" for s in revisions), first_fields=first_reading(doc),
        error=doc.error)


def _upgrade(label: dict[str, Any]) -> dict[str, Any]:
    """Answer keys written before vendor_iban was renamed vendor_bank_account."""
    fields = label.get("fields")
    if isinstance(fields, dict) and "vendor_iban" in fields and "vendor_bank_account" not in fields:
        fields["vendor_bank_account"] = fields.pop("vendor_iban")
    return label


def run(dataset: Path, limit: int | None, revisions: int | None, progress: bool,
        settings: Settings | None = None, model: Any = None,
        ids: list[str] | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    labels = [_upgrade(json.loads(line)) for line in (dataset / "labels.jsonl").read_text().splitlines()
              if line.strip()]
    if ids:
        labels = [label for label in labels if label["id"] in set(ids)]
    labels = labels[:limit] if limit else labels
    tmp = Path(tempfile.mkdtemp(prefix="docflow-eval-"))
    overrides: dict[str, Any] = {"database_url": f"sqlite:///{tmp}/eval.db", "data_dir": tmp}
    if revisions is not None:
        overrides["max_revisions"] = revisions
    settings = (settings or Settings()).model_copy(update=overrides)
    flow = DocFlow(settings, model(settings) if callable(model) else model)
    records, predictions = [], []
    started = time.monotonic()
    for i, label in enumerate(labels, 1):
        path = dataset / "docs" / label["file"]
        doc = flow.process_file(path.read_bytes(), path.name)
        rec = record(label, doc)
        records.append(rec)
        predictions.append({"id": rec.id, "status": rec.status, "type": rec.predicted_type,
                            "fields": rec.predicted_fields, "first_reading": rec.first_fields,
                            "expected": rec.expected_fields, "line_items": rec.predicted_items,
                            "revisions": rec.revisions, "seconds": rec.seconds, "error": rec.error})
        if progress and (i % 5 == 0 or i == len(labels)):
            print(f"  {i}/{len(labels)} documents, {time.monotonic() - started:.0f} s", file=sys.stderr, flush=True)
    out = m.report(records)
    out["meta"] = {"model": settings.model, "base_url": settings.model_base_url,
                   "max_revisions": settings.max_revisions,
                   "page_images": settings.send_page_images, "documents": len(records), "dataset": str(dataset),
                   "wall_seconds": round(time.monotonic() - started, 1),
                   "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    return out, predictions


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def markdown(r: dict[str, Any]) -> str:
    meta, f, li, a, perf = r["meta"], r["fields"], r["line_items"], r["agent"], r["performance"]
    lines = [f"# DocFlow eval: {meta['model']}", "",
             f"{meta['documents']} documents, up to {meta['max_revisions']} revisions, page images "
             f"{'on' if meta['page_images'] else 'off'}, {meta['generated_at']}.", "",
             "Statuses: " + ", ".join(f"{k} {v}" for k, v in r.get("statuses", {}).items()) + ".", "",
             "| Metric | Result |", "|---|---|",
             f"| Field accuracy (macro, {f['documents']} invoices) | {pct(f['macro'])} |",
             f"| Invoices with every field right | {pct(f['all_fields_right'])} |",
             f"| Line items F1 (precision / recall) | {pct(li['f1'])} ({pct(li['precision'])} / {pct(li['recall'])}) |",
             f"| Invoice vs. not-invoice accuracy | {pct(r['classification']['accuracy'])} |",
             f"| Invoices that passed every check | {pct(a['passed_all_checks'])} |",
             f"| ...of which every field is right | {pct(a['precision_when_checks_pass'])} |",
             f"| Flagged for a check that really had a wrong field | {pct(a['flagged_and_actually_wrong'])} |",
             f"| Documents the agent revised (revisions kept / run) | {a['documents_revised']} "
             f"({a['revisions_kept']} / {a['revisions']}) |",
             f"| Fields the agent's revisions fixed / broke | {a['fields_fixed']} / {a['fields_broken']} |",
             f"| Seconds per document, p50 / p95 | {perf['seconds_p50']} / {perf['seconds_p95']} |",
             f"| Model calls per document | {perf['model_calls_per_document']} |",
             f"| Failed documents | {len(perf['failed'])} |", "",
             "## Per field", "", "| Field | Accuracy |", "|---|---|"]
    lines += [f"| {n} | {pct(v)} |" for n, v in f["per_field"].items()]
    for title, key in (("By layout (freeform is the holdout layout)", "by_template"), ("By format", "by_format")):
        lines += ["", f"## {title}", "", "| | Documents | Field accuracy | Every field right |", "|---|---|---|---|"]
        lines += [f"| {k} | {v['documents']} | {pct(v['macro'])} | {pct(v['all_fields_right'])} |"
                  for k, v in r[key].items()]
    if a["passed_checks_but_wrong"]:
        lines += ["", "## Passed every check but has a wrong field", "", ", ".join(a["passed_checks_but_wrong"])]
    if perf["failed"]:
        lines += ["", "## Failed", "", *[f"- {x}" for x in perf["failed"]]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--revisions", type=int, help="override DOCFLOW_MAX_REVISIONS")
    parser.add_argument("--ids", nargs="+", help="only these documents, e.g. --ids doc_0003 doc_0017")
    parser.add_argument("--out", type=Path, default=Path("evals/reports/latest"))
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()
    out, predictions = run(args.dataset, args.limit, args.revisions, args.progress, ids=args.ids)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(out, indent=2))
    (args.out / "report.md").write_text(markdown(out))
    (args.out / "predictions.jsonl").write_text("\n".join(json.dumps(p, default=str) for p in predictions) + "\n")
    print(markdown(out))
    print(f"Written to {args.out}/", file=sys.stderr)


if __name__ == "__main__":
    main()
