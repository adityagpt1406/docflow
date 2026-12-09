"""Build an eval dataset from the Kaggle "invoices_dataset_final" set (10,000 synthetic invoice images in 50
templates, with the printed text of each labelled region).

The annotations hold a region's text with its label ("TOTAL : 734.33 EUR", "INVOICE ID INV16291505"), so the
answer key is the value with the label stripped off. Only what the annotations cover is scored:
* vendor_name, subtotal, tax_amount, total, due_date and po_number are labelled only when the template annotates
  them (a missing key means "not scored", not "not printed");
* invoice_number is labelled null when a template annotates no number region: those templates print none, which
  tests that the agent leaves it empty instead of inventing one;
* the tax is labelled only when a single tax figure is annotated (not when several GST rates are listed);
* line items are not annotated, so they are not scored.

    python -m evals.prepare_kaggle_invoices ~/Downloads/invoices_dataset_final data/datasets/kaggle_synthetic \\
        --per-template 1 --instance 0
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

AMOUNT_RE = re.compile(r"(\d[\d,]*\.\d{2})")
CURRENCIES = {"$": "USD", "USD": "USD", "EUR": "EUR", "€": "EUR", "GBP": "GBP", "£": "GBP", "INR": "INR", "₹": "INR"}
NUMBER_LABEL_RE = re.compile(r"^\s*(?:invoice\s*(?:#|id|number|no\.?)|inv\s*#)\s*[:#]?\s*", re.IGNORECASE)
DATE_RE = re.compile(r"(\d{1,2})-([A-Za-z]{3})-(\d{4})")
TAX_KEY_RE = re.compile(r"^(TAX|GST\(\d+%\))$")


def _text(ann: dict[str, Any], key: str) -> str | None:
    region = ann.get(key)
    if isinstance(region, dict) and isinstance(region.get("text"), str):
        return " ".join(region["text"].split())
    return None


def _amount(text: str | None) -> str | None:
    found = AMOUNT_RE.findall(text or "")
    return found[-1].replace(",", "") if found else None


def _currency(text: str | None) -> str | None:
    for token in reversed((text or "").replace(":", " ").split()):
        if token in CURRENCIES:
            return CURRENCIES[token]
    return None


def _date(text: str | None) -> str | None:
    m = DATE_RE.search(text or "")
    return datetime.strptime("-".join(m.groups()), "%d-%b-%Y").date().isoformat() if m else None


def _account(text: str | None) -> str | None:
    m = re.search(r"Account\s+Number\s+([A-Z0-9]+)", text or "", re.IGNORECASE)
    return m.group(1) if m else None


def label(ann: dict[str, Any]) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    number = _text(ann, "NUMBER")
    fields["invoice_number"] = (NUMBER_LABEL_RE.sub("", number).strip() or None) if number else None
    if (date := _date(_text(ann, "DATE"))) is not None:
        fields["invoice_date"] = date
    if (due := _date(_text(ann, "DUE_DATE"))) is not None:
        fields["due_date"] = due
    if (po := _text(ann, "PO_NUMBER")) is not None:
        fields["po_number"] = po.split(":", 1)[-1].strip() or None
    if (seller := _text(ann, "SELLER_NAME")) is not None:
        fields["vendor_name"] = seller
    if (account := _account(_text(ann, "PAYMENT_DETAILS"))) is not None:
        fields["vendor_bank_account"] = account
    total_text = _text(ann, "TOTAL")
    if (total := _amount(total_text)) is not None:
        fields["total"] = total
    sub_text = _text(ann, "SUB_TOTAL")
    if (subtotal := _amount(sub_text)) is not None:
        fields["subtotal"] = subtotal
    taxes = [k for k in ann if TAX_KEY_RE.match(k)]
    if len(taxes) == 1 and (tax := _amount(_text(ann, taxes[0]).split(":")[-1])) is not None:
        fields["tax_amount"] = tax
    currency = _currency(total_text) or _currency(sub_text)
    if currency:
        fields["currency"] = currency
    return fields


def build(source: Path, out: Path, per_template: int, instance: int) -> int:
    docs = out / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    rows = []
    for template in range(1, 51):
        for k in range(per_template):
            name = f"Template{template}_Instance{instance + k}"
            ann_path = source / "Annotations" / "Original_Format" / f"{name}.json"
            image = source / "images" / f"{name}.jpg"
            if not ann_path.exists() or not image.exists():
                continue
            shutil.copyfile(image, docs / image.name)
            rows.append({"id": name, "file": image.name, "doc_type": "invoice", "tags": ["synthetic"],
                         "template": f"template{template}", "format": "image",
                         "fields": label(json.loads(ann_path.read_text())), "line_items": None})
    (out / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-template", type=int, default=1)
    parser.add_argument("--instance", type=int, default=0, help="first instance number to take from each template")
    args = parser.parse_args()
    print(f"{build(args.source.expanduser(), args.out, args.per_template, args.instance)} documents -> {args.out}")


if __name__ == "__main__":
    main()
