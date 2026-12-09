"""Command line.

    python -m docflow serve                       # API + web UI on http://localhost:8000
    python -m docflow process invoices/ a.pdf     # read files or folders into the database, print a summary
    python -m docflow check-model                 # is the model server up, and can it read an invoice?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docflow.config import get_settings

SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".txt", ".eml"}


def _files(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        out += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUFFIXES) if p.is_dir() else [p]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docflow")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the API and web UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    proc = sub.add_parser("process", help="read invoice files or folders into the database")
    proc.add_argument("paths", nargs="+")
    proc.add_argument("--json", action="store_true", help="print each result as JSON")
    sub.add_parser("check-model", help="check the model server with a small invoice")
    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "serve":
        import uvicorn

        from docflow.api import create_app

        uvicorn.run(create_app(settings), host=args.host, port=args.port)
        return 0

    from docflow.api import detail
    from docflow.service import DocFlow

    flow = DocFlow(settings)
    if args.command == "check-model":
        sample = (b"ACME Supplies Ltd\nINVOICE\nInvoice No: A-17\nDate: 2026-01-15\n"
                  b"Widget 2 5.00 10.00\nTotal 10.00 GBP\n")
        print(f"Model {settings.model} at {settings.model_base_url} ...", flush=True)
        doc = detail(flow.process_file(sample, "check.txt"))
        if doc["status"] == "failed":
            print(f"FAILED: {doc['error']}")
            return 1
        fields = doc["fields"] or {}
        number = fields.get("invoice_number", {}).get("value")
        print(f"{doc['status']} in {doc['seconds']} s: invoice {number}, "
              f"total {fields.get('total', {}).get('value')} {fields.get('currency', {}).get('value')}")
        return 0

    files = _files(args.paths)
    print(f"Reading {len(files)} files with {settings.model} ...", file=sys.stderr)
    failed = 0
    for f in files:
        doc = detail(flow.process_file(f.read_bytes(), f.name))
        failed += doc["status"] == "failed"
        if args.json:
            print(json.dumps(doc | {"text": None}, default=str))
        else:
            print(f"{doc['status']:<16} {f.name:<28} {doc['vendor_name'] or '-':<34} "
                  f"{doc['invoice_number'] or '-':<14} "
                  f"{doc['total'] or '-':>10} {doc['currency'] or '':<3} {doc['seconds'] or 0:>6.1f}s"
                  + (f"  {doc['error']}" if doc["error"] else ""))
    print(f"Database: {settings.database_url}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
