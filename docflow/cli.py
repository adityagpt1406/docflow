"""Admin CLI: `python -m docflow.cli <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from docflow.config import get_settings
from docflow.container import build_components
from docflow.demo import load_samples, seed_reference
from docflow.observability import configure_logging


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="docflow")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-db", help="create tables (dev only; use alembic in production)")
    seed = sub.add_parser("seed", help="load vendor master and purchase orders from JSON")
    seed.add_argument("path", type=Path, nargs="?", default=Path("evals/datasets/invoices_v1/reference.json"))
    demo = sub.add_parser("demo", help="seed reference data and process sample invoices so the UI has data")
    demo.add_argument("--dataset", type=Path, default=Path("evals/datasets/invoices_v1"))
    demo.add_argument("--limit", type=int, default=60)
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.log_level, json_logs=False)
    components = build_components(settings)
    components.db.create_all()
    if args.command == "seed":
        reference = json.loads(args.path.read_text())
        with components.db.session() as session:
            v, p = seed_reference(session, reference)
        print(f"Seeded {v} vendors and {p} purchase orders from {args.path}")
    elif args.command == "demo":
        from docflow.worker import Worker

        worker = Worker(components, "demo")
        loaded = load_samples(components, args.dataset, args.limit, after_each=worker.drain)
        print(f"Processed {loaded} sample documents. Start the API and open the UI.")
    else:
        print("Database ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
