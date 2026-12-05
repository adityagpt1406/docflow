"""Sample data: the vendor master, purchase orders and labelled sample invoices from the eval dataset.

Used by `python -m docflow.cli demo` (load and process synchronously) and by a public demo deployment,
which seeds an empty database in the background at startup (the embedded worker then reads the invoices).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select

from docflow.models import Document, PurchaseOrder, Vendor
from docflow.services import ingest_bytes

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

    from docflow.container import Components

log = logging.getLogger(__name__)


def seed_reference(session: Session, reference: dict[str, Any]) -> tuple[int, int]:
    vendors = pos = 0
    for v in reference.get("vendors", []):
        if session.get(Vendor, v["id"]) is None:
            session.add(Vendor(id=v["id"], name=v["name"], aliases=v.get("aliases", []), vat_id=v.get("vat_id"),
                               iban=v.get("iban"), country=v.get("country"), default_currency=v.get("currency")))
            vendors += 1
    session.flush()
    for p in reference.get("purchase_orders", []):
        if session.get(PurchaseOrder, p["po_number"]) is None:
            session.add(PurchaseOrder(po_number=p["po_number"], vendor_id=p["vendor_id"], amount=Decimal(p["amount"]),
                                      currency=p["currency"], status=p.get("status", "open")))
            pos += 1
    return vendors, pos


def load_samples(components: Components, dataset: Path, limit: int, actor: str = "demo",
                 after_each: Callable[[], Any] | None = None) -> int:
    """Seed reference data and queue the first `limit` sample documents. Re-running is harmless."""
    dataset = Path(dataset)
    with components.db.session() as session:
        seed_reference(session, json.loads((dataset / "reference.json").read_text()))
    labels = [json.loads(line) for line in (dataset / "labels.jsonl").read_text().splitlines() if line.strip()]
    for label in labels[:limit]:
        data = (dataset / "docs" / label["file"]).read_bytes()
        with components.db.session() as session:
            ingest_bytes(session, components.storage, components.queue, components.settings, data, label["file"], actor)
        if after_each is not None:
            after_each()
    return min(limit, len(labels))


def seed_demo_if_empty(components: Components) -> int:
    """Startup seeding for a public demo. Skips a database that already has documents."""
    settings = components.settings
    if settings.demo_seed_documents <= 0:
        return 0
    try:
        with components.db.session() as session:
            if session.scalar(select(func.count(Document.id))):
                return 0
        loaded = load_samples(components, settings.demo_dataset, settings.demo_seed_documents)
        log.info("demo data loaded", extra={"documents": loaded})
        return loaded
    except Exception:  # noqa: BLE001 - a demo with no sample data must still start
        log.exception("could not load demo data")
        return 0
