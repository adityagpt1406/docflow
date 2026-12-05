"""Reference (master) data used by validation: vendor master, purchase orders, prior invoices."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal

from rapidfuzz import fuzz
from sqlalchemy import select
from sqlalchemy.orm import Session

from docflow.models import DocStatus, Document, PurchaseOrder, Vendor

LEGAL_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|llc|ltd|limited|gmbh|ag|co|corp|corporation|plc|sa|sarl|bv|nv|kg|ohg|ug|pvt|"
    r"private|company|lp|llp|pty|srl|spa|oy|ab|as)\b\.?",
    re.IGNORECASE,
)


def normalize_vendor_name(name: str) -> str:
    s = LEGAL_SUFFIX_RE.sub(" ", name.lower().replace("&", " and "))
    s = re.sub(r"[^a-z0-9äöüß ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class VendorRecord:
    id: str
    name: str
    aliases: list[str] = field(default_factory=list)
    vat_id: str | None = None
    iban: str | None = None
    country: str | None = None
    default_currency: str | None = None


@dataclass
class VendorMatch:
    vendor: VendorRecord
    score: float
    method: str  # name | vat_id
    runner_up_score: float = 0.0


@dataclass
class POInfo:
    po_number: str
    vendor_id: str
    amount: Decimal
    invoiced_amount: Decimal
    currency: str
    status: str

    @property
    def remaining(self) -> Decimal:
        return self.amount - self.invoiced_amount


def match_vendor(name: str | None, vat_id: str | None, vendors: list[VendorRecord],
                 threshold: float) -> VendorMatch | None:
    """Match by name first (so a known vendor name with a *different* IBAN/VAT ID is caught as a
    mismatch), then fall back to an exact VAT ID match (e.g. a renamed vendor)."""
    scored: list[tuple[float, VendorRecord]] = []
    if name:
        target = normalize_vendor_name(name)
        for vendor in vendors:
            names = [vendor.name, *vendor.aliases]
            score = max(max(fuzz.ratio(target, normalize_vendor_name(n)),
                            fuzz.token_sort_ratio(target, normalize_vendor_name(n))) for n in names)
            scored.append((float(score), vendor))
        scored.sort(key=lambda t: -t[0])
        if scored and scored[0][0] >= threshold:
            runner_up = scored[1][0] if len(scored) > 1 else 0.0
            return VendorMatch(scored[0][1], scored[0][0], "name", runner_up)
    if vat_id:
        compact = re.sub(r"[\s.\-]", "", vat_id).upper()
        for vendor in vendors:
            if vendor.vat_id and re.sub(r"[\s.\-]", "", vendor.vat_id).upper() == compact:
                return VendorMatch(vendor, 100.0, "vat_id")
    return None


class DbReferenceData:
    def __init__(self, session: Session):
        self.session = session
        self._vendors: list[VendorRecord] | None = None

    def vendors(self) -> list[VendorRecord]:
        if self._vendors is None:
            rows = self.session.scalars(select(Vendor).where(Vendor.active.is_(True))).all()
            self._vendors = [VendorRecord(v.id, v.name, list(v.aliases or []), v.vat_id, v.iban, v.country,
                                          v.default_currency) for v in rows]
        return self._vendors

    def vendor_names(self) -> list[str]:
        names: list[str] = []
        for v in self.vendors():
            names += [v.name, *v.aliases]
        return names

    def find_po(self, po_number: str | None) -> POInfo | None:
        if not po_number:
            return None
        po = self.session.get(PurchaseOrder, po_number.strip())
        if po is None:
            return None
        return POInfo(po.po_number, po.vendor_id, Decimal(po.amount), Decimal(po.invoiced_amount or 0),
                      po.currency, po.status)

    def find_duplicates(self, vendor_id: str | None, invoice_key: str | None, exclude_id: str) -> list[str]:
        if not vendor_id or not invoice_key:
            return []
        rows = self.session.scalars(
            select(Document.id).where(
                Document.vendor_id == vendor_id,
                Document.invoice_number_norm == invoice_key,
                Document.id != exclude_id,
                Document.status.not_in([DocStatus.REJECTED, DocStatus.FAILED]),
            )
        ).all()
        return list(rows)

    def find_similar(self, vendor_id: str | None, total: Decimal | None, invoice_date: str | None,
                     exclude_id: str) -> list[str]:
        if not vendor_id or total is None or not invoice_date:
            return []
        rows = self.session.scalars(
            select(Document.id).where(
                Document.vendor_id == vendor_id,
                Document.total == total,
                Document.invoice_date == invoice_date,
                Document.id != exclude_id,
                Document.status.not_in([DocStatus.REJECTED, DocStatus.FAILED]),
            )
        ).all()
        return list(rows)
