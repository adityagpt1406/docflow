"""What an invoice reading is: header fields plus line items, with the text as printed and a normalised value."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

FIELD_DESCRIPTIONS: dict[str, str] = {
    "vendor_name": "Legal name of the seller on this document",
    "vendor_vat_id": "Seller's VAT ID or other tax ID",
    "vendor_bank_account": ("Seller's bank account for payment: the IBAN, or the account number where IBANs aren't "
                            "used. Never a UPI ID, a bank code (IFSC, SWIFT, sort code) or a tax or company number"),
    "invoice_number": "The seller's own reference number for this invoice",
    "invoice_date": "Date of the invoice",
    "due_date": "Payment due date, only if a date is printed (never calculate it from payment terms)",
    "po_number": "Buyer's purchase-order reference, if printed",
    "currency": ("ISO 4217 code (such as EUR, USD, GBP or INR) of the currency the amounts are in, shown by a code, a "
                 "symbol or a word anywhere on the document: ₹, Rs. or Rupees is INR"),
    "subtotal": ("Amount before tax (for example Subtotal, Net Total, Net Amount, Taxable Amount or Total excl. "
                 "VAT)"),
    "tax_amount": ("Total tax amount (VAT, GST or sales tax). When the tax is printed only in parts (CGST and SGST, "
                   "or several rates), it is the sum of the parts"),
    "total": "Total amount due, including tax",
}
FIELD_NAMES: tuple[str, ...] = tuple(FIELD_DESCRIPTIONS)
AMOUNT_FIELDS = frozenset({"subtotal", "tax_amount", "total"})
DATE_FIELDS = frozenset({"invoice_date", "due_date"})
REQUIRED_FIELDS: tuple[str, ...] = ("vendor_name", "invoice_number", "invoice_date", "currency", "total")
DOC_TYPES: tuple[str, ...] = ("invoice", "credit_note", "receipt", "purchase_order", "quote", "statement",
                              "contract", "letter", "other")


class Span(BaseModel):
    start: int
    end: int


class FieldValue(BaseModel):
    raw: str | None = None  # as the model wrote it (as printed on the page)
    value: str | None = None  # normalised: Decimal string, ISO date, ISO currency, compact identifier
    confidence: float = 0.0  # the model's own estimate, 0 to 1
    evidence: Span | None = None  # where the value was found in the document text


class LineItem(BaseModel):
    description: str = ""
    quantity: str | None = None
    unit_price: str | None = None
    amount: str | None = None
    raw_amount: str | None = None
    evidence: Span | None = None


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.calls += other.calls


class Reading(BaseModel):
    """One reading of a document by the model."""
    document_type: str | None = None
    fields: dict[str, FieldValue] = Field(default_factory=lambda: {n: FieldValue() for n in FIELD_NAMES})
    line_items: list[LineItem] = Field(default_factory=list)
    suspicious_instructions: bool = False  # the model saw text trying to instruct it (kept for later security work)
    warnings: list[str] = Field(default_factory=list)

    def field(self, name: str) -> FieldValue:
        return self.fields.setdefault(name, FieldValue())

    def values(self) -> dict[str, str | None]:
        return {n: self.field(n).value for n in FIELD_NAMES}

    def as_record(self) -> dict[str, Any]:
        return {"document_type": self.document_type, "fields": self.values(),
                "line_items": [li.model_dump(include={"description", "quantity", "unit_price", "amount"})
                               for li in self.line_items]}
