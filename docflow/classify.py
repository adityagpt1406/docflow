"""Document-type classification (invoice vs. everything else) with transparent keyword scoring.

Swap in an LLM or a fine-tuned classifier by keeping the same signature; the eval harness
measures classification accuracy either way.
"""

from __future__ import annotations

import re

_INVOICE_TERMS = {
    "invoice": 3, "tax invoice": 2, "rechnung": 3, "facture": 3, "amount due": 2, "total due": 2,
    "balance due": 2, "bill to": 1, "due date": 1, "subtotal": 1, "unit price": 1, "qty": 1,
    "rechnungsnummer": 2, "gesamtbetrag": 2, "zwischensumme": 1, "iban": 1, "vat": 1, "mwst": 1,
    "inv #": 3, "inv no": 3, "inv.": 2, "net total": 1, "tax id": 1, "net 30": 1, "amount payable": 2,
    "total payable": 2,
}
_OTHER_TERMS = {
    "receipt": ("receipt", 3), "thank you for your purchase": ("receipt", 2),
    "purchase order": ("purchase_order", 1), "this agreement": ("contract", 3), "whereas": ("contract", 3),
    "hereinafter": ("contract", 3), "terms and conditions": ("contract", 1), "quotation": ("quote", 3),
    "quote valid": ("quote", 2), "credit note": ("credit_note", 4), "gutschrift": ("credit_note", 4),
    "statement of account": ("statement", 4), "dear ": ("letter", 1), "sincerely": ("letter", 2),
    "kind regards": ("letter", 1),
}


def _count(term: str, text: str) -> int:
    return len(re.findall(rf"(?<![a-z]){re.escape(term)}(?![a-z])", text))


def classify(text: str) -> tuple[str, float]:
    low = text.lower()
    invoice_score = sum(weight * min(_count(term, low), 2) for term, weight in _INVOICE_TERMS.items())
    other: dict[str, int] = {}
    for term, (label, weight) in _OTHER_TERMS.items():
        hits = _count(term.strip(), low)
        if hits:
            other[label] = other.get(label, 0) + weight * min(hits, 2)
    best_other, best_other_score = max(other.items(), key=lambda kv: kv[1], default=("other", 0))
    if best_other in {"credit_note", "statement"} and best_other_score >= 4:
        return best_other, 0.9
    if invoice_score >= 5 and invoice_score > best_other_score * 1.5:
        return "invoice", round(min(0.99, 0.6 + invoice_score / 40), 3)
    if best_other_score >= 3:
        return best_other, round(min(0.95, 0.5 + best_other_score / 20), 3)
    return "other", 0.5
