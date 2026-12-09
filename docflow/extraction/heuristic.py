"""Deterministic, offline, rule-based invoice extractor: the fallback, not the product.

DocFlow reads invoices with an AI agent (``docflow.extraction.agent``). Label rules like the ones here only
cover layouts someone wrote a rule for, so this extractor has three narrow jobs:
* fallback when every model provider is down: the pipeline keeps flowing, and each result is marked
  ``degraded`` so it always goes to a person,
* reproducible baseline for CI evals (no API keys, no network, no flakiness),
* optional independent cross-check of model output (``DOCFLOW_CROSS_CHECK_WITH_HEURISTIC``, off by default,
  because a rule-based reader that misses unfamiliar layouts would mostly penalise correct model readings).

Approach: find label occurrences ("Invoice No", "Rechnungsnummer", "Total Due" ...) across the
whole text, resolve overlaps longest-first (so "Due Date" never matches the generic "date"),
then read a typed value to the right of the label, or in the row below for column layouts.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from docflow.classify import classify
from docflow.extraction.base import (
    ExtractionInput,
    ExtractionResult,
    FieldValue,
    LineItem,
    Span,
)
from docflow.guardrails.pii import find_ibans
from docflow.normalize import find_amounts, find_date, parse_amount

IGNORE = "_ignore"

# (label, confidence). Longer labels win overlaps; generic labels carry lower confidence.
LABELS: dict[str, list[tuple[str, float]]] = {
    "invoice_number": [
        ("invoice number", 0.93), ("invoice no", 0.93), ("invoice #", 0.93), ("invoice nr", 0.93),
        ("invoice id", 0.92), ("inv no", 0.9), ("inv #", 0.9), ("inv. no", 0.9), ("inv#", 0.9),
        ("rechnungsnummer", 0.93), ("rechnungs-nr", 0.93), ("rechnung nr", 0.92), ("belegnummer", 0.85),
        ("invoice", 0.75),
    ],
    "invoice_date": [
        ("invoice date", 0.93), ("date of issue", 0.92), ("issue date", 0.92), ("issued on", 0.9),
        ("date issued", 0.9), ("rechnungsdatum", 0.93), ("datum", 0.84), ("date", 0.84),
    ],
    "due_date": [
        ("due date", 0.93), ("payment due", 0.92), ("due by", 0.9), ("pay by", 0.88), ("fällig am", 0.93),
        ("faellig am", 0.93),
        ("fälligkeitsdatum", 0.93), ("zahlbar bis", 0.92), ("due", 0.8),
    ],
    "po_number": [
        ("po number", 0.93), ("po no", 0.92), ("po #", 0.92), ("p.o. number", 0.93), ("p.o. no", 0.92),
        ("purchase order", 0.9), ("your order no", 0.88), ("your order", 0.85), ("customer po", 0.9),
        ("bestellnummer", 0.93), ("ihre bestellung", 0.85),
    ],
    "subtotal": [
        ("subtotal", 0.93), ("sub-total", 0.93), ("sub total", 0.93), ("net amount", 0.9), ("net total", 0.9),
        ("total net", 0.9), ("total excl. vat", 0.92), ("total excl vat", 0.92), ("total before tax", 0.92),
        ("zwischensumme", 0.93), ("nettobetrag", 0.93), ("summe netto", 0.92), ("netto", 0.8),
    ],
    "tax_amount": [
        ("total tax", 0.92), ("tax total", 0.92), ("total vat", 0.92), ("sales tax", 0.92),
        ("vat amount", 0.93), ("tax amount", 0.93), ("umsatzsteuer", 0.9), ("mwst", 0.88), ("ust", 0.85),
        ("vat", 0.85), ("tax", 0.85), ("gst", 0.85),
    ],
    "total": [
        ("total due", 0.95), ("amount due", 0.95), ("balance due", 0.95), ("grand total", 0.95),
        ("total amount", 0.93), ("invoice total", 0.93), ("total incl. vat", 0.93), ("total payable", 0.93),
        ("amount payable", 0.93), ("gesamtbetrag", 0.95), ("rechnungsbetrag", 0.95), ("zu zahlen", 0.9),
        ("gesamt", 0.85), ("total", 0.82),
    ],
    "vendor_vat_id": [
        ("vat id", 0.93), ("vat no", 0.93), ("vat number", 0.93), ("vat reg no", 0.93), ("vat reg. no", 0.93),
        ("vat registration no", 0.93), ("vat registration number", 0.93), ("vat reg", 0.9), ("vat-id", 0.93),
        ("tax id", 0.9), ("ust-idnr", 0.93), ("ust-id", 0.93), ("ust.-idnr", 0.93), ("ust-id-nr", 0.93),
    ],
    "vendor_iban": [("iban", 0.95)],
    # Labels that must *not* be read as one of the fields above.
    IGNORE: [
        ("delivery date", 0), ("order date", 0), ("service date", 0), ("ship date", 0), ("lieferdatum", 0),
        ("leistungsdatum", 0), ("invoice to", 0), ("order no", 0), ("order number", 0), ("sales order", 0),
        ("customer no", 0), ("customer number", 0), ("kundennummer", 0), ("account no", 0), ("unit price", 0),
        ("tax invoice", 0), ("vat rate", 0), ("tax rate", 0), ("payment terms", 0),
    ],
}
VENDOR_LABELS = ("from", "vendor", "supplier", "seller", "issued by", "bill from", "lieferant",
                 "rechnungssteller", "verkäufer")
TITLE_WORDS = {"invoice", "tax invoice", "rechnung", "facture", "commercial invoice"}
NEXT_LINE_MIN_WEIGHT = 0.85

_FOLD = str.maketrans("äöüÄÖÜéèêëáàâíìîóòôúùûçñß", "aouAOUeeeeaaaiiiooouuucns")


def fold(text: str) -> str:
    """Lower-case and strip diacritics without changing string length (OCR often drops umlauts)."""
    return text.translate(_FOLD).lower()


_LABEL_RES: dict[str, re.Pattern[str]] = {}
for _labels in LABELS.values():
    for _label, _ in _labels:
        body = r"\s+".join(re.escape(part) for part in fold(_label).split())
        tail = r"(?![a-zäöüß])" if _label[-1].isalnum() else ""
        _LABEL_RES[_label] = re.compile(rf"(?<![a-z0-9äöüß]){body}{tail}")

CURRENCY_CODE_RE = re.compile(r"\b(USD|EUR|GBP|CAD|CHF|AUD|INR|JPY)\b")
SEPARATORS = " \t:#.-–—|()"
STRIP_CURRENCY_RE = re.compile(r"(US\$|CA\$|AU\$|C\$|A\$|[$€£₹¥]|\b(?:USD|EUR|GBP|CAD|CHF|AUD|INR|JPY)\b)")
LINE_RES = (
    re.compile(r"^(?P<desc>.*?[A-Za-zÄÖÜäöüß].*?)\s+(?P<qty>\d+(?:[.,]\d+)?)\s+(?:x\s+)?"
               r"(?P<unit>-?\d[\d.,']*)\s+(?P<amount>-?\d[\d.,']*)$"),
    re.compile(r"^(?P<qty>\d+(?:[.,]\d+)?)\s*x?\s+(?P<desc>.*?[A-Za-zÄÖÜäöüß].*?)\s+"
               r"(?P<unit>-?\d[\d.,']*)\s+(?P<amount>-?\d[\d.,']*)$"),
)
ITEM_HEADER = (
    ("description", "item", "service", "beschreibung", "artikel", "leistung", "bezeichnung", "product", "details"),
    ("qty", "quantity", "menge", "anzahl", "units", "hours", "hrs", "stk"),
    ("amount", "total", "betrag", "summe", "gesamt", "price", "preis"),
)
ITEM_STOP_RE = re.compile(
    r"^\s*(sub-?\s?total|total|tax|vat|sales tax|net|zwischensumme|summe|gesamt|mwst|ust|nettobetrag|"
    r"amount due|balance|grand total|discount|shipping)\b",
    re.IGNORECASE,
)


NON_AMOUNT_WORD_RE = re.compile(r"(registration|reg\b|number|no\b|id\b|code|reference|ref\b|rate)",
                                re.IGNORECASE)


def _part_of_identifier(text: str, start: int, end: int) -> bool:
    """'94-3170528' or 'AB-12.50' style tokens are identifiers glued with hyphens, not amounts."""
    before = text[max(0, start - 2):start]
    after = text[end:end + 2]
    return bool(re.match(r"[A-Za-z0-9]-$", before) or re.match(r"^-[A-Za-z0-9]", after))


@dataclass
class _Occ:
    start: int
    end: int
    field: str
    label: str
    weight: float


@dataclass
class _Cand:
    raw: str
    start: int
    end: int
    weight: float
    label: str
    norm: str


def label_occurrences(text: str) -> list[_Occ]:
    low = fold(text)
    found: list[_Occ] = []
    for field_name, labels in LABELS.items():
        for label, weight in labels:
            for m in _LABEL_RES[label].finditer(low):
                found.append(_Occ(m.start(), m.end(), field_name, label, weight))
    found.sort(key=lambda o: (-(o.end - o.start), o.start))
    taken: list[_Occ] = []
    for occ in found:
        if all(occ.end <= t.start or occ.start >= t.end for t in taken):
            taken.append(occ)
    taken.sort(key=lambda o: o.start)
    return taken


def _in_prose(before: str) -> bool:
    """A real field label starts a line or follows a separator; 'change the IBAN to' is prose."""
    stripped = before.rstrip()
    return bool(stripped) and bool(re.search(r"\b(the|a|an|to|our|your|this|new|of|for|and|please)$", stripped,
                                             re.IGNORECASE))


def _find_id(region: str, offset: int) -> tuple[str, int, int] | None:
    for m in re.finditer(r"\S+", region):
        token = m.group(0)
        stripped = token.strip(",;:)(").lstrip("#")
        if not stripped or not any(ch.isdigit() for ch in stripped) or len(stripped) < 2:
            if any(ch.isalpha() for ch in stripped) and len(stripped) > 1:
                continue  # leftover label words like "No." or "Number"
            continue
        if find_date(stripped) and find_date(stripped)[2] - find_date(stripped)[1] == len(stripped):
            return None  # a date sitting where an identifier should be
        start = offset + m.start() + token.index(stripped)
        return stripped, start, start + len(stripped)
    return None


def _find_vat(region: str, offset: int) -> tuple[str, int, int] | None:
    m = re.search(r"\b([A-Z]{2}[ ]?[0-9A-Z][0-9A-Z ]{6,14}[0-9A-Z]|\d{2}-\d{7})\b", region)
    if m and sum(ch.isdigit() for ch in m.group(1)) >= 6:
        return m.group(1).strip(), offset + m.start(1), offset + m.end(1)
    return None


def _value_in(field_name: str, region: str, offset: int) -> _Cand | None:
    lead = len(region) - len(region.lstrip(SEPARATORS))
    body, base = region[lead:], offset + lead
    if not body.strip():
        return None
    if field_name in ("invoice_number", "po_number"):
        hit = _find_id(body, base)
        return _Cand(hit[0], hit[1], hit[2], 0, "", hit[0].upper()) if hit else None
    if field_name in ("invoice_date", "due_date"):
        found = find_date(body)
        if found:
            parsed, s, e = found
            return _Cand(body[s:e], base + s, base + e, 0, "", str(parsed.value))
        return None
    if field_name in ("subtotal", "tax_amount", "total"):
        if NON_AMOUNT_WORD_RE.match(body):
            return None  # "Tax registration: ...", "Tax number ..." are identifiers, not money
        amounts = [a for a in find_amounts(body) if not _part_of_identifier(body, a[2], a[3])]
        if amounts:
            value, raw, s, e = amounts[-1]  # right-most amount: totals are right-aligned
            raw_start = body.index(raw, s) if raw in body[s:] else s
            return _Cand(raw, base + raw_start, base + raw_start + len(raw), 0, "", str(value))
        return None
    if field_name == "vendor_vat_id":
        hit = _find_vat(body, base)
        return _Cand(hit[0], hit[1], hit[2], 0, "", hit[0].replace(" ", "")) if hit else None
    if field_name == "vendor_iban":
        ibans = find_ibans(body)
        if ibans:
            f = ibans[0]
            return _Cand(f.value, base + f.start, base + f.end, 0, "", f.value.replace(" ", ""))
    return None


class HeuristicExtractor:
    name = "heuristic"
    remote = False
    fallback_only = False

    def extract(self, inp: ExtractionInput) -> ExtractionResult:
        text = inp.text
        result = ExtractionResult.empty(self.name)
        candidates = self._labelled_candidates(text)
        for field_name, cands in candidates.items():
            if field_name == IGNORE:
                continue
            self._choose(result, field_name, cands)
        for field_name, (start, end) in self._dangling.items():
            if field_name not in candidates or not candidates[field_name]:
                result.fields[field_name] = FieldValue(value=None, confidence=0.0, source=self.name,
                                                       evidence=Span(start=start, end=end),
                                                       reasons=["label_found_value_missing"])
        self._currency(result, text)
        self._vendor(result, text, inp.known_vendors)
        if result.field("vendor_iban").value is None:
            ibans = find_ibans(text)
            if ibans:
                f = ibans[0]
                result.fields["vendor_iban"] = FieldValue(
                    value=f.value.replace(" ", ""), raw=f.value, confidence=0.8,
                    evidence=Span(start=f.start, end=f.end), reasons=["unlabelled_iban"], source=self.name)
        result.line_items = self._line_items(text)
        result.document_type = classify(text)[0] if text.strip() else "other"
        return result

    # -- candidates --------------------------------------------------------------------
    def _labelled_candidates(self, text: str) -> dict[str, list[_Cand]]:
        occs = label_occurrences(text)
        lines: list[tuple[int, int]] = []
        pos = 0
        for line in text.split("\n"):
            lines.append((pos, pos + len(line)))
            pos += len(line) + 1
        by_line: dict[int, list[_Occ]] = defaultdict(list)
        li = 0
        for occ in occs:
            while not (lines[li][0] <= occ.start <= lines[li][1]):
                li += 1
            by_line[li].append(occ)

        out: dict[str, list[_Cand]] = defaultdict(list)
        self._dangling: dict[str, tuple[int, int]] = {}
        for line_idx, line_occs in sorted(by_line.items()):
            line_start, line_end = lines[line_idx]
            pending: list[_Occ] = []
            for i, occ in enumerate(line_occs):
                region_end = line_occs[i + 1].start if i + 1 < len(line_occs) else line_end
                region = text[occ.end:region_end]
                prose = _in_prose(text[line_start:occ.start])
                cand = _value_in(occ.field, region, occ.end) if occ.field != IGNORE else None
                if cand:
                    cand.weight, cand.label = occ.weight, occ.label
                    if prose:
                        cand.weight, cand.label = round(occ.weight * 0.7, 4), occ.label + " (in prose)"
                    out[occ.field].append(cand)
                elif occ.field != IGNORE and not prose and occ.weight >= NEXT_LINE_MIN_WEIGHT:
                    pending.append(occ)
                    if occ.weight >= 0.9 and region.lstrip(" \t").startswith(":"):
                        self._dangling[occ.field] = (occ.start, occ.end)  # "Due date:" with no readable value
                elif occ.field == IGNORE:
                    pending.append(occ)  # keeps column positions aligned in header rows
            if any(o.field != IGNORE for o in pending) and line_idx + 1 < len(lines):
                nstart, nend = lines[line_idx + 1]
                if any(nstart <= o.start <= nend for o in occs):
                    continue  # next line is another label row, not a value row
                cursor = nstart
                for occ in pending:
                    if occ.field == IGNORE:
                        skip = re.match(r"\s*\S+", text[cursor:nend])
                        cursor = cursor + skip.end() if skip else cursor
                        continue
                    cand = _value_in(occ.field, text[cursor:nend], cursor)
                    if cand:
                        cand.weight, cand.label = occ.weight - 0.04, occ.label
                        out[occ.field].append(cand)
                        self._dangling.pop(occ.field, None)
                        cursor = cand.end
        return out

    def _choose(self, result: ExtractionResult, field_name: str, cands: list[_Cand]) -> None:
        cands = sorted(cands, key=lambda c: -c.weight)
        best = cands[0]
        distinct = {c.norm for c in cands}
        fv = FieldValue(raw=best.raw, value=best.raw, confidence=best.weight,
                        evidence=Span(start=best.start, end=best.end), source=self.name)
        fv.reasons.append(f"label:{best.label}")
        if field_name == "tax_amount" and len(distinct) > 1 and not best.label.startswith(("total", "tax total")):
            per_value = {c.norm: c for c in cands if c.weight >= best.weight - 0.1}
            if len(per_value) > 1:
                total = sum(parse_amount(c.raw) or 0 for c in per_value.values())
                fv.value, fv.raw = str(total), None
                fv.confidence = 0.75
                fv.reasons.append("summed_multiple_tax_lines")
                result.fields[field_name] = fv
                return
        if len(distinct) == 1:
            fv.confidence = round(min(fv.confidence + 0.08, 0.96), 4)
            fv.reasons.append("single_consistent_candidate")
        else:
            rivals = [c for c in cands if c.norm != best.norm and c.weight >= best.weight - 0.1]
            if rivals:
                fv.penalize(0.75, "conflicting_candidates")
        result.fields[field_name] = fv

    # -- currency / vendor -------------------------------------------------------------
    def _currency(self, result: ExtractionResult, text: str) -> None:
        codes = [(m.group(1), m.start(), m.end()) for m in CURRENCY_CODE_RE.finditer(text)]
        if codes:
            counts: dict[str, int] = defaultdict(int)
            for code, _, _ in codes:
                counts[code] += 1
            code = max(counts, key=lambda k: counts[k])
            first = next(c for c in codes if c[0] == code)
            conf = 0.95 if len(counts) == 1 else 0.7
            result.fields["currency"] = FieldValue(value=code, raw=code, confidence=conf,
                                                   evidence=Span(start=first[1], end=first[2]), source=self.name,
                                                   reasons=["iso_code"] if len(counts) == 1 else ["mixed_codes"])
            return
        for symbol, code, conf in (("€", "EUR", 0.92), ("£", "GBP", 0.92), ("₹", "INR", 0.92), ("CA$", "CAD", 0.9),
                                   ("C$", "CAD", 0.88), ("A$", "AUD", 0.88), ("US$", "USD", 0.92), ("$", "USD", 0.75)):
            idx = text.find(symbol)
            if idx >= 0:
                reasons = ["currency_symbol"] + (["dollar_symbol_assumed_usd"] if symbol == "$" else [])
                result.fields["currency"] = FieldValue(value=code, raw=symbol, confidence=conf, source=self.name,
                                                       evidence=Span(start=idx, end=idx + len(symbol)),
                                                       reasons=reasons)
                return

    def _vendor(self, result: ExtractionResult, text: str, known: list[str]) -> None:
        low = text.lower()
        best: tuple[int, int, str] | None = None
        for name in sorted(known, key=len, reverse=True):
            m = re.search(rf"(?<![a-z0-9@./]){re.escape(name.lower())}(?![a-z0-9]|\.[a-z]|@)", low)
            if m and (best is None or m.start() < best[0]):
                best = (m.start(), m.end(), name)
        if best:
            raw = text[best[0]:best[1]]
            result.fields["vendor_name"] = FieldValue(value=raw, raw=raw, confidence=0.92, source=self.name,
                                                      evidence=Span(start=best[0], end=best[1]),
                                                      reasons=["matched_known_vendor_name"])
            return
        pos = 0
        for line in text.split("\n"):
            m = re.match(rf"\s*({'|'.join(VENDOR_LABELS)})\s*[:\-]\s*(.+)", line, re.IGNORECASE)
            if m and re.search(r"[A-Za-z]{2}", m.group(2)):
                value = m.group(2).strip()
                start = pos + m.start(2)
                result.fields["vendor_name"] = FieldValue(value=value, raw=value, confidence=0.8, source=self.name,
                                                          evidence=Span(start=start, end=start + len(value)),
                                                          reasons=["vendor_label"])
                return
            pos += len(line) + 1
        pos = 0
        for line in text.split("\n")[:6]:
            stripped = line.strip()
            low_line = stripped.lower()
            digits = sum(ch.isdigit() for ch in stripped)
            if (stripped and low_line not in TITLE_WORDS and not label_occurrences(stripped)
                    and "@" not in stripped and digits <= len(stripped) * 0.2 and re.search(r"[A-Za-z]{3}", stripped)):
                start = pos + line.index(stripped)
                result.fields["vendor_name"] = FieldValue(value=stripped, raw=stripped, confidence=0.55,
                                                          source=self.name, reasons=["first_line_guess"],
                                                          evidence=Span(start=start, end=start + len(stripped)))
                return
            pos += len(line) + 1

    # -- line items --------------------------------------------------------------------
    def _line_items(self, text: str) -> list[LineItem]:
        items: list[LineItem] = []
        lines = text.split("\n")
        offsets, pos = [], 0
        for line in lines:
            offsets.append(pos)
            pos += len(line) + 1
        header = None
        for i, line in enumerate(lines):
            low = line.lower()
            if all(any(re.search(rf"\b{w}\b", low) for w in group) for group in ITEM_HEADER):
                header = i
                break
        if header is None:
            return items
        misses = 0
        for i in range(header + 1, len(lines)):
            line = lines[i]
            if ITEM_STOP_RE.match(line) or misses >= 2:
                break
            cleaned = re.sub(r"\s+", " ", STRIP_CURRENCY_RE.sub(" ", line)).strip()
            match = next((m for m in (r.match(cleaned) for r in LINE_RES) if m), None)
            if not match:
                misses += 1 if items else 0
                continue
            misses = 0
            qty = parse_amount(match.group("qty"))
            unit = parse_amount(match.group("unit"))
            amount = parse_amount(match.group("amount"))
            if amount is None:
                continue
            consistent = qty is not None and unit is not None and abs(qty * unit - amount) <= 0.02
            raw_amount = match.group("amount")
            idx = line.rfind(raw_amount)
            evidence = Span(start=offsets[i] + idx, end=offsets[i] + idx + len(raw_amount)) if idx >= 0 else None
            items.append(LineItem(
                description=match.group("desc").strip(" -|"),
                quantity=str(qty) if qty is not None else None,
                unit_price=str(unit) if unit is not None else None,
                amount=str(amount), raw_amount=raw_amount,
                confidence=0.9 if consistent else 0.6, evidence=evidence,
            ))
        return items
