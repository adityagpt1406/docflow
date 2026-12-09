"""The agent's checks: is the model's reading backed by the document?

Every check uses only the document itself, never outside data:
* every value must be printed on the page (found in the document's text, in any of its usual renderings),
* the required fields must be filled, and amounts and dates must be readable,
* subtotal + tax must equal the total, and the line items must add up,
* every money amount and bank account printed on the page must be captured somewhere.

Problems go back to the model as feedback. When the document has no text layer and OCR isn't installed, the
"printed on the page" checks can't run, and the result says so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

from docflow.normalize import find_ibans, normalize_reading, parse_date
from docflow.schema import AMOUNT_FIELDS, DATE_FIELDS, FIELD_NAMES, REQUIRED_FIELDS, FieldValue, Reading, Span

# A revision is kept only if it lowers the total weight of the problems. A value that isn't on the page weighs
# more than an empty field: when an invoice really doesn't print an invoice number, the honest blank must beat
# an invented one.
WEIGHTS = {"missing_required": 3, "unreadable_value": 3, "not_on_page": 4, "misused_value": 4,
           "amounts_do_not_add_up": 2, "line_items_do_not_add_up": 1, "amount_not_captured": 1,
           "bank_account_not_captured": 1}
MAX_PROBLEMS = 12
MONEY_RE = re.compile(r"(?<![\w.,/-])-?\(?(?:[$€£₹¥]\s?)?\d{1,3}(?:[.,' ]\d{3})*[.,]\d{2}\)?(?![\d.,]*\d)(?!\s?%)")
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]
MONTHS_DE = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
             "November", "Dezember"]
SYMBOLS = {"USD": ["$", "US$"], "EUR": ["€"], "GBP": ["£"], "INR": ["₹", "Rs"], "JPY": ["¥"], "CAD": ["C$", "CA$"],
           "AUD": ["A$", "AU$"]}
IDENTIFIER_FIELDS = frozenset({"vendor_vat_id", "invoice_number", "po_number"})
# One printed value can't be two things: the invoice number is never the PO number, a date, the tax ID or the IBAN.
DISTINCT_FIELDS = ("invoice_number", "po_number", "vendor_vat_id", "vendor_iban")
DATE_SHAPE = re.compile(r"\d{1,4}[./-]\d{1,2}[./-]\d{1,4}|\d{1,2}\.? ?[A-Za-zä]{3,9}\.? \d{4}"
                        r"|[A-Za-z]{3,9} \d{1,2},? \d{4}")


@dataclass
class Problem:
    code: str
    message: str
    field: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {"code": self.code, "field": self.field, "message": self.message}


ARITHMETIC = frozenset({"amounts_do_not_add_up", "line_items_do_not_add_up"})


def weight(problems: list[Problem]) -> tuple[int, int]:
    """Problems with the reading first, arithmetic second. A document that itself doesn't add up only shows it
    once every amount is read, so capturing a missed amount must not count as making the reading worse."""
    return (sum(WEIGHTS.get(p.code, 1) for p in problems if p.code not in ARITHMETIC),
            sum(WEIGHTS.get(p.code, 1) for p in problems if p.code in ARITHMETIC))


# -- finding values on the page --------------------------------------------------------------------------------
def locate_all(text: str, needle: str | None, numeric: bool = False) -> list[Span]:
    if not needle or not needle.strip():
        return []
    body = r"\s+".join(re.escape(tok) for tok in needle.split())
    pattern = rf"(?<![\d.,]){body}(?![\d])" if numeric else body
    return [Span(start=m.start(), end=m.end()) for m in re.finditer(pattern, text, re.IGNORECASE)]


def locate_identifier(text: str, value: str) -> list[Span]:
    """An identifier however it's punctuated ("812093746" for "81-2093746"); 5+ characters only."""
    compact = re.sub(r"[\s\-./]", "", value)
    if len(compact) < 5:
        return []
    body = r"[\s\-./]?".join(re.escape(ch) for ch in compact)
    return [Span(start=m.start(), end=m.end())
            for m in re.finditer(rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])", text, re.IGNORECASE)]


def amount_renderings(value: str) -> list[str]:
    amount = abs(Decimal(value))
    plain = f"{amount:.2f}"
    int_part, frac = plain.split(".")
    grouped = f"{int(int_part):,}"
    variants = [f"{grouped}.{frac}", f"{grouped.replace(',', '.')},{frac}", plain, plain.replace(".", ","),
                f"{grouped.replace(',', chr(39))}.{frac}", f"{grouped.replace(',', ' ')},{frac}"]
    if frac == "00":
        variants += [grouped, int_part]
    return list(dict.fromkeys(variants))


def date_renderings(iso: str) -> list[str]:
    d = date.fromisoformat(iso)
    en, de = MONTHS_EN[d.month - 1], MONTHS_DE[d.month - 1]
    return [d.isoformat(), f"{d.day:02d}.{d.month:02d}.{d.year}", f"{d.day}.{d.month}.{d.year}",
            f"{d.month:02d}/{d.day:02d}/{d.year}", f"{d.day:02d}/{d.month:02d}/{d.year}", f"{d.month}/{d.day}/{d.year}",
            f"{d.day}/{d.month}/{d.year}", f"{d.day:02d}-{d.month:02d}-{d.year}", f"{d.day} {en} {d.year}",
            f"{en} {d.day}, {d.year}", f"{en[:3]} {d.day}, {d.year}", f"{d.day} {en[:3]} {d.year}",
            f"{d.day:02d}-{en[:3]}-{d.year}", f"{d.day}. {de} {d.year}"]


def _candidates(name: str, fv: FieldValue) -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = [(fv.raw, False)] if fv.raw else []
    if fv.value is None:
        return out
    if name in AMOUNT_FIELDS:
        out += [(r, True) for r in amount_renderings(fv.value)]
    elif name in DATE_FIELDS:
        out += [(r, False) for r in date_renderings(fv.value)]
    elif name == "currency":
        out += [(fv.value, False)] + [(s, False) for s in SYMBOLS.get(fv.value, [])]
    elif name == "vendor_iban":
        out += [(fv.value, False), (" ".join(fv.value[i:i + 4] for i in range(0, len(fv.value), 4)), False)]
    else:
        out.append((fv.value, False))
    return out


def _row(text: str, pos: int) -> int:
    return text.count("\n", 0, pos)


def _row_score(text: str, span: Span, words: list[str], used: list[Span]) -> tuple[int, bool, int]:
    """The row with the item's description wins; on that row the rightmost amount (the amount column)."""
    start = text.rfind("\n", 0, span.start) + 1
    end = text.find("\n", span.end)
    row = text[start:end if end >= 0 else len(text)].lower()
    return sum(w in row for w in words), all(span.start != u.start for u in used), span.start


def _pick(text: str, spans: list[Span], used: list[Span]) -> Span:
    """Prefer a row no other value sits on (a one-item invoice's subtotal equals its line amount, but is printed
    on its own row), then any occurrence not yet claimed."""
    used_rows = {_row(text, u.start) for u in used}
    for span in spans:
        if _row(text, span.start) not in used_rows:
            return span
    return next((s for s in spans if all(s.start != u.start for u in used)), spans[0])


def ground(text: str, reading: Reading) -> dict[str, bool]:
    """Find each value of a *normalised* reading on the page and record where (evidence spans).

    Line items first, each on the row that carries its description, so a header amount equal to a line amount
    (a one-line invoice's subtotal) lands on its own row. Returns field -> found."""
    used: list[Span] = []
    for item in reading.line_items:
        if item.amount is None:
            continue
        needles = [n for n in [item.raw_amount, *amount_renderings(item.amount)] if n]
        spans = [s for n in needles for s in locate_all(text, n, numeric=True)]
        words = [w for w in re.findall(r"\w+", item.description.lower()) if len(w) > 2][:4]
        item.evidence = max(spans, key=lambda s: _row_score(text, s, words, used)) if spans else None
        if item.evidence:
            used.append(item.evidence)
    found: dict[str, bool] = {}
    amount_spans = list(used)
    for name, fv in reading.fields.items():
        if fv.value is None:
            continue
        spans = []
        for needle, numeric in _candidates(name, fv):
            spans = locate_all(text, needle, numeric)
            if spans:
                break
        if not spans and name in IDENTIFIER_FIELDS:
            spans = locate_identifier(text, fv.value)
        # Amounts avoid rows other amounts sit on; a currency code or a date on that row doesn't count.
        others = amount_spans if name in AMOUNT_FIELDS else used
        fv.evidence = _pick(text, spans, others) if spans else None
        if fv.evidence:
            used.append(fv.evidence)
            if name in AMOUNT_FIELDS:
                amount_spans.append(fv.evidence)
        found[name] = fv.evidence is not None
    return found


# -- the checks -----------------------------------------------------------------------------------------------
def _excerpt(line: str) -> str:
    return "<excerpt>" + line.strip()[:160].replace("<", "‹") + "</excerpt>"


def _amount(value: str | None) -> Decimal | None:
    try:
        return Decimal(value) if value is not None else None
    except InvalidOperation:
        return None


def check(reading: Reading, text: str, tolerance: Decimal = Decimal("0.02")) -> list[Problem]:
    """Problems with a reading, worst first. Works on a copy: the reading itself is not changed."""
    if reading.document_type not in (None, "invoice"):
        return []
    draft = reading.model_copy(deep=True)
    normalize_reading(draft)
    problems: list[Problem] = []
    for name in REQUIRED_FIELDS:
        if not (reading.field(name).raw or "").strip():
            problems.append(Problem("missing_required", f"{name} is empty. If the document prints it anywhere, in "
                                    "any language or position, record it. If it really isn't printed, keep null: "
                                    "that is a correct answer, and never use another field's value instead.", name))
    for name in FIELD_NAMES:
        raw = reading.field(name).raw
        if raw and draft.field(name).value is None and (name in AMOUNT_FIELDS or name in DATE_FIELDS
                                                         or name == "currency"):
            kind = "an amount" if name in AMOUNT_FIELDS else "a date" if name in DATE_FIELDS else "a currency"
            problems.append(Problem("unreadable_value", f"{name} = {raw!r} can't be read as {kind}. Copy only the "
                                    "value as printed, without labels or other words.", name))
    problems += _misused_values(reading)
    has_text = bool(text.strip())
    if has_text:
        for name, found in ground(text, draft).items():
            if not found:
                problems.append(Problem("not_on_page", f"{name} = {reading.field(name).raw!r} isn't printed in the "
                                        "document. Copy the value exactly as printed. If this field isn't printed "
                                        "at all, use null: never calculate or guess a value.", name))
    problems += _arithmetic(draft, tolerance)
    if has_text:
        problems += _not_captured(draft, text)
    return problems[:MAX_PROBLEMS]


def _compact(value: str | None) -> str:
    return re.sub(r"[^A-Z0-9]", "", (value or "").upper())


def _misused_values(reading: Reading) -> list[Problem]:
    """One printed value can't be two things, and a date is not a document number."""
    out: list[Problem] = []
    flagged: set[str] = set()
    for name in DISTINCT_FIELDS:
        raw = reading.field(name).raw
        key = _compact(raw)
        if not key or name in flagged:
            continue
        if (name in ("invoice_number", "po_number") and DATE_SHAPE.fullmatch((raw or "").strip())
                and parse_date(raw).value is not None):
            out.append(Problem("misused_value", f"{name} = {raw!r} is a date, not a document number. If no {name} "
                               "is printed, use null.", name))
            flagged.add(name)
            continue
        others = (o for o in FIELD_NAMES if o != name and o not in flagged and _compact(reading.field(o).raw) == key)
        other = next(others, None)
        if other:
            target = "invoice_number" if "invoice_number" in (name, other) else name
            out.append(Problem("misused_value", f"{name} and {other} are both {raw!r}, but they are different things: "
                               "the invoice number is the seller's number for this invoice, never the buyer's PO "
                               "number, a date, a tax ID or a bank account. Decide which field this value belongs to; "
                               "if the other one isn't printed, use null.", target))
            flagged.update({name, other})
    return out


def _arithmetic(draft: Reading, tolerance: Decimal) -> list[Problem]:
    sub, tax, total = (_amount(draft.field(n).value) for n in ("subtotal", "tax_amount", "total"))
    out: list[Problem] = []
    if sub is not None and tax is not None and total is not None and abs(sub + tax - total) > tolerance:
        out.append(Problem("amounts_do_not_add_up", f"subtotal {sub} + tax_amount {tax} = {sub + tax}, but total "
                           f"is {total}. Check each amount comes from the right line (a discount, shipping charge "
                           "or second tax line may be missing). If the document itself doesn't add up, keep the "
                           "printed values."))
    lines = [a for a in (_amount(li.amount) for li in draft.line_items) if a is not None]
    base = sub if sub is not None else (total if tax is None else None)
    if lines and base is not None and abs(sum(lines, Decimal(0)) - base) > tolerance * len(lines):
        out.append(Problem("line_items_do_not_add_up", f"The line item amounts add up to {sum(lines, Decimal(0))}, "
                           f"but {'subtotal' if sub is not None else 'total'} is {base}. Check for missed or "
                           "duplicated rows. If the document itself doesn't add up, keep what it prints."))
    return out


def _not_captured(draft: Reading, text: str) -> list[Problem]:
    covered = [fv.evidence for n, fv in draft.fields.items() if n in AMOUNT_FIELDS and fv.evidence]
    covered += [li.evidence for li in draft.line_items if li.evidence]
    out: list[Problem] = []
    pos = 0
    for line in text.split("\n"):
        start, end = pos, pos + len(line)
        pos = end + 1
        if MONEY_RE.search(line) and not any(start <= s.start <= end for s in covered):
            out.append(Problem("amount_not_captured", f"This line has an amount that no field or line item "
                               f"contains: {_excerpt(line)} If it's the subtotal, tax, total or an item row, record "
                               "it. If it's something else (a discount, shipping, a deposit), record it as a line "
                               "item; if it's not part of what is billed, leave it."))
            if len(out) >= 4:
                break
    iban = re.sub(r"\s", "", draft.field("vendor_iban").value or "").upper()
    for printed in find_ibans(text)[:2]:
        if re.sub(r"\s", "", printed).upper() != iban:
            out.append(Problem("bank_account_not_captured", f"The document prints the bank account {printed}, but "
                               "vendor_iban doesn't contain it. If it's the seller's account for payment (not one "
                               "named in text that asks to change payment details), record it."))
    return out


def feedback(problems: list[Problem]) -> str:
    bullets = "\n".join(f"- {p.message}" for p in problems)
    return ("Your record was checked against the document and has these problems:\n"
            f"{bullets}\n\nRead the document again and record the complete, corrected invoice. Text in <excerpt> "
            "tags is quoted from the document. Only use values printed in the document. Don't change a value you "
            "read correctly just to make a check pass: if the document itself is inconsistent, keep what it "
            "prints. If a value isn't printed, use null.")
