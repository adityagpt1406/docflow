"""The agent's checks: is the model's reading backed by the document?

Every check uses only the document itself, never outside data:
* every value must be printed on the page (found in the document's text, in any of its usual renderings),
* the required fields must be filled, and amounts and dates must be readable,
* subtotal + tax must equal the total, and the line items must add up,
* every money amount and bank account printed on the page must be captured somewhere.

Problems go back to the model as feedback. When the document has no text layer and OCR isn't installed, the
"printed on the page" checks can't run, and the result says so.

On scans and photos the text comes from OCR, which misreads characters. There a value also counts as printed
when it appears with a misread character or two, and a value OCR can't find at all is reported
(``not_found_by_ocr``) without pushing the model to drop it (see ``_weight``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from itertools import combinations, product

from docflow.normalize import find_ibans, looks_like_bank_account, normalize_reading, parse_amount, parse_date
from docflow.schema import AMOUNT_FIELDS, DATE_FIELDS, FIELD_NAMES, REQUIRED_FIELDS, FieldValue, Reading, Span

# A revision is kept only if it lowers the total weight of the problems. A value that isn't on the page weighs
# more than an empty field: when an invoice really doesn't print an invoice number, the honest blank must beat
# an invented one.
WEIGHTS = {"missing_required": 3, "unreadable_value": 3, "not_on_page": 4, "misused_value": 4, "not_found_by_ocr": 0,
           "tax_in_parts": 2,
           "amounts_do_not_add_up": 2, "line_items_do_not_add_up": 1, "amount_not_captured": 1,
           "bank_account_not_captured": 1}
MAX_PROBLEMS = 12
# Thousands in groups of three (1,234,567.00, 1.234.567,00), Indian lakh/crore grouping (12,34,567.00) or none.
MONEY_RE = re.compile(r"(?<![\w.,/-])-?\(?(?:[$€£₹¥]\s?)?"
                      r"(?:\d{1,3}(?:(?:,\d{2})+,\d{3}|(?:[.,' ]\d{3})*)|\d{4,9})[.,]\d{2}"
                      r"\)?(?![\d.,]*\d)(?!\s?%)(?!\s?\([+-]?\d+(?:\.\d+)?\s?%\))")  # not a rate, nor "616.07 (-20%)"
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]
MONTHS_DE = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
             "November", "Dezember"]
SYMBOLS = {"USD": ["$", "US$"], "EUR": ["€"], "GBP": ["£"], "INR": ["₹", "Rs"], "JPY": ["¥"], "CAD": ["C$", "CA$"],
           "AUD": ["A$", "AU$"]}
IDENTIFIER_FIELDS = frozenset({"vendor_vat_id", "invoice_number", "po_number", "vendor_bank_account"})
# One printed value can't be two things: the invoice number is never the PO number, a date, the tax ID or the bank
# account.
DISTINCT_FIELDS = ("invoice_number", "po_number", "vendor_vat_id", "vendor_bank_account")
DATE_SHAPE = re.compile(r"\d{1,4}[./-]\d{1,2}[./-]\d{1,4}|\d{1,2}[.\- ]{0,2}[A-Za-zä]{3,9}\.?[\- ]\d{2,4}"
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
    return (sum(_weight(p) for p in problems if p.code not in ARITHMETIC),
            sum(_weight(p) for p in problems if p.code in ARITHMETIC))


def _weight(p: Problem) -> int:
    """On a scan the text comes from OCR, which misreads characters, so a value it can't find (even approximately)
    may still be printed: the model and OCR disagree, and neither is known to be right. For a required field that
    weighs the same as leaving it empty, so neither an invented value nor a blank can replace the first answer
    unless OCR confirms it. For other fields it weighs nothing: a value the model can see is never dropped to
    please OCR, and a missed amount can be added even when OCR can't confirm it."""
    if p.code == "not_found_by_ocr":
        return WEIGHTS["missing_required"] if p.field in REQUIRED_FIELDS else 0
    return WEIGHTS.get(p.code, 1)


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


# Characters OCR confuses; both sides are mapped before comparing.
OCR_CONFUSABLE = str.maketrans({"O": "0", "Q": "0", "I": "1", "L": "1", "|": "1", "!": "1", "S": "5", "B": "8",
                                "Z": "2"})


def _ocr_key(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper().translate(OCR_CONFUSABLE))


def _distance(a: str, b: str, limit: int) -> int:
    """Levenshtein distance, giving up (limit + 1) once it must exceed ``limit``."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > limit:
            return limit + 1
        prev = cur
    return prev[-1]


def locate_approx(text: str, value: str, max_edits: int) -> list[Span]:
    """Where an OCR'd text shows ``value`` with at most ``max_edits`` misread characters (spaces, punctuation and
    the usual O/0, l/1, S/5 confusions are ignored). Looks at runs of up to three words."""
    key = _ocr_key(value)
    if len(key) < 5:
        return []
    words = [(m.start(), m.end(), _ocr_key(m.group())) for m in re.finditer(r"\S+", text)]
    out = []
    for i in range(len(words)):
        joined = ""
        for j in range(i, min(i + 3, len(words))):
            joined += words[j][2]
            if len(joined) > len(key) + max_edits:
                break
            if joined and _distance(key, joined, max_edits) <= max_edits:
                out.append(Span(start=words[i][0], end=words[j][1]))
                break
    return out


def _approx_candidates(name: str, fv: FieldValue) -> list[tuple[str, int]]:
    """What to look for approximately, and how many misread characters to allow."""
    if fv.value is None or name in DATE_FIELDS or name == "currency":
        return []
    if name in AMOUNT_FIELDS:  # digits only: one misread digit, and only for amounts of five digits or more
        digits = f"{abs(Decimal(fv.value)):.2f}".replace(".", "")
        return [(digits, 1), (digits[:-2], 1)] if digits.endswith("00") else [(digits, 1)]
    allowed = 1 if len(_ocr_key(fv.value)) < 10 else 2
    return [(fv.value, allowed)]


SUMMARY_LINE_RE = re.compile(r"\b(?:sub[\s_-]?total|total|net|taxable|gross|amount\s+due|balance)", re.IGNORECASE)
TOTAL_LINE_RE = re.compile(r"\b(?:grand\s+)?total\b|amount\s+(?:due|payable)|balance\s+due", re.IGNORECASE)
SUBTOTAL_LINE_RE = re.compile(r"\b(?:sub[\s_-]?total|net\s+(?:total|amount)|taxable)", re.IGNORECASE)
DISCOUNT_RE = re.compile(r"\b(?:discount|rabatt|remise|descuento|you saved)\b", re.IGNORECASE)
ACCOUNT_CONTEXT_RE = re.compile(r"\b(?:bank|account|acct|a/c|iban|konto|kto|compte|cuenta|conto|rekening|remit|"
                                r"payment details|bankverbindung|sort code|routing)", re.IGNORECASE)
ROUND_OFF_RE = re.compile(r"\bround(?:ed|ing)?[\s-]*off\b|\brounding\b", re.IGNORECASE)
def _misread(printed: Decimal, value: Decimal) -> bool:
    """OCR shows ``value`` as ``printed`` with one digit misread (amounts of five digits or more)."""
    a, b = f"{abs(printed):.2f}".replace(".", ""), f"{abs(value):.2f}".replace(".", "")
    return a == b or (len(b) >= 5 and _distance(a, b, 1) <= 1)


TAX_LINE_RE = re.compile(r"\b(?:c\s?gst|s\s?gst|i\s?gst|ut\s?gst|gst|vat|tax|mwst|tva|iva)\b", re.IGNORECASE)


def _tax_parts(text: str, value: str) -> list[Span]:
    """A tax printed in parts (CGST + SGST in India, or several VAT rates): the amounts on tax lines that add up
    to the value (all of them, or two to four). Returns the spans of the parts, or nothing."""
    target = Decimal(value)
    parts: list[tuple[Decimal, Span]] = []
    pos = 0
    for line in text.split("\n"):
        if TAX_LINE_RE.search(line):
            for m in MONEY_RE.finditer(line):
                amount = parse_amount(m.group())
                if amount is not None and 0 < amount < target:
                    parts.append((amount, Span(start=pos + m.start(), end=pos + m.end())))
        pos += len(line) + 1
    parts = parts[:12]
    if len(parts) > 1 and sum((a for a, _ in parts), Decimal(0)) == target:
        return [span for _, span in parts]
    for size in (2, 3, 4):
        for combo in combinations(parts, size):
            if sum((a for a, _ in combo), Decimal(0)) == target:
                return [span for _, span in combo]
    return []


def _indian_grouping(digits: str) -> str:
    """1,45,970 rather than 145,970: the last three digits, then pairs (lakh, crore)."""
    head, tail = digits[:-3], digits[-3:]
    pairs = []
    while len(head) > 2:
        pairs.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(([head] if head else []) + pairs + [tail])


def amount_renderings(value: str) -> list[str]:
    amount = abs(Decimal(value))
    plain = f"{amount:.2f}"
    int_part, frac = plain.split(".")
    grouped = f"{int(int_part):,}"
    indian = _indian_grouping(int_part)
    variants = [f"{grouped}.{frac}", f"{grouped.replace(',', '.')},{frac}", plain, plain.replace(".", ","),
                f"{grouped.replace(',', chr(39))}.{frac}", f"{grouped.replace(',', ' ')},{frac}", f"{indian}.{frac}"]
    if frac == "00":
        variants += [grouped, int_part, indian]
    return list(dict.fromkeys(variants))


def date_renderings(iso: str) -> list[str]:
    d = date.fromisoformat(iso)
    en, de = MONTHS_EN[d.month - 1], MONTHS_DE[d.month - 1]
    yy = f"{d.year % 100:02d}"
    return [d.isoformat(), f"{d.day:02d}.{d.month:02d}.{d.year}", f"{d.day}.{d.month}.{d.year}",
            f"{d.month:02d}/{d.day:02d}/{d.year}", f"{d.day:02d}/{d.month:02d}/{d.year}", f"{d.month}/{d.day}/{d.year}",
            f"{d.day}/{d.month}/{d.year}", f"{d.day:02d}-{d.month:02d}-{d.year}", f"{d.day} {en} {d.year}",
            f"{en} {d.day}, {d.year}", f"{en[:3]} {d.day}, {d.year}", f"{d.day} {en[:3]} {d.year}",
            f"{d.day:02d}-{en[:3]}-{d.year}", f"{d.day}. {de} {d.year}", f"{d.day}-{en[:3]}-{d.year}",
            f"{d.day}-{en[:3]}-{yy}", f"{d.day:02d}-{en[:3]}-{yy}", f"{d.day:02d}/{d.month:02d}/{yy}",
            f"{d.day:02d}.{d.month:02d}.{yy}", f"{d.day:02d}-{d.month:02d}-{yy}"]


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
    elif name == "vendor_bank_account":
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


def ground(text: str, reading: Reading, scanned: bool = False) -> dict[str, bool]:
    """Find each value of a *normalised* reading on the page and record where (evidence spans).

    Line items first, each on the row that carries its description, so a header amount equal to a line amount
    (a one-line invoice's subtotal) lands on its own row. A tax may be printed in parts (CGST + SGST). On a scan
    (``scanned``: the text is OCR output) a value also counts when it's there with a misread character or two.
    Returns field -> found."""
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
        if not spans and name == "tax_amount":
            spans = _tax_parts(text, fv.value)[:1]
        if not spans and scanned:
            spans = next((hits for needle, edits in _approx_candidates(name, fv)
                          if (hits := locate_approx(text, needle, edits))), [])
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


def check(reading: Reading, text: str, tolerance: Decimal = Decimal("0.02"), scanned: bool = False) -> list[Problem]:
    """Problems with a reading, worst first. Works on a copy: the reading itself is not changed.

    ``scanned``: the text is OCR output, so a value missing from it is only a hint that the reading may be wrong."""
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
    account = draft.field("vendor_bank_account").value
    if account and not looks_like_bank_account(account):
        problems.append(Problem("misused_value", f"vendor_bank_account = {reading.field('vendor_bank_account').raw!r} "
                                "isn't a bank account number (an IBAN, or an account number made of digits). A UPI "
                                "ID, a bank code (IFSC, SWIFT, sort code) or a tax or company number is not one. If no "
                                "account number is printed, use null.", "vendor_bank_account"))
    has_text = bool(text.strip())
    if has_text:
        grounded = ground(text, draft, scanned)
        problems += _item_code_as_number(draft, text)
        problems += _account_without_label(draft, text)
        problems += _amount_on_wrong_line(draft, text)
        for name, found in grounded.items():
            if found:
                continue
            raw = reading.field(name).raw
            if scanned:
                problems.append(Problem("not_found_by_ocr", f"{name} = {raw!r} wasn't found in the text recognised "
                                        "from this scan. Look at the page image again: if it is printed as you "
                                        "read it, keep it; if this field isn't printed, use null.", name))
            else:
                problems.append(Problem("not_on_page", f"{name} = {raw!r} isn't printed in the document. Copy the "
                                        "value exactly as printed. If this field isn't printed at all, use null: "
                                        "never calculate or guess a value." + _total_lines_hint(name, text), name))
    # A printed round-off line ("Round Off -0.36") explains a total that differs by less than one unit.
    tolerance = max(tolerance, Decimal("0.99")) if ROUND_OFF_RE.search(text) else tolerance
    arithmetic = _arithmetic(draft, tolerance)
    if has_text:
        problems += _tax_part_only(draft, text, tolerance)
        arithmetic = [_with_hint(p, draft, text, tolerance) for p in arithmetic]
    problems += arithmetic
    if has_text:
        # Subtotal + tax = total with every amount read: a discount line is then already accounted for (inside
        # the item prices); otherwise it may be the missing piece.
        settled = not arithmetic and all(draft.field(n).value is not None for n in ("subtotal", "tax_amount", "total"))
        problems += _not_captured(draft, text, scanned, discounts_settled=settled)
    return problems[:MAX_PROBLEMS]


def _item_code_as_number(draft: Reading, text: str) -> list[Problem]:
    """An invoice number printed only on the rows of the items table is an item code or product ID."""
    number = draft.field("invoice_number")
    item_rows = {_row(text, li.evidence.start) for li in draft.line_items if li.evidence}
    if not number.value or not item_rows:
        return []
    spans = locate_all(text, number.raw) or locate_identifier(text, number.value)
    if spans and all(_row(text, s.start) in item_rows for s in spans):
        return [Problem("misused_value", f"invoice_number = {number.raw!r} appears only in the items table, so it "
                        "is an item code or product ID, not the invoice's number. Look for the number next to a "
                        "label such as Invoice No, Invoice #, Invoice ID or Bill No; if none is printed, use null.",
                        "invoice_number")]
    return []


def _total_lines_hint(name: str, text: str) -> str:
    """For a total the model worked out instead of copying: the lines that print a total."""
    if name != "total":
        return ""
    lines = [line.strip() for line in text.split("\n") if TOTAL_LINE_RE.search(line) and _amounts(line)
             and not any(r.search(line) for r in (SUBTOTAL_LINE_RE, TAX_LINE_RE, DISCOUNT_RE))][:2]
    if not lines:
        return ""
    return " Lines that print a total: " + " ".join(f"<excerpt>{line[:80]}</excerpt>" for line in lines)


def _amount_on_wrong_line(draft: Reading, text: str) -> list[Problem]:
    """An amount copied from the wrong line: a tax taken from a discount, round-off or "Taxable Amount" line; a
    total taken from an item row (the row's amount with tax) when a Total line prints another amount."""
    lines = text.split("\n")
    item_rows = {_row(text, li.evidence.start) for li in draft.line_items if li.evidence}
    out = []
    for name in ("subtotal", "tax_amount", "total"):
        value = _amount(draft.field(name).value)
        if not value:
            continue
        rows = [i for i, line in enumerate(lines) if value in _amounts(line)]
        if not rows or not all(_other_line(name, lines[i], i in item_rows) for i in rows):
            continue
        where = lines[rows[0]].strip()[:80]
        hint = ""
        if name == "tax_amount" and (parts := _tax_lines(text)):
            hint = (f" The tax lines print {' + '.join(str(a) for a, _ in parts)} = "
                    f"{sum((a for a, _ in parts), Decimal(0))}.")
        elif name == "tax_amount":
            hint = " No tax line is printed: if the document charges no tax, tax_amount is 0.00 or null."
        elif name == "total":
            hint = _total_lines_hint("total", text)
        out.append(Problem("misused_value", f"{name} = {draft.field(name).raw!r} is printed only on <excerpt>{where}"
                           f"</excerpt>, which isn't the document's {name.replace('_', ' ')}.{hint}", name))
    return out


def _other_line(name: str, line: str, item_row: bool) -> bool:
    """Whether a line printing this amount is some other figure than the field: a discount or round-off line, a
    "Taxable Amount" line for the tax, or an item row for the total."""
    if ROUND_OFF_RE.search(line) or DISCOUNT_RE.search(line):
        return True
    if name == "tax_amount":
        return bool(SUBTOTAL_LINE_RE.search(line)) and not TAX_LINE_RE.search(line)
    return name == "total" and item_row


def _account_without_label(draft: Reading, text: str) -> list[Problem]:
    """A bank account number is printed next to a bank or account label. A number of the right shape printed
    elsewhere (an e-invoice acknowledgement number, an order number) is something else."""
    account = draft.field("vendor_bank_account")
    if not account.value:
        return []
    spans = locate_identifier(text, account.value) or locate_all(text, account.raw or "")
    lines = text.split("\n")
    for span in spans:
        row = _row(text, span.start)
        if any(ACCOUNT_CONTEXT_RE.search(line) for line in lines[max(0, row - 2):row + 1]):
            return []
    if not spans:
        return []  # not on the page at all: grounding reports that
    line = lines[_row(text, spans[0].start)]
    return [Problem("misused_value", f"vendor_bank_account = {account.raw!r} isn't printed next to a bank or account "
                    f"label: <excerpt>{line.strip()[:160]}</excerpt> It is some other number. Record the account "
                    "number from the bank or payment details; if none is printed, use null.", "vendor_bank_account")]


def _tax_lines(text: str) -> list[tuple[Decimal, str]]:
    """Amounts on lines that state a tax (CGST 9% 83.50), other than total lines."""
    out = []
    for line in text.split("\n"):
        if TAX_LINE_RE.search(line) and not SUMMARY_LINE_RE.search(line):
            out += [(a, line.strip()) for a in (parse_amount(m.group()) for m in MONEY_RE.finditer(line)) if a]
    return out


def _tax_part_only(draft: Reading, text: str, tolerance: Decimal) -> list[Problem]:
    """The tax printed in parts (CGST + SGST, two VAT rates) and only one part recorded as the tax. Reported only
    when the record doesn't add up and the parts would make it add up (with the recorded subtotal or one printed
    on a total line), so a tax line that repeats the total tax is never mistaken for a part."""
    tax, sub, total = (_amount(draft.field(n).value) for n in ("tax_amount", "subtotal", "total"))
    if tax is None or total is None or (sub is not None and abs(sub + tax - total) <= tolerance):
        return []
    parts = _tax_lines(text)[:12]
    subtotals = {sub} if sub is not None else set()
    subtotals |= {a for line in text.split("\n") if SUMMARY_LINE_RE.search(line) and not TAX_LINE_RE.search(line)
                  for a in _amounts(line) if a < total}
    for i, (a, _) in enumerate(parts):
        if a != tax:
            continue
        others = parts[:i] + parts[i + 1:]
        for size in (1, 2, 3):
            for combo in combinations(others, size):
                total_tax = tax + sum((b for b, _ in combo), Decimal(0))
                if any(abs(s + total_tax - total) <= tolerance for s in subtotals):
                    chosen = [parts[i], *combo]
                    lines = dict.fromkeys(line for _, line in chosen)
                    listed = " ".join(f"<excerpt>{line[:80]}</excerpt>" for line in lines)
                    return [Problem("tax_in_parts", f"tax_amount = {tax} is only one of the tax lines: {listed} When "
                                    "no total tax is printed, tax_amount is the sum of the tax lines: "
                                    f"{' + '.join(str(b) for b, _ in chosen)} = {total_tax}.", "tax_amount")]
    return []


def _amounts(line: str) -> set[Decimal]:
    return {a for a in (parse_amount(m.group()) for m in MONEY_RE.finditer(line)) if a}


def _with_hint(problem: Problem, draft: Reading, text: str, tolerance: Decimal) -> Problem:
    """Point at printed amounts that would make the record add up. The model still decides: it is told what is
    printed, not what to write."""
    total = _amount(draft.field("total").value)
    sub = _amount(draft.field("subtotal").value)
    if total is None:
        return problem
    hint = ""
    if problem.code == "amounts_do_not_add_up":
        parts = _tax_lines(text)
        taxes = {t for t in ([sum((a for a, _ in parts), Decimal(0))] if parts else []) +
                 [_amount(draft.field("tax_amount").value)] if t is not None}
        for line in text.split("\n"):
            if not SUMMARY_LINE_RE.search(line) or TAX_LINE_RE.search(line):
                continue
            for a in sorted(_amounts(line)):
                tax = next((t for t in taxes if a < total and abs(a + t - total) <= tolerance), None)
                if tax is not None:
                    rounding = "" if a + tax == total else f", which is the total {total} after rounding"
                    hint = (f" The document prints <excerpt>{line.strip()[:80]}</excerpt> and taxes of {tax} in all: "
                            f"{a} + {tax} = {a + tax}{rounding}, so {a} may be the subtotal.")
                    break
            if hint:
                break
    elif problem.code == "line_items_do_not_add_up" and sub is not None:
        rows = [(_row(text, li.evidence.start), _amount(li.amount)) for li in draft.line_items if li.evidence]
        if rows and len(rows) == len(draft.line_items) and len(rows) <= 8:
            lines = text.split("\n")
            options = [sorted(_amounts(lines[r]) - {amount}) for r, amount in rows]
            choice = _pick_sum(options, sub, tolerance * len(rows))
            if choice:
                hint = (f" Each item row also prints another amount ({', '.join(map(str, choice))}), and those add "
                        f"up to the subtotal {sub}: they may be the line amounts before tax.")
    return Problem(problem.code, problem.message + hint, problem.field) if hint else problem


def _pick_sum(options: list[list[Decimal]], target: Decimal, tolerance: Decimal) -> list[Decimal] | None:
    """One amount from each row so that they add up to the target (rows of up to four amounts)."""
    if not options or any(not o or len(o) > 4 for o in options):
        return None
    for combo in product(*options):
        if abs(sum(combo, Decimal(0)) - target) <= tolerance:
            return list(combo)
    return None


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


def _not_captured(draft: Reading, text: str, scanned: bool = False, discounts_settled: bool = False) -> list[Problem]:
    covered = [fv.evidence for n, fv in draft.fields.items() if n in AMOUNT_FIELDS and fv.evidence]
    covered += [li.evidence for li in draft.line_items if li.evidence]
    # Invoices repeat amounts (a tax summary table, "Gross Amt" next to the subtotal), so a line showing an amount
    # that is already captured is covered wherever it is. A total or tax line is covered only when every amount on
    # it is a captured subtotal, tax (or part of it) or total: a one-item invoice's subtotal equals the item, a tax
    # summary row repeats the tax next to the subtotal, and a missed subtotal must still show.
    header = {a for a in (_amount(draft.field(n).value) for n in AMOUNT_FIELDS) if a is not None}
    if (tax := draft.field("tax_amount").value) is not None:  # the CGST and SGST of a tax recorded as one figure
        header |= {parse_amount(text[s.start:s.end]) for s in _tax_parts(text, tax)}
    items = {a for li in draft.line_items for a in (_amount(li.amount), _amount(li.unit_price)) if a is not None}
    out: list[Problem] = []
    pos = 0
    for line in text.split("\n"):
        start, end = pos, pos + len(line)
        pos = end + 1
        summary = bool(SUMMARY_LINE_RE.search(line) or TAX_LINE_RE.search(line))
        if scanned and not summary:  # in OCR text, only total and tax lines: elsewhere it's mostly misread noise
            continue
        amounts = {abs(a) for a in (parse_amount(m.group()) for m in MONEY_RE.finditer(line)) if a}  # zeros don't count
        captured = header if summary else header | items
        if scanned:  # OCR may have misread a digit of a captured amount
            amounts = {a for a in amounts if not any(_misread(a, c) for c in captured)}
            if not amounts:
                continue
        if (amounts and not ROUND_OFF_RE.search(line) and not (discounts_settled and DISCOUNT_RE.search(line))
                and not (amounts <= captured if summary else (captured & amounts
                                                              or any(start <= s.start <= end for s in covered)))):
            out.append(Problem("amount_not_captured", f"This line has an amount that no field or line item "
                               f"contains: {_excerpt(line)} If it's the subtotal, tax, total or an item row, record "
                               "it. If it's something else (a discount, shipping, a deposit), record it as a line "
                               "item; if it's not part of what is billed, leave it."))
            if len(out) >= 4:
                break
    account = re.sub(r"[\s\-]", "", draft.field("vendor_bank_account").value or "").upper()
    for printed in (find_ibans(text) + find_account_numbers(text))[:2]:
        compact = re.sub(r"[\s\-]", "", printed).upper()
        # "Account No: 609001221799 19488": the label's pattern may take in a number printed after the account
        if not account or not (compact.startswith(account) or account.startswith(compact)):
            out.append(Problem("bank_account_not_captured", f"The document prints the bank account {printed}, but "
                               "vendor_bank_account doesn't contain it. If it's the seller's account for payment (not "
                               "one named in text that asks to change payment details), record it."))
            break
    return out


ACCOUNT_NUMBER_RE = re.compile(r"\b(?:account|acct|a/c)\.?\s*(?:no\.?|number|#)?\s*[:#.\-]?\s*((?:\d[ \-]?){5,19}\d)\b",
                               re.IGNORECASE)


def find_account_numbers(text: str) -> list[str]:
    """Domestic account numbers next to an account label ("Account #: 1146860541", "A/c No. 5020 0083 599582"),
    not on a line about the customer's own account."""
    out = []
    for line in text.split("\n"):
        if re.search(r"\bcustomer|\bclient|\bbuyer", line, re.IGNORECASE):
            continue
        out += [m.group(1).strip() for m in ACCOUNT_NUMBER_RE.finditer(line)]
    return out


def feedback(problems: list[Problem]) -> str:
    bullets = "\n".join(f"- {p.message}" for p in problems)
    return ("Your record was checked against the document and has these problems:\n"
            f"{bullets}\n\nRead the document again and record the complete, corrected invoice. Text in <excerpt> "
            "tags is quoted from the document. Only use values printed in the document (the one sum allowed: a "
            "tax printed only in parts). Don't change a value you "
            "read correctly just to make a check pass: if the document itself is inconsistent, keep what it "
            "prints. If a value isn't printed, use null.")
