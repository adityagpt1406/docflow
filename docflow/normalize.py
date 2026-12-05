"""Locale-aware normalisation of amounts, dates, currencies and identifiers.

Money is always ``Decimal`` quantised to 2 places; floats never touch amounts.
Dates are resolved with explicit ambiguity tracking: ``03/04/2026`` is ambiguous unless the
currency/locale tells us the day order, and ambiguous values cap the field's confidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

CURRENCY_SYMBOLS: dict[str, str] = {
    "US$": "USD", "CA$": "CAD", "C$": "CAD", "AU$": "AUD", "A$": "AUD",
    "€": "EUR", "£": "GBP", "₹": "INR", "¥": "JPY", "$": "USD",
}
ISO_CURRENCIES = {
    "USD", "EUR", "GBP", "CAD", "CHF", "AUD", "INR", "JPY", "SEK", "NOK", "DKK", "PLN",
    "CZK", "NZD", "SGD", "HKD", "MXN", "BRL", "ZAR",
}
# True = day first (DD/MM), False = month first (MM/DD), None = genuinely mixed locale
DAYFIRST_BY_CURRENCY: dict[str, bool | None] = {
    "USD": False, "EUR": True, "GBP": True, "INR": True, "AUD": True, "NZD": True, "CHF": True,
    "SEK": True, "NOK": True, "DKK": True, "PLN": True, "CZK": True, "CAD": None, "JPY": None,
}
MONTHS: dict[str, int] = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9,
    "sep": 9, "sept": 9, "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12,
    "dec": 12,
    # German
    "januar": 1, "jänner": 1, "februar": 2, "märz": 3, "maerz": 3, "mär": 3, "mai": 5, "juni": 6,
    "juli": 7, "oktober": 10, "okt": 10, "dezember": 12, "dez": 12,
}
TWO_DP = Decimal("0.01")

NUM_TOKEN_RE = re.compile(
    r"(?<![\w/])(?:-|\()?(?:US\$|CA\$|AU\$|C\$|A\$|[$€£₹¥])?\s?\d(?:[\d.,'\u00a0\u202f]*\d)?\)?(?:\s?[€£])?"
)


def parse_amount(raw: str | None) -> Decimal | None:
    """Parse '1,234.56', '1.234,56 €', '(45.00)', 'USD 99', "1'234.50" into a Decimal."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    negative = (s.startswith("(") and s.endswith(")")) or s.startswith("-") or s.endswith("-")
    s = re.sub(r"[^\d.,'\u00a0\u202f]", "", s)
    s = s.replace("'", "").replace("\u00a0", "").replace("\u202f", "")
    if not any(ch.isdigit() for ch in s):
        return None
    last_dot, last_comma = s.rfind("."), s.rfind(",")
    if last_dot >= 0 and last_comma >= 0:
        decimal_sep = "." if last_dot > last_comma else ","
        thousands_sep = "," if decimal_sep == "." else "."
        s = s.replace(thousands_sep, "").replace(decimal_sep, ".")
    elif last_comma >= 0:
        frac = s[last_comma + 1 :]
        s = s.replace(",", ".") if s.count(",") == 1 and len(frac) in (1, 2) else s.replace(",", "")
    elif last_dot >= 0:
        frac = s[last_dot + 1 :]
        if s.count(".") > 1 or len(frac) == 3:  # "1.234.567" or "1.234" -> thousands separators
            s = s.replace(".", "")
    try:
        value = Decimal(s)
    except InvalidOperation:
        return None
    if negative:
        value = -value
    return value.quantize(TWO_DP, rounding=ROUND_HALF_UP)


def find_amounts(text: str) -> list[tuple[Decimal, str, int, int]]:
    """All monetary-looking numbers in ``text`` (percentages excluded) with their spans."""
    out: list[tuple[Decimal, str, int, int]] = []
    for m in NUM_TOKEN_RE.finditer(text):
        tail = text[m.end() : m.end() + 2].lstrip()
        if tail.startswith("%"):
            continue
        value = parse_amount(m.group(0))
        if value is not None:
            out.append((value, m.group(0).strip(), m.start(), m.end()))
    return out


def normalize_currency(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    upper = s.upper()
    if upper in ISO_CURRENCIES:
        return upper
    hits = [(m.start(), m.group(0)) for m in re.finditer(r"\b[A-Z]{3}\b", upper) if m.group(0) in ISO_CURRENCIES]
    if hits:
        return min(hits)[1]
    for symbol, code in CURRENCY_SYMBOLS.items():  # longest symbols first by insertion order
        if symbol in s:
            return code
    return None


@dataclass(frozen=True)
class ParsedDate:
    value: date | None
    ambiguous: bool = False  # day/month order could not be determined
    assumed_order: bool = False  # order taken from the locale hint


_DATE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iso", re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")),
    ("dmy_dot", re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4}|\d{2})\b")),
    ("numeric", re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4}|\d{2})\b")),
    ("d_mon_y", re.compile(r"\b(\d{1,2})\.?[\s-]*([A-Za-zäÄ]{3,9})\.?[\s-]*,?\s*(\d{4})\b")),
    ("mon_d_y", re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b")),
)


def _year(y: str) -> int:
    n = int(y)
    return 2000 + n if n < 100 else n


def _mk(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def find_date(text: str | None, dayfirst: bool | None = None) -> tuple[ParsedDate, int, int] | None:
    """First parseable date in ``text`` with its span. ``dayfirst`` comes from the currency/locale."""
    if not text:
        return None
    best: tuple[ParsedDate, int, int] | None = None
    for kind, pattern in _DATE_PATTERNS:
        for m in pattern.finditer(text):
            parsed = _interpret(kind, m.groups(), dayfirst)
            if parsed is not None and parsed.value is not None:
                if best is None or m.start() < best[1]:
                    best = (parsed, m.start(), m.end())
                break
    return best


def _interpret(kind: str, groups: tuple[str, ...], dayfirst: bool | None) -> ParsedDate | None:
    a, b, c = groups
    if kind == "iso":
        return ParsedDate(_mk(int(a), int(b), int(c)))
    if kind == "dmy_dot":
        return ParsedDate(_mk(_year(c), int(b), int(a)))
    if kind == "numeric":
        first, second, year = int(a), int(b), _year(c)
        if first > 12 >= second:
            return ParsedDate(_mk(year, second, first))
        if second > 12 >= first or first == second:
            return ParsedDate(_mk(year, first, second))
        if first > 12 and second > 12:
            return None
        if dayfirst is None:
            return ParsedDate(_mk(year, first, second), ambiguous=True)
        value = _mk(year, second, first) if dayfirst else _mk(year, first, second)
        return ParsedDate(value, assumed_order=True)
    if kind == "d_mon_y":
        month = MONTHS.get(b.lower())
        return ParsedDate(_mk(int(c), month, int(a))) if month else None
    month = MONTHS.get(a.lower())  # mon_d_y
    return ParsedDate(_mk(int(c), month, int(b))) if month else None


def parse_date(raw: str | None, dayfirst: bool | None = None) -> ParsedDate:
    found = find_date(raw, dayfirst)
    return found[0] if found else ParsedDate(None)


def normalize_identifier(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = re.sub(r"\s+", " ", str(raw)).strip().strip(".,;:")
    return s or None


def invoice_number_key(raw: str | None) -> str | None:
    """Key used for duplicate detection: 'INV 0042' == 'inv-0042' == 'INV0042'."""
    if not raw:
        return None
    key = re.sub(r"[^A-Za-z0-9]", "", raw).upper()
    return key or None


def compact_upper(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = re.sub(r"[\s.\-]", "", str(raw)).upper()
    return s or None
