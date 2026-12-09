"""Evidence grounding: every extracted value must be traceable to the source text.

A value that cannot be located in the document (in any of its plausible renderings) is
treated as a possible hallucination: its confidence is halved and it can never be
auto-approved. Located values get an evidence span, which the review UI highlights.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal

from docflow.extraction.base import AMOUNT_FIELDS, DATE_FIELDS, ExtractionResult, FieldValue, Span

_MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
              "October", "November", "December"]
_MONTHS_DE = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September",
              "Oktober", "November", "Dezember"]
_SYMBOLS = {"USD": ["$", "US$"], "EUR": ["€"], "GBP": ["£"], "INR": ["₹"], "JPY": ["¥"], "CAD": ["C$", "CA$"],
            "AUD": ["A$", "AU$"]}


def locate_all(text: str, needle: str | None, numeric: bool = False) -> list[Span]:
    if not needle or not needle.strip():
        return []
    body = r"\s+".join(re.escape(tok) for tok in needle.split())
    pattern = rf"(?<![\d.,]){body}(?![\d])" if numeric else body
    return [Span(start=m.start(), end=m.end()) for m in re.finditer(pattern, text, re.IGNORECASE)]


def locate(text: str, needle: str | None, numeric: bool = False) -> Span | None:
    spans = locate_all(text, needle, numeric)
    return spans[0] if spans else None


def _label_lines(text: str) -> dict[str, set[int]]:
    """field -> line numbers that carry one of that field's labels."""
    from docflow.extraction.heuristic import label_occurrences

    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    out: dict[str, set[int]] = {}
    for occ in label_occurrences(text):
        line = max(i for i, s in enumerate(starts) if s <= occ.start)
        out.setdefault(occ.field, set()).add(line)
    return out


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos)


def _pick(text: str, spans: list[Span], label_lines: set[int], used: list[Span]) -> Span:
    """Prefer the occurrence on a line labelled for this field, then one no other field claimed
    (subtotal == total on a no-tax invoice must not share one evidence span)."""
    for span in spans:
        if _line_of(text, span.start) in label_lines:
            return span
    for span in spans:
        if all(span.start != u.start for u in used):
            return span
    return spans[0]


def amount_renderings(value: str) -> list[str]:
    amount = abs(Decimal(value))
    plain = f"{amount:.2f}"
    int_part, frac = plain.split(".")
    grouped = f"{int(int_part):,}"
    variants = [
        f"{grouped}.{frac}",
        f"{grouped.replace(',', '.')},{frac}",
        plain,
        plain.replace(".", ","),
        f"{grouped.replace(',', chr(39))}.{frac}",
    ]
    if frac == "00":
        variants += [grouped, int_part]
    seen: list[str] = []
    for v in variants:
        if v not in seen:
            seen.append(v)
    return seen


def date_renderings(iso: str) -> list[str]:
    d = date.fromisoformat(iso)
    en, de = _MONTHS_EN[d.month - 1], _MONTHS_DE[d.month - 1]
    return [
        d.isoformat(),
        f"{d.day:02d}.{d.month:02d}.{d.year}", f"{d.day}.{d.month}.{d.year}",
        f"{d.month:02d}/{d.day:02d}/{d.year}", f"{d.day:02d}/{d.month:02d}/{d.year}",
        f"{d.month}/{d.day}/{d.year}", f"{d.day}/{d.month}/{d.year}",
        f"{d.day} {en} {d.year}", f"{en} {d.day}, {d.year}", f"{en[:3]} {d.day}, {d.year}",
        f"{d.day} {en[:3]} {d.year}", f"{d.day:02d}-{en[:3]}-{d.year}", f"{d.day}. {de} {d.year}",
    ]


def candidates_for(name: str, fv: FieldValue) -> list[tuple[str, bool]]:
    out: list[tuple[str, bool]] = []
    if fv.raw:
        out.append((fv.raw, False))
    if fv.value is None:
        return out
    if name in AMOUNT_FIELDS:
        out += [(r, True) for r in amount_renderings(fv.value)]
    elif name in DATE_FIELDS:
        out += [(r, False) for r in date_renderings(fv.value)]
    elif name == "currency":
        out += [(fv.value, False)] + [(s, False) for s in _SYMBOLS.get(fv.value, [])]
    elif name == "vendor_iban":
        v = fv.value
        out += [(v, False), (" ".join(v[i : i + 4] for i in range(0, len(v), 4)), False)]
    else:
        out.append((fv.value, False))
    return out


IDENTIFIER_FIELDS = frozenset({"vendor_vat_id", "invoice_number", "po_number"})


def locate_identifier(text: str, value: str) -> list[Span]:
    """Find an identifier however it is punctuated: a model may return "812093746" for "81-2093746" or
    "DE 287 364 519" for "DE287364519". Only for identifiers of 5+ characters, so short values can't match by
    accident, and only across separators (space, hyphen, dot, slash), never other characters."""
    compact = re.sub(r"[\s\-./]", "", value)
    if len(compact) < 5:
        return []
    body = r"[\s\-./]?".join(re.escape(ch) for ch in compact)
    return [Span(start=m.start(), end=m.end())
            for m in re.finditer(rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9])", text, re.IGNORECASE)]


def _locate_line_item(text: str, description: str, needles: list[str | None], used: list[Span]) -> Span | None:
    spans = [span for needle in needles if needle for span in locate_all(text, needle, numeric=True)]
    if not spans:
        return None
    words = [w for w in re.findall(r"\w+", description.lower()) if len(w) > 2][:4]
    def score(span: Span) -> tuple[int, int, int]:
        line_start = text.rfind("\n", 0, span.start) + 1
        line_end = text.find("\n", span.end)
        line = text[line_start:line_end if line_end >= 0 else len(text)].lower()
        unused = all(span.start != u.start for u in used)
        return (sum(w in line for w in words), unused, -span.start)
    return max(spans, key=score)


def ground_result(text: str, result: ExtractionResult) -> dict[str, bool]:
    """Attach evidence spans; return {field: grounded} for every non-null field."""
    report: dict[str, bool] = {}
    label_lines = _label_lines(text)
    used: list[Span] = [fv.evidence for fv in result.fields.values() if fv.evidence is not None]
    # Line items first, each anchored on the row that carries its description, so an invoice field with the
    # same amount (a one-line invoice's subtotal) is placed on its own row, whatever that row's label says.
    for item in result.line_items:
        if item.amount is None:
            continue
        if item.evidence is None:
            item.evidence = _locate_line_item(text, item.description,
                                              [item.raw_amount, *amount_renderings(item.amount)], used)
        if item.evidence is None:
            item.confidence = round(item.confidence * 0.5, 4)
        else:
            used.append(item.evidence)
    for name, fv in result.fields.items():
        if fv.value is None:
            continue
        grounded = False
        if fv.evidence is not None and 0 <= fv.evidence.start < fv.evidence.end <= len(text):
            grounded = True
        else:
            fv.evidence = None
            for needle, numeric in candidates_for(name, fv):
                spans = locate_all(text, needle, numeric)
                if spans:
                    fv.evidence = _pick(text, spans, label_lines.get(name, set()), used)
                    used.append(fv.evidence)
                    grounded = True
                    break
            if not grounded and name in IDENTIFIER_FIELDS:
                spans = locate_identifier(text, fv.value)
                if spans:
                    fv.evidence = _pick(text, spans, label_lines.get(name, set()), used)
                    used.append(fv.evidence)
                    grounded = True
        report[name] = grounded
    return report
