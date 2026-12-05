"""Detection, redaction and reversible tokenisation of sensitive values.

* ``redact`` is used by the log filter so PII never reaches log storage.
* ``PIIVault`` replaces values with stable tokens (``[[IBAN_1]]``) before text is sent to a
  third-party LLM and restores them in the model's answer, so the provider never sees the
  real bank account, card number, SSN or e-mail address.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

KINDS = ("IBAN", "CARD", "SSN", "EMAIL")

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN_RE = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
CARD_RE = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{1,4}){3,8}\b")
TOKEN_RE = re.compile(r"\[\[(IBAN|CARD|SSN|EMAIL)_(\d+)\]\]")


@dataclass(frozen=True)
class Finding:
    kind: str
    start: int
    end: int
    value: str


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _card_brand_ok(d: str) -> bool:
    n = len(d)
    if d[0] == "4" and n in (13, 16, 19):
        return True
    if d[:2] in {"34", "37"} and n == 15:
        return True
    if n == 16 and (51 <= int(d[:2]) <= 55 or 2221 <= int(d[:4]) <= 2720):
        return True
    return n == 16 and (d.startswith("6011") or d.startswith("65"))


def is_card_number(value: str) -> bool:
    digits = re.sub(r"\D", "", value)
    return (
        13 <= len(digits) <= 19
        and len(set(digits)) > 1
        and _card_brand_ok(digits)
        and luhn_ok(digits)
    )


def iban_ok(value: str) -> bool:
    s = re.sub(r"\s+", "", value).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", s):
        return False
    rearranged = s[4:] + s[:4]
    return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1


def find_ibans(text: str) -> list[Finding]:
    out: list[Finding] = []
    for m in IBAN_RE.finditer(text):
        parts = m.group(0).split(" ")
        while parts:  # the regex can swallow a trailing word ("... 00 BIC"); trim until valid
            candidate = " ".join(parts)
            if iban_ok(candidate):
                out.append(Finding("IBAN", m.start(), m.start() + len(candidate), candidate))
                break
            parts = parts[:-1]
    return out


def find_sensitive(text: str, kinds: tuple[str, ...] = KINDS) -> list[Finding]:
    findings: list[Finding] = []
    if "IBAN" in kinds:
        findings += find_ibans(text)
    if "CARD" in kinds:
        findings += [
            Finding("CARD", m.start(), m.end(), m.group(0))
            for m in CARD_RE.finditer(text)
            if is_card_number(m.group(0))
        ]
    if "SSN" in kinds:
        findings += [Finding("SSN", m.start(), m.end(), m.group(0)) for m in SSN_RE.finditer(text)]
    if "EMAIL" in kinds:
        findings += [Finding("EMAIL", m.start(), m.end(), m.group(0)) for m in EMAIL_RE.finditer(text)]
    findings.sort(key=lambda f: (f.start, -(f.end - f.start)))
    resolved: list[Finding] = []
    last_end = -1
    for f in findings:
        if f.start >= last_end:
            resolved.append(f)
            last_end = f.end
    return resolved


def redact(text: str, kinds: tuple[str, ...] = KINDS) -> str:
    findings = find_sensitive(text, kinds)
    if not findings:
        return text
    parts: list[str] = []
    pos = 0
    for f in findings:
        parts.append(text[pos : f.start])
        parts.append(f"[REDACTED_{f.kind}]")
        pos = f.end
    parts.append(text[pos:])
    return "".join(parts)


@dataclass
class PIIVault:
    token_to_value: dict[str, str] = field(default_factory=dict)
    value_to_token: dict[tuple[str, str], str] = field(default_factory=dict)
    counts: Counter[str] = field(default_factory=Counter)

    def tokenize(self, text: str, kinds: tuple[str, ...] = KINDS) -> str:
        parts: list[str] = []
        pos = 0
        for f in find_sensitive(text, kinds):
            parts.append(text[pos : f.start])
            parts.append(self._token_for(f.kind, f.value))
            pos = f.end
        parts.append(text[pos:])
        return "".join(parts)

    def _token_for(self, kind: str, value: str) -> str:
        key = (kind, value)
        token = self.value_to_token.get(key)
        if token is None:
            self.counts[kind] += 1
            token = f"[[{kind}_{self.counts[kind]}]]"
            self.value_to_token[key] = token
            self.token_to_value[token] = value
        return token

    def detokenize(self, value: str | None) -> str | None:
        if value is None:
            return None
        return TOKEN_RE.sub(lambda m: self.token_to_value.get(m.group(0), m.group(0)), value)

    def summary(self) -> dict[str, int]:
        return dict(self.counts)
