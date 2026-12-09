from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from docflow.normalize import (
    normalize_currency,
    parse_amount,
    parse_date,
)


@pytest.mark.parametrize("raw,expected", [
    ("1,234.56", "1234.56"), ("1.234,56", "1234.56"), ("1.234,56 €", "1234.56"), ("€ 99", "99.00"),
    ("$1,000,000.00", "1000000.00"), ("(45.00)", "-45.00"), ("-12.5", "-12.50"), ("1'234.50", "1234.50"),
    ("1,234", "1234.00"), ("12,50", "12.50"), ("1.234", "1234.00"), ("USD 7", "7.00"), ("abc", None), ("", None),
])
def test_parse_amount_handles_us_eu_swiss_and_accounting_formats(raw, expected):
    result = parse_amount(raw)
    assert (str(result) if result is not None else None) == expected


@pytest.mark.parametrize("raw,dayfirst,expected,ambiguous", [
    ("2026-03-14", None, date(2026, 3, 14), False),
    ("14.03.2026", None, date(2026, 3, 14), False),
    ("13/04/2026", None, date(2026, 4, 13), False),           # day > 12: unambiguous
    ("03/04/2026", None, date(2026, 3, 4), True),             # no locale: ambiguous, flagged
    ("03/04/2026", True, date(2026, 4, 3), False),            # GBP/EUR locale: day first
    ("03/04/2026", False, date(2026, 3, 4), False),           # USD locale: month first
    ("14 March 2026", None, date(2026, 3, 14), False),
    ("March 14, 2026", None, date(2026, 3, 14), False),
    ("14. März 2026", None, date(2026, 3, 14), False),
    ("31/02/2026", True, None, False),                        # impossible date
])
def test_parse_date(raw, dayfirst, expected, ambiguous):
    parsed = parse_date(raw, dayfirst)
    assert parsed.value == expected
    assert parsed.ambiguous == ambiguous


def test_locale_resolved_dates_are_marked_as_assumed():
    assert parse_date("03/04/2026", True).assumed_order is True
    assert parse_date("2026-04-03", True).assumed_order is False


@pytest.mark.parametrize("raw,expected", [("€", "EUR"), ("USD", "USD"), ("CA$", "CAD"), ("Total EUR 12", "EUR"),
                                          ("£12", "GBP"), ("xyz", None), (None, None)])
def test_normalize_currency(raw, expected):
    assert normalize_currency(raw) == expected


@given(st.decimals(min_value=Decimal("0.01"), max_value=Decimal("9999999.99"), places=2))
def test_amount_round_trips_in_us_and_eu_formats(value):
    int_part, frac = f"{value:.2f}".split(".")
    grouped = f"{int(int_part):,}"
    assert parse_amount(f"{grouped}.{frac}") == value
    assert parse_amount(f"{grouped.replace(',', '.')},{frac}") == value


def test_month_name_dates_with_two_digit_years():
    from docflow.normalize import parse_date

    assert parse_date("24-Jul-25").value.isoformat() == "2025-07-24"
    assert parse_date("Dated 5-Aug-25").value.isoformat() == "2025-08-05"
    assert parse_date("Rate 18 % 25").value is None


def test_bank_accounts_currency_words_and_copied_po_labels():
    from docflow.normalize import PO_LABEL_RE, looks_like_bank_account, normalize_bank_account, normalize_currency

    assert normalize_bank_account("IBAN DE89 3704 0044 0532 0130 00") == "DE89370400440532013000"
    assert normalize_bank_account("A/c No: 5020 0083 599582") == "50200083599582"
    assert normalize_bank_account("Account #: 1146860541") == "1146860541"
    assert looks_like_bank_account("1146860541") and looks_like_bank_account("DE89370400440532013000")
    assert not any(map(looks_like_bank_account, ["MUKESHPRISM@OKAXIS", "AAACF9636N", "29AADCN1504A1Z3", "12345"]))
    assert [normalize_currency(s) for s in ("Rs. 1,200", "Rupees Five Hundred", "€", "Mrs Smith")] == [
        "INR", "INR", "EUR", None]
    assert [PO_LABEL_RE.sub("", s) for s in ("PO#PO2125", "P.O. No. 4500", "PO-4500012345", "PO2125")] == [
        "PO2125", "4500", "PO-4500012345", "PO2125"]
