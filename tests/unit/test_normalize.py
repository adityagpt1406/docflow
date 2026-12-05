from datetime import date
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from docflow.normalize import (
    find_amounts,
    invoice_number_key,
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


def test_find_amounts_skips_percentages():
    assert [a[0] for a in find_amounts("VAT 19% 31,35 EUR")] == [Decimal("31.35")]
    assert [a[0] for a in find_amounts("Sales Tax (8.875%) $82.50")] == [Decimal("82.50")]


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


def test_invoice_number_key_ignores_formatting():
    assert invoice_number_key("INV 0042") == invoice_number_key("inv-0042") == invoice_number_key("INV0042")


@given(st.decimals(min_value=Decimal("0.01"), max_value=Decimal("9999999.99"), places=2))
def test_amount_round_trips_in_us_and_eu_formats(value):
    int_part, frac = f"{value:.2f}".split(".")
    grouped = f"{int(int_part):,}"
    assert parse_amount(f"{grouped}.{frac}") == value
    assert parse_amount(f"{grouped.replace(',', '.')},{frac}") == value
