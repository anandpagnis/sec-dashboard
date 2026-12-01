import pytest

from agent.numbers import extract_numbers, number_matches, numbers_to_check, parse_cell, values_equal


def one(text):
    found = numbers_to_check(text)
    assert len(found) == 1, found
    return found[0]


@pytest.mark.parametrize("text,value", [
    ("$12.4 billion", 12.4e9),
    ("$11,500 million", 11.5e9),
    ("(1,234)", -1234),
    ("44.0%", 44.0),
    ("-5.3%", -5.3),
    ("25 basis points", 0.25),
    ("1.5x", 1.5),
])
def test_parses_written_numbers(text, value):
    assert extract_numbers(text)[0].absolute == pytest.approx(value)


def test_skips_years_counts_and_identifiers():
    text = "In fiscal 2025 the 10-K (accession 0009990001-26-000010, [risk_factors:L14-L14]) added 2 risk factors."
    assert numbers_to_check(text) == []


@pytest.mark.parametrize("written,source", [
    ("$12.4 billion", 12_400),             # table cell stated in millions
    ("$12.4 billion", 12_400_000_000),     # XBRL value in dollars
    ("$12,400 million", 12_400_000_000),
    ("44.0%", 0.44),                       # ratio returned as a fraction
    ("44.0%", 44.0),                       # percent written in a passage
    ("4.0 percentage points", 4.0),
    ("1.25x", 1.25),
])
def test_matches_across_units_and_rounding(written, source):
    assert number_matches(one(written), [source])


@pytest.mark.parametrize("written,source", [
    ("$12.5 billion", 12_400_000_000),
    ("44.1%", 0.44),
    ("$13 billion", 12_400),
    ("1.4x", 1.25),
])
def test_rejects_wrong_numbers(written, source):
    assert not number_matches(one(written), [source])


def test_parse_cell():
    assert parse_cell("$12,400") == 12400
    assert parse_cell("(1,234)") == -1234
    assert parse_cell("Net sales") is None
    assert parse_cell("—") is None


def test_values_equal_allows_source_units():
    assert values_equal(12_400_000_000, [12_400])
    assert not values_equal(12_500_000_000, [12_400])
