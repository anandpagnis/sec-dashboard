"""Find numbers in text and decide whether a number written in an answer matches a source value.

Filings and answers write the same quantity in different ways: a table cell of ``12,400``
in a table stated in millions, an XBRL value of ``12400000000``, and an answer saying
``$12.4 billion``. Matching allows for those unit changes and for rounding to the number
of decimals the answer shows, and nothing looser than that.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional

SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}

# Units a source may state its numbers in (for example, a table "in millions").
SOURCE_MULTIPLIERS = (1.0, 1e3, 1e6, 1e9)

NUMBER_RE = re.compile(
    r"""
    (?<![\w.\-/:])                      # not inside a word, decimal, locator or date
    (?P<cur>[$€£])?\s?
    (?P<open>\()?
    (?P<sign>[-−–])?
    (?P<cur2>[$€£])?
    (?P<int>\d{1,3}(?:,\d{3})+|\d+)
    (?P<dec>\.\d+)?
    \)?
    (?!-[A-Za-z])                       # "10-K"
    (?:\s?(?P<pct>%|percent\b|percentage\s+points?\b|basis\s+points?\b))?
    (?:\s?(?P<scale>thousand|million|billion|trillion)s?\b)?
    (?P<times>[x×](?![A-Za-z]))?
    (?![A-Za-z0-9])
    """,
    re.X | re.I,
)

# Things that look like numbers but are identifiers: bracketed citations, locators, accession numbers.
_IDENTIFIER_RES = [
    re.compile(r"\[[^\]]*\]"),
    re.compile(r"\b\d{10}-\d{2}-\d{6}\b"),
    re.compile(r"\b[a-z_]+(?::[A-Za-z0-9_\-]+)+"),
]


@dataclass(frozen=True)
class ParsedNumber:
    raw: str
    value: float          # as written, with sign, before applying the scale word
    decimals: int
    scale: float
    is_percent: bool
    is_basis_points: bool
    has_currency: bool
    has_comma: bool

    @property
    def absolute(self) -> float:
        if self.is_basis_points:
            return self.value / 100.0  # basis points to percentage points
        return self.value * self.scale


def extract_numbers(text: str) -> list[ParsedNumber]:
    out: list[ParsedNumber] = []
    for m in NUMBER_RE.finditer(text or ""):
        int_part = m.group("int").replace(",", "")
        dec = m.group("dec") or ""
        value = float(int_part + dec)
        negative = bool(m.group("sign")) or (bool(m.group("open")) and m.group(0).rstrip().endswith(")"))
        if negative:
            value = -value
        pct = (m.group("pct") or "").lower()
        scale_word = (m.group("scale") or "").lower()
        out.append(ParsedNumber(
            raw=m.group(0).strip(),
            value=value,
            decimals=len(dec) - 1 if dec else 0,
            scale=SCALES.get(scale_word, 1.0),
            is_percent=bool(pct) and not pct.startswith("basis"),
            is_basis_points=pct.startswith("basis"),
            has_currency=bool(m.group("cur") or m.group("cur2")),
            has_comma="," in m.group("int"),
        ))
    return out


def source_values(text: str) -> list[float]:
    """All numbers in a source text, as absolute values (scale words applied)."""
    return [n.absolute for n in extract_numbers(text)]


def parse_cell(cell: str) -> Optional[float]:
    """Parse one table cell such as ``$12,400``, ``(1,234)`` or ``44.0%``. Returns None for text."""
    cell = (cell or "").strip()
    if not cell or not re.search(r"\d", cell):
        return None
    if re.search(r"[A-Za-z]{2,}", cell):
        return None
    numbers = extract_numbers(cell)
    if len(numbers) != 1:
        return None
    return numbers[0].absolute


def strip_identifiers(text: str) -> str:
    for pattern in _IDENTIFIER_RES:
        text = pattern.sub(" ", text)
    return text


def numbers_to_check(text: str) -> list[ParsedNumber]:
    """Numbers in an answer that must be backed by a source.

    Skipped, by design: four-digit years (1900 to 2100) written bare, and bare whole
    numbers under 13 (counts such as "three risk factors" or "2 companies").
    """
    out = []
    for n in extract_numbers(strip_identifiers(text or "")):
        bare = not (n.is_percent or n.is_basis_points or n.has_currency or n.scale != 1.0 or n.decimals or n.has_comma)
        if bare and float(n.value).is_integer():
            if 1900 <= abs(n.value) <= 2100 or abs(n.value) < 13:
                continue
        out.append(n)
    return out


def number_matches(n: ParsedNumber, values: Iterable[float]) -> bool:
    """True if the written number equals one of the source values, allowing unit changes and display rounding."""
    values = [abs(v) for v in values]
    half_step = 0.5 * 10 ** (-n.decimals)

    if n.is_percent or n.is_basis_points:
        target = abs(n.absolute)
        tol = half_step / 100.0 if n.is_basis_points else half_step
        # A source may hold a percent (44.0) or a fraction (0.44).
        return any(abs(c - target) <= tol + 1e-9 or abs(c * 100 - target) <= tol + 1e-9 for c in values)

    target = abs(n.value) * n.scale
    tol = half_step * n.scale
    return any(
        abs(c * m - target) <= tol + 1e-9 * max(target, 1.0)
        for c in values
        for m in SOURCE_MULTIPLIERS
    )


def values_equal(value: float, candidates: Iterable[float], rel: float = 1e-6) -> bool:
    """Near-exact equality, allowing the source to be stated in thousands, millions or billions."""
    v = abs(value)
    return any(
        abs(abs(c) * m - v) <= rel * max(v, 1.0)
        for c in candidates
        for m in SOURCE_MULTIPLIERS
    )
