"""Cell coordinates: "A1"-style references, ranges and reference shifting.

Columns are 0-based internally (A=0, Z=25, AA=26), rows are 1-based like a real
spreadsheet. A "$" before the column or row makes that part absolute: it does
not move when a formula is copied.
"""
import re
from collections import namedtuple

MAX_COLS = 702  # A..ZZ
MAX_ROWS = 9999

REF_RE = re.compile(r"^(\$?)([A-Z]+)(\$?)([0-9]+)$")

Ref = namedtuple("Ref", "col row abs_col abs_row")


class RefError(ValueError):
    """Raised for a reference that is malformed or outside the sheet."""


def col_to_index(letters):
    """'A' -> 0, 'Z' -> 25, 'AA' -> 26, 'AZ' -> 51."""
    n = 0
    for ch in letters.upper():
        n = n * 26 + (ord(ch) - ord("A") + 1)
    return n - 1


def index_to_col(index):
    """0 -> 'A', 25 -> 'Z', 26 -> 'AA'."""
    letters = ""
    index += 1
    while index > 0:
        index, rem = divmod(index - 1, 26)
        letters = chr(ord("A") + rem) + letters
    return letters


def parse_ref(text):
    m = REF_RE.match(text.strip().upper())
    if not m:
        raise RefError(f"bad reference: {text!r}")
    abs_col, letters, abs_row, digits = m.groups()
    col, row = col_to_index(letters), int(digits)
    if not (0 <= col < MAX_COLS and 1 <= row <= MAX_ROWS):
        raise RefError(f"reference out of bounds: {text!r}")
    return Ref(col, row, abs_col == "$", abs_row == "$")


def format_ref(ref, keep_absolute=True):
    col = index_to_col(ref.col)
    if keep_absolute:
        return f"{'$' if ref.abs_col else ''}{col}{'$' if ref.abs_row else ''}{ref.row}"
    return f"{col}{ref.row}"


def normalize(text):
    """Canonical key for a cell: '$a$1' -> 'A1'."""
    return format_ref(parse_ref(text), keep_absolute=False)


def expand_range(start, end):
    """All cells in the rectangle start:end (inclusive), row by row."""
    a, b = parse_ref(start), parse_ref(end)
    c1, c2 = sorted((a.col, b.col))
    r1, r2 = sorted((a.row, b.row))
    return [format_ref(Ref(c, r, False, False), keep_absolute=False)
            for r in range(r1, r2 + 1)
            for c in range(c1, c2 + 1)]


def shift_ref(text, dcol, drow):
    """Move a reference by (dcol, drow), leaving absolute parts alone.

    Returns None when the shifted reference falls off the sheet.
    """
    r = parse_ref(text)
    col = r.col if r.abs_col else r.col + dcol
    row = r.row if r.abs_row else r.row + drow
    if not (0 <= col < MAX_COLS and 1 <= row <= MAX_ROWS):
        return None
    return format_ref(Ref(col, row, r.abs_col, r.abs_row))
