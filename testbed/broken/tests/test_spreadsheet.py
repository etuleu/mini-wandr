"""Behavioral tests for the mini spreadsheet. Run with: python -m pytest -q"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import coords  # noqa: E402
from sheet import Sheet  # noqa: E402


@pytest.fixture
def s():
    return Sheet()


# ---- coords ----------------------------------------------------------------
def test_col_to_index_single_letters():
    assert coords.col_to_index("A") == 0
    assert coords.col_to_index("Z") == 25


def test_col_to_index_multi_letters():
    assert coords.col_to_index("AA") == 26
    assert coords.col_to_index("AZ") == 51
    assert coords.col_to_index("BA") == 52


def test_parse_ref_absolute_markers():
    r = coords.parse_ref("$B$3")
    assert (r.col, r.row, r.abs_col, r.abs_row) == (1, 3, True, True)
    assert coords.normalize("$b$3") == "B3"


def test_expand_range_is_inclusive():
    assert coords.expand_range("A1", "B2") == ["A1", "B1", "A2", "B2"]
    assert coords.expand_range("C3", "C3") == ["C3"]


def test_shift_ref_relative_and_absolute():
    assert coords.shift_ref("A1", 1, 2) == "B3"
    assert coords.shift_ref("$A$1", 5, 5) == "$A$1"


def test_shift_ref_mixed():
    assert coords.shift_ref("$A1", 2, 3) == "$A4"
    assert coords.shift_ref("A$1", 2, 3) == "C$1"


# ---- literals & arithmetic -------------------------------------------------
def test_literals(s):
    s.set("A1", "42")
    s.set("A2", "hello")
    s.set("A3", 2.5)
    assert s.get("A1") == 42
    assert s.get("A2") == "hello"
    assert s.get("A3") == 2.5
    assert s.get("Z9") is None


def test_precedence(s):
    s.set("A1", "=1+2*3")
    s.set("A2", "=(1+2)*3")
    s.set("A3", "=2^3^2")
    assert s.get("A1") == 7
    assert s.get("A2") == 9
    assert s.get("A3") == 512


def test_subtraction_is_left_associative(s):
    s.set("A1", "=10-3-2")
    s.set("A2", "=10-2+3")
    assert s.get("A1") == 5
    assert s.get("A2") == 11


def test_unary_minus(s):
    s.set("A1", "=-2^2")
    s.set("A2", "=2*-3")
    s.set("A3", "=--4")
    assert s.get("A1") == -4
    assert s.get("A2") == -6
    assert s.get("A3") == 4


def test_division_by_zero(s):
    s.set("A1", "=1/0")
    assert s.get("A1") == "#DIV/0!"


def test_error_propagates_from_left(s):
    s.set("A1", "=1/0")
    s.set("B1", "=A1+1")
    assert s.get("B1") == "#DIV/0!"


def test_error_propagates_from_right(s):
    s.set("A1", "=1/0")
    s.set("B1", "=1+A1")
    assert s.get("B1") == "#DIV/0!"


def test_text_coercion(s):
    s.set("A1", '="5"+1')
    s.set("A2", '="abc"+1')
    s.set("A3", "=B9+1")
    assert s.get("A1") == 6
    assert s.get("A2") == "#VALUE!"
    assert s.get("A3") == 1


def test_concat_formats_numbers(s):
    s.set("A1", "3")
    s.set("B1", '=A1&" items"')
    s.set("C1", '="x"&2.5')
    assert s.get("B1") == "3 items"
    assert s.get("C1") == "x2.5"


def test_less_equal_comparison(s):
    s.set("A1", "4")
    s.set("B1", '=IF(A1<=5,"low","high")')
    s.set("C1", "=A1>=4")
    assert s.get("B1") == "low"
    assert s.get("C1") is True


def test_not_equal(s):
    s.set("A1", "1")
    s.set("B1", "2")
    s.set("C1", "=A1<>B1")
    assert s.get("C1") is True


def test_unknown_function(s):
    s.set("A1", "=NOPE(1)")
    assert s.get("A1") == "#NAME?"


def test_parse_error_is_name_error(s):
    s.set("A1", "=1+")
    assert s.get("A1") == "#NAME?"


# ---- functions -------------------------------------------------------------
def test_sum_range(s):
    for i, v in enumerate([1, 2, 3], start=1):
        s.set(f"A{i}", v)
    s.set("B1", "=SUM(A1:A3)")
    assert s.get("B1") == 6


def test_avg_skips_text_and_blanks(s):
    s.set("A1", 2)
    s.set("A2", "x")
    s.set("A3", 4)
    s.set("A5", 6)
    s.set("B1", "=AVG(A1:A5)")
    assert s.get("B1") == 4


def test_avg_of_empty_range_is_div0(s):
    s.set("A1", "=AVG(B1:B3)")
    assert s.get("A1") == "#DIV/0!"


def test_min_max_scalars(s):
    s.set("A1", "=MIN(3,1,2)")
    s.set("A2", "=MAX(3,1,2)")
    assert s.get("A1") == 1
    assert s.get("A2") == 3


def test_if_only_evaluates_chosen_branch(s):
    s.set("A1", 0)
    s.set("B1", "=IF(A1=0,0,1/A1)")
    assert s.get("B1") == 0


def test_sum_propagates_errors(s):
    s.set("A1", 1)
    s.set("A2", "=1/0")
    s.set("B1", "=SUM(A1:A2)")
    assert s.get("B1") == "#DIV/0!"


# ---- recalculation & cycles ------------------------------------------------
def test_chain_recalculates_in_order(s):
    s.set("A1", 1)
    s.set("B1", "=A1*2")
    s.set("C1", "=B1+1")
    s.set("A1", 5)
    assert s.get("B1") == 10
    assert s.get("C1") == 11


def test_range_dependency_updates(s):
    for i in (1, 2, 3):
        s.set(f"A{i}", 1)
    s.set("B1", "=SUM(A1:A3)")
    s.set("A3", 10)
    assert s.get("B1") == 12


def test_two_cell_cycle(s):
    s.set("A1", "=B1")
    s.set("B1", "=A1")
    assert s.get("A1") == "#CYCLE!"
    assert s.get("B1") == "#CYCLE!"


def test_self_reference_is_cycle(s):
    s.set("A1", "=A1+1")
    assert s.get("A1") == "#CYCLE!"


def test_cycle_clears_when_broken(s):
    s.set("A1", "=B1")
    s.set("B1", "=A1")
    s.set("B1", 3)
    assert s.get("A1") == 3


def test_no_phantom_cycle_after_overwrite(s):
    s.set("A1", "=B1")
    s.set("A1", 5)
    s.set("B1", "=A1")
    assert s.get("B1") == 5


# ---- copying & references ----------------------------------------------------
def test_copy_relative(s):
    s.set("A1", 1)
    s.set("A2", 2)
    s.set("B1", "=A1*10")
    s.copy_cell("B1", "B2")
    assert s.get_raw("B2") == "=A2*10"
    assert s.get("B2") == 20


def test_copy_mixed_references(s):
    s.set("C1", "=$A1+A$1")
    s.copy_cell("C1", "D2")
    assert s.get_raw("D2") == "=$A2+B$1"


def test_copy_off_sheet_gives_ref_error(s):
    s.set("B2", "=A1")
    s.copy_cell("B2", "A1")
    assert s.get_raw("A1") == "=#REF!"
    assert s.get("A1") == "#REF!"


def test_multi_letter_columns(s):
    s.set("A1", 1)
    s.set("AA1", 7)
    s.set("B1", "=AA1+A1")
    assert s.get("B1") == 8
