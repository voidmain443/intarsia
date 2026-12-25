"""Values that are numbers are stored as numbers, whatever subclass they come in."""

from __future__ import annotations

import enum
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia.core import as_column, format_cell, plain_scalars


class Score(float):
    """A float that carries details, like ``intarsia.conform.Precision``."""

    details: str = "kept on the value, not in the column"

    def __repr__(self) -> str:
        return f"Score({float(self)})"


class Level(enum.IntEnum):
    LOW = 1
    HIGH = 2


class Flag(enum.IntFlag):
    A = 1
    B = 2


class Label(str):
    pass


class Color(enum.StrEnum):
    RED = "red"


class Shape(str, enum.Enum):  # noqa: UP042 - str(Shape.BOX) is 'Shape.BOX', its value is 'box'
    BOX = "box"


def _same(got: np.ndarray[Any, Any], plain: list[Any]) -> None:
    want = as_column(plain)
    assert got.dtype == want.dtype, (got.dtype, want.dtype)
    assert got.tolist() == want.tolist() or (
        got.dtype.kind == "f" and np.allclose(got, want, equal_nan=True)
    )
    assert [type(c) for c in got.tolist()] == [type(c) for c in want.tolist()]


CASES: list[tuple[str, list[Any], list[Any], str]] = [
    ("float subclass", [Score(0.5), Score(0.25)], [0.5, 0.25], "f"),
    ("float subclass and float", [Score(0.5), 0.25], [0.5, 0.25], "f"),
    ("float subclass and int", [Score(0.5), 2], [0.5, 2], "f"),
    ("float subclass and bool", [Score(0.5), True], [0.5, True], "f"),
    ("float subclass and numpy", [Score(0.5), np.float64(2)], [0.5, np.float64(2)], "f"),
    ("float subclass and None", [Score(0.5), None], [0.5, None], "O"),
    ("float subclass, nan", [Score("nan"), Score(1.0)], [float("nan"), 1.0], "f"),
    ("IntEnum", [Level.LOW, Level.HIGH], [1, 2], "i"),
    ("IntEnum and int", [Level.LOW, 3], [1, 3], "i"),
    ("IntEnum and bool", [Level.HIGH, True], [2, True], "i"),
    ("IntEnum and float", [Level.LOW, 2.5], [1, 2.5], "f"),
    ("IntEnum and None", [Level.LOW, None], [1, None], "O"),
    ("IntFlag", [Flag.A, Flag.A | Flag.B], [1, 3], "i"),
    ("both subclasses", [Score(0.5), Level.LOW], [0.5, 1], "f"),
    ("str subclass", [Label("a"), "b"], ["a", "b"], "U"),
    ("StrEnum", [Color.RED, "blue"], ["red", "blue"], "U"),
    ("str mixin enum", [Shape.BOX, "x"], ["box", "x"], "U"),
    ("str subclass and None", [Label("a"), None], ["a", None], "O"),
    # unchanged behavior of the plain types: the bool trap
    ("bool", [True, False], [True, False], "b"),
    ("bool and int", [True, 2], [True, 2], "i"),
    ("bool and float", [True, 2.5], [True, 2.5], "f"),
    ("bool and None", [True, None], [True, None], "O"),
    ("int", [1, 2], [1, 2], "i"),
    ("int and float", [1, 2.5], [1, 2.5], "f"),
    ("float and None", [0.5, None], [0.5, None], "O"),
    ("numpy scalars", [np.float64(1), np.int64(2)], [np.float64(1), np.int64(2)], "f"),
    ("str and int", ["a", 1], ["a", 1], "O"),
]


@pytest.mark.parametrize(
    ("values", "plain", "kind"), [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_a_column_of_subclass_values_is_the_column_of_the_plain_values(
    values: list[Any], plain: list[Any], kind: str
) -> None:
    for container in (list, tuple, iter):
        got = as_column(container(values))
        assert got.dtype.kind == kind, got.dtype
        _same(got, plain)
        for cell in got.tolist():
            assert type(cell) in (int, float, bool, str, type(None)), type(cell)
    _same(ia.Table({"x": values})["x"], plain)
    _same(ia.Table({"n": [0, 1]}).with_column("x", values)["x"], plain)
    _same(ia.Table.from_records([{"x": v} for v in values])["x"], plain)
    log = ia.EventLog.from_columns({"case_id": [1, 2], "activity": ["a", "b"], "x": values})
    _same(log["x"], plain)
    built = ia.EventLog.from_records(
        [{"case_id": i, "activity": "a", "x": v} for i, v in enumerate(values)]
    )
    _same(built["x"], plain)
    _same(log.with_column("y", values)["y"], plain)
    _same(log.with_case_attr("z", values).case_attr("z"), plain)


def test_bool_stays_bool() -> None:
    assert as_column([True, False]).dtype == np.bool_
    assert as_column([True, False]).tolist() == [True, False]
    assert as_column([np.True_, np.False_]).dtype == np.bool_
    assert as_column([True, 2]).tolist() == [1, 2]  # as before: a mix is a column of integers
    assert plain_scalars([True, 1])[0] == [True, 1]
    assert [type(v) for v in plain_scalars([True, Level.LOW])[0]] == [bool, int]


def test_plain_scalars() -> None:
    values = [0.5, 1, "a", True, None, np.float64(2)]
    same, types = plain_scalars(values)
    assert same is values  # nothing to change: no copy
    assert types == {float, int, str, bool, type(None), np.float64}
    changed, types = plain_scalars((Score(0.5), Level.HIGH, Shape.BOX, Color.RED, Label("q")))
    assert changed == [0.5, 2, "box", "red", "q"]
    assert [type(v) for v in changed] == [float, int, str, str, str]
    assert types == {float, int, str}
    assert plain_scalars([]) == ([], set())


def test_the_numeric_column_works_like_any_other() -> None:
    table = ia.Table(
        {"model": ["a", "b", "c"], "precision": [Score(0.5), Score(0.875), Score(0.25)]},
        units={"precision": "share"},
    )
    assert table["precision"].dtype == np.float64
    assert table.sort("precision")["model"].tolist() == ["c", "a", "b"]
    assert float(table["precision"].mean()) == pytest.approx(0.5416666)
    assert "87.5%" in table.to_text()
    assert table.to_records()[1] == {"model": "b", "precision": 0.875}
    assert type(table.to_records()[1]["precision"]) is float
    assert "Score" not in table.to_csv()
    assert table.to_csv().splitlines()[1] == "a,0.5"


def test_case_ids_and_activities_of_subclass_values() -> None:
    log = ia.EventLog.from_columns(
        {
            "case_id": [Level.HIGH, Level.LOW, Level.LOW],
            "activity": [Shape.BOX, Color.RED, Label("q")],
        }
    )
    assert log.case_ids.dtype == np.int64
    assert log.case_ids.tolist() == [1, 2]
    assert log.activities == ("box", "q", "red")  # the value, not 'Shape.BOX'
    assert all(type(a) is str for a in log.activities)
    whole = ia.EventLog.from_columns({"case_id": [Score(2.0), Score(1.0)], "activity": ["a", "b"]})
    assert whole.case_ids.dtype == np.int64
    plain = ia.EventLog.from_columns({"case_id": [2.0, 1.0], "activity": ["a", "b"]})
    assert whole.equals(plain)


def test_timestamps_given_as_number_subclasses() -> None:
    stamps = ia.to_datetime64([Level.LOW, Level.HIGH], unit="s")
    assert [str(s) for s in stamps] == [
        "1970-01-01T00:00:01.000000000",
        "1970-01-01T00:00:02.000000000",
    ]
    assert (
        ia.to_datetime64([Score(1.5), 2], unit="s").tolist()
        == ia.to_datetime64([1.5, 2], unit="s").tolist()
    )


def test_cells_are_formatted_as_the_numbers_they_are() -> None:
    assert format_cell(Score(0.123456789)) == format_cell(0.123456789)
    assert format_cell(Level.HIGH) == format_cell(2)
    assert format_cell(Label("a")) == "a"
    assert format_cell(True) == "True"


def test_integers_beyond_int64_stay_exact_in_a_column() -> None:
    big = 2**63 + 1
    column = as_column([big, 1])
    assert column.dtype == np.uint64
    assert column.tolist() == [big, 1]
    assert as_column([2**64 - 1, 0]).dtype == np.uint64
    huge = as_column([2**70 + 1, 1])
    assert huge.dtype == object
    assert huge.tolist() == [2**70 + 1, 1]
    mixed = as_column([big, -1])
    assert mixed.dtype == object
    assert mixed.tolist() == [big, -1]
    assert as_column([2**63 - 1, -(2**63)]).dtype == np.int64
    assert ia.Table({"x": [big, 1]})["x"].tolist() == [big, 1]


def test_python_numbers_next_to_numpy_numbers_are_a_numeric_column() -> None:
    assert as_column([0.5, np.float64(2)]).dtype == np.float64
    assert as_column([1, np.int64(2)]).dtype == np.int64
    assert as_column([True, np.bool_(False)]).dtype == np.bool_
    assert as_column([1, np.float32(0.5)]).dtype.kind == "f"
    assert as_column([1, np.datetime64("2024-01-01")]).dtype == object  # not numbers
    assert as_column([1, np.str_("a")]).dtype == object
