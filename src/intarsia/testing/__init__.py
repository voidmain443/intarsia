"""Helpers for testing code built on intarsia.

* :func:`assert_log_equal` and :func:`assert_table_equal` fail with a message that says
  *what* differs.
* :mod:`intarsia.testing.strategies` provides Hypothesis strategies (``event_logs()``,
  ``traces()``, ``process_trees()``). It needs the ``hypothesis`` package and is therefore
  imported only on access: ``from intarsia.testing import strategies as ist``.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from intarsia.core.log import EventLog
from intarsia.core.options import check_range
from intarsia.core.table import Table, _columns_equal

if TYPE_CHECKING:
    from intarsia.testing import strategies as strategies

__all__ = ["assert_log_equal", "assert_table_equal", "strategies"]


def __dir__() -> list[str]:
    return list(__all__)


def __getattr__(name: str) -> Any:
    if name == "strategies":
        return importlib.import_module("intarsia.testing.strategies")
    raise AttributeError(f"module 'intarsia.testing' has no attribute {name!r}")


def _first_difference(a: NDArray[Any], b: NDArray[Any]) -> str:
    if a.shape != b.shape:
        return f"lengths differ: {a.shape[0]} vs {b.shape[0]}"
    if a.dtype.kind != b.dtype.kind:
        return f"dtypes differ: {a.dtype} vs {b.dtype}"
    for i, (x, y) in enumerate(zip(a.tolist(), b.tolist(), strict=True)):
        if x != y and not (x != x and y != y):
            return f"first difference at index {i}: {x!r} vs {y!r}"
    return "values differ"


def assert_log_equal(actual: EventLog, expected: EventLog, /) -> None:
    """Assert that two event logs are equal (:meth:`EventLog.equals`).

    Raises
    ------
    AssertionError
        With the first difference found: roles, columns, case ids, traces or a column.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.testing import assert_log_equal
    >>> assert_log_equal(ia.EventLog.from_text("ab, a"), ia.EventLog.from_traces(["ab", "a"]))
    >>> assert_log_equal(ia.EventLog.from_text("ab"), ia.EventLog.from_text("ac"))
    Traceback (most recent call last):
        ...
    AssertionError: event logs differ: activities ('a', 'b') vs ('a', 'c')
    """
    __tracebackhide__ = True
    for name, value in (("actual", actual), ("expected", expected)):
        if not isinstance(value, EventLog):
            raise AssertionError(f"{name} is not an EventLog but {type(value).__name__}")
    if actual.equals(expected):
        return
    problem = "values differ"
    if actual.roles != expected.roles:
        problem = f"roles {actual.roles} vs {expected.roles}"
    elif set(actual.columns) != set(expected.columns):
        problem = f"columns {sorted(actual.columns)} vs {sorted(expected.columns)}"
    elif set(actual.case_columns) != set(expected.case_columns):
        problem = (
            f"case attributes {sorted(actual.case_columns)} vs {sorted(expected.case_columns)}"
        )
    elif actual.n_cases != expected.n_cases or actual.n_events != expected.n_events:
        problem = (
            f"{actual.n_cases} cases / {actual.n_events} events vs "
            f"{expected.n_cases} cases / {expected.n_events} events"
        )
    elif actual.case_ids.tolist() != expected.case_ids.tolist() or (
        actual.case_ids.dtype.kind != expected.case_ids.dtype.kind
    ):
        problem = "case ids: " + _first_difference(actual.case_ids, expected.case_ids)
    elif actual.activities != expected.activities:
        problem = f"activities {actual.activities} vs {expected.activities}"
    elif actual.to_traces() != expected.to_traces():
        for i, (x, y) in enumerate(zip(actual.to_traces(), expected.to_traces(), strict=True)):
            if x != y:
                problem = f"trace of case {actual.case_ids[i]!r}: {x} vs {y}"
                break
    else:
        for name in actual.columns:
            a, b = actual[name], expected[name]
            if a.dtype.kind != b.dtype.kind or not np.array_equal(
                a, b, equal_nan=a.dtype.kind in "fMm"
            ):
                problem = f"column {name!r}: {_first_difference(a, b)}"
                break
        else:
            for name in actual.case_columns:
                a, b = actual.case_attr(name), expected.case_attr(name)
                if a.dtype.kind != b.dtype.kind or a.tolist() != b.tolist():
                    problem = f"case attribute {name!r}: {_first_difference(a, b)}"
                    break
    raise AssertionError(f"event logs differ: {problem}")


def assert_table_equal(
    actual: Table,
    expected: Table,
    /,
    *,
    rtol: float = 1e-9,
    atol: float = 0.0,
    check_column_order: bool = True,
    check_row_order: bool = True,
    check_units: bool = False,
) -> None:
    """Assert that two tables are equal.

    Parameters
    ----------
    actual, expected
        The tables to compare.
    rtol, atol
        Tolerances for float columns (``numpy.allclose``; ``nan`` equals ``nan``).
    check_column_order
        If false, columns may come in any order.
    check_row_order
        If false, both tables are sorted by all their columns before comparing.
    check_units
        If true, the units of the columns (``table.units``) must be the same too. They
        are ignored by default, as they are by ``==``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.testing import assert_table_equal
    >>> a = ia.Table({"k": ["x", "y"], "v": [1.0, 2.0]})
    >>> assert_table_equal(a, ia.Table({"k": ["y", "x"], "v": [2.0, 1.0]}), check_row_order=False)
    >>> assert_table_equal(a, ia.Table({"k": ["x", "y"], "v": [1.0, 2.5]}))
    Traceback (most recent call last):
        ...
    AssertionError: tables differ in column 'v': first difference at index 1: 2.0 vs 2.5
    """
    __tracebackhide__ = True
    check_range(rtol, "rtol", low=0, where="assert_table_equal()")
    check_range(atol, "atol", low=0, where="assert_table_equal()")
    for name, value in (("actual", actual), ("expected", expected)):
        if not isinstance(value, Table):
            raise AssertionError(f"{name} is not a Table but {type(value).__name__}")
    same_names = (
        actual.columns == expected.columns
        if check_column_order
        else sorted(actual.columns) == sorted(expected.columns)
    )
    if not same_names:
        raise AssertionError(f"tables differ: columns {actual.columns} vs {expected.columns}")
    if actual.n_rows != expected.n_rows:
        raise AssertionError(f"tables differ: {actual.n_rows} rows vs {expected.n_rows} rows")
    if check_units and dict(actual.units) != dict(expected.units):
        raise AssertionError(f"tables differ: units {dict(actual.units)} vs {dict(expected.units)}")
    if not check_row_order and actual.n_columns:
        keys = sorted(actual.columns)
        actual, expected = actual.sort(keys), expected.sort(keys)
    for name in actual.columns:
        a, b = actual[name], expected[name]
        if not _columns_equal(a, b, rtol, atol):
            raise AssertionError(f"tables differ in column {name!r}: {_first_difference(a, b)}")
