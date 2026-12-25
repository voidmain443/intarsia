"""intarsia.testing: assertions and Hypothesis strategies."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import intarsia as ia
from intarsia.testing import assert_log_equal, assert_table_equal
from intarsia.testing import strategies as ist


def test_assert_log_equal_passes_on_equal_logs() -> None:
    log = ia.datasets.request_handling()
    assert_log_equal(log, ia.datasets.request_handling())
    assert_log_equal(ia.EventLog.from_traces([]), ia.EventLog.from_text(""))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda lg: lg.with_roles(resource=None), "roles"),
        (lambda lg: lg.with_column("extra", lg["cost"]), "columns"),
        (lambda lg: lg.drop_columns("tier"), "case attributes"),
        (lambda lg: lg.head(3), "3 cases / 19 events vs 6 cases / 42 events"),
        (lambda lg: lg.map_activities({"decide": "Decide"}), "activities"),
        (
            lambda lg: lg.with_column("cost", lg["cost"] + (lg.positions == 2)),
            "column 'cost': first difference at index 2: 101 vs 100",
        ),
        (
            lambda lg: lg.with_column("cost", lg["cost"].astype(float)),
            "column 'cost': dtypes differ",
        ),
        (
            lambda lg: lg.with_case_attr("tier", ["x"] * 6),
            "case attribute 'tier': first difference at index 0: 'x' vs 'standard'",
        ),
        (
            lambda lg: lg.with_column("timestamp", lg.timestamps + np.timedelta64(1, "s")),
            "column 'timestamp'",
        ),
    ],
)
def test_assert_log_equal_says_what_differs(change: object, message: str) -> None:
    log = ia.datasets.request_handling()
    with pytest.raises(AssertionError, match=f"event logs differ: {message}"):
        assert_log_equal(change(log), log)  # type: ignore[operator]


def test_assert_log_equal_other_differences() -> None:
    a = ia.EventLog.from_traces(["ab", "ba"])
    with pytest.raises(AssertionError, match=r"trace of case np.int64\(1\)|trace of case 1"):
        assert_log_equal(a, ia.EventLog.from_traces(["ab", "ab"]))
    with pytest.raises(AssertionError, match="case ids: first difference at index 1: 1 vs 5"):
        assert_log_equal(a, ia.EventLog.from_traces(["ab", "ba"], case_ids=[0, 5]))
    with pytest.raises(AssertionError, match="case ids: dtypes differ"):
        assert_log_equal(a, ia.EventLog.from_traces(["ab", "ba"], case_ids=["0", "1"]))
    with pytest.raises(AssertionError, match="expected is not an EventLog but list"):
        assert_log_equal(a, [])  # type: ignore[arg-type]


def test_assert_table_equal() -> None:
    a = ia.Table({"k": ["x", "y"], "v": [1.0, 2.0], "t": [("a",), ("b", "c")]})
    assert_table_equal(a, ia.Table(a.to_dict()))
    assert_table_equal(a, a.with_column("v", [1.0 + 1e-12, 2.0]))
    assert_table_equal(a, a.select("v", "t", "k"), check_column_order=False)
    assert_table_equal(a, a.take([1, 0]), check_row_order=False)
    assert_table_equal(a.with_column("v", [1.01, 2.0]), a, rtol=0.1)
    assert_table_equal(ia.Table(), ia.Table())
    with pytest.raises(AssertionError, match=r"columns \('k', 'v', 't'\) vs \('v', 't', 'k'\)"):
        assert_table_equal(a, a.select("v", "t", "k"))
    with pytest.raises(AssertionError, match="2 rows vs 1 rows"):
        assert_table_equal(a, a.head(1))
    with pytest.raises(AssertionError, match="column 'k': first difference at index 0: 'x' vs 'y'"):
        assert_table_equal(a, a.take([1, 0]))
    with pytest.raises(AssertionError, match="column 'v': first difference at index 0"):
        assert_table_equal(a.with_column("v", [1.01, 2.0]), a)
    with pytest.raises(AssertionError, match=r"column 't'.*\('b', 'c'\) vs \('b',\)"):
        assert_table_equal(a, a.with_column("t", [("a",), ("b",)]))
    with pytest.raises(AssertionError, match="actual is not a Table"):
        assert_table_equal({}, a)  # type: ignore[arg-type]
    nan = ia.Table({"v": [np.nan, 1.0]})
    assert_table_equal(nan, ia.Table({"v": [np.nan, 1.0]}))


def test_strategies_module_is_lazy() -> None:
    import subprocess

    code = (
        "import sys, intarsia.testing\n"
        "assert 'hypothesis' not in sys.modules\n"
        "from intarsia.testing import strategies\n"
        "assert 'hypothesis' not in sys.modules  # loaded on first use, not on import\n"
        "strategies.event_logs()\n"
        "assert 'hypothesis' in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    with pytest.raises(AttributeError):
        ia.testing.nope


@given(ist.traces(activities=["x", "y"], min_length=2, max_length=4))
def test_traces_strategy(trace: tuple[str, ...]) -> None:
    assert isinstance(trace, tuple)
    assert 2 <= len(trace) <= 4
    assert set(trace) <= {"x", "y"}


@given(ist.event_logs(min_cases=1, max_cases=4, max_length=3, activities=["x", "y", "z"]))
def test_event_logs_strategy_respects_bounds(log: ia.EventLog) -> None:
    assert isinstance(log, ia.EventLog)
    assert 1 <= log.n_cases <= 4
    assert log.case_lengths.min() >= 1
    assert log.case_lengths.max() <= 3
    assert set(log.activities) <= {"x", "y", "z"}
    assert log.case_ids.tolist() == list(range(log.n_cases))
    assert log.columns[:2] == ("case_id", "activity")


@given(ist.event_logs(timestamps=True, attributes=True), ist.event_logs(timestamps=False))
def test_event_logs_strategy_options(timed: ia.EventLog, plain: ia.EventLog) -> None:
    assert timed.has_timestamps
    assert timed.columns == ("case_id", "activity", "timestamp", "amount")
    assert timed.case_columns == ("segment",)
    assert set(timed.case_attr("segment").tolist()) <= {"x", "y"}
    assert not plain.has_timestamps
    assert plain.case_columns == ()


def test_event_logs_strategy_covers_the_interesting_cases() -> None:
    seen = {"empty": False, "timed": False, "untimed": False, "ties": False, "single": False}

    # 500 examples: the 60 of the test profile can miss the rare cases (ties), depending on the seed.
    @settings(max_examples=500)
    @given(ist.event_logs())
    def explore(log: ia.EventLog) -> None:
        seen["empty"] |= log.n_cases == 0
        seen["timed"] |= log.has_timestamps
        seen["untimed"] |= not log.has_timestamps
        seen["single"] |= bool(log.n_cases) and bool((log.case_lengths == 1).any())
        if log.has_timestamps and log.n_events > 1:
            same = log.case_index[1:] == log.case_index[:-1]
            seen["ties"] |= bool((np.diff(log.timestamps)[same] == np.timedelta64(0, "ns")).any())

    explore()
    assert all(seen.values()), seen


def test_strategy_arguments_are_validated() -> None:
    with pytest.raises(ia.OptionError, match=r"event_logs\(\): option `min_length` must be") as bad:
        ist.event_logs(min_length=0)
    assert "at least 1" in str(bad.value)
    assert isinstance(bad.value, ValueError)  # OptionError is a ValueError too
    with pytest.raises(ia.OptionError, match="min_length"):
        ist.event_logs(min_length=-3)
    with pytest.raises(ia.PieceError, match="min_length"):
        ist.event_logs(min_length="2")  # type: ignore[arg-type]
    with pytest.raises(ia.PieceError, match="min_length"):
        ist.event_logs(min_length=True)
    assert isinstance(ist.event_logs(min_length=1), st.SearchStrategy)
    # what Hypothesis checks stays Hypothesis's error
    from hypothesis import find
    from hypothesis.errors import InvalidArgument

    for make in (
        lambda: ist.traces(min_length=-1),
        lambda: ist.traces(min_length=5, max_length=2),
        lambda: ist.event_logs(min_cases=5, max_cases=2),
        lambda: ist.event_logs(activities=[]),
        lambda: ist.process_trees(max_leaves=0),
    ):
        with pytest.raises(InvalidArgument):
            find(make(), lambda _: True)


def test_tolerances_of_assert_table_equal_are_validated() -> None:
    table = ia.Table({"a": [1.0, 2.0]})
    for option in ("rtol", "atol"):
        with pytest.raises(ia.OptionError, match=rf"assert_table_equal\(\): option `{option}`"):
            assert_table_equal(table, table, **{option: -1e-9})
        with pytest.raises(ia.OptionError, match=option):
            assert_table_equal(table, table, **{option: float("nan")})
        with pytest.raises(ia.PieceError, match=option):
            assert_table_equal(table, table, **{option: "tight"})
        assert_table_equal(table, table, **{option: 0})
        assert_table_equal(table, table, **{option: 0.5})
    assert isinstance(ist.process_trees(), st.SearchStrategy)
    assert ist.DEFAULT_ACTIVITIES == ("a", "b", "c", "d", "e")
