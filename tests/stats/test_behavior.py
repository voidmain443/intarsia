"""Funnels, conversion and time to action."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia import stats
from intarsia.testing import strategies as ist

TOY = ia.EventLog.from_text("view cart pay *2, view cart, view view, cart view")
STEPS = st.lists(st.sampled_from("abcde"), min_size=1, max_size=4)


def test_funnel_exact() -> None:
    table = stats.funnel(TOY, steps=["view", "cart", "pay"])
    assert table.to_dict() == {
        "step": [1, 2, 3], "activity": ["view", "cart", "pay"], "cases": [5, 3, 2],
        "step_conversion": [1.0, 0.6, 2 / 3], "conversion": [1.0, 0.6, 0.4], "drop_off": [0, 2, 1],
    }  # fmt: skip


def test_funnel_strict_alternatives_and_unknown_steps() -> None:
    log = ia.EventLog.from_text("axb, ab, ay")
    assert stats.funnel(log, steps=["a", "b"])["cases"].tolist() == [3, 2]
    assert stats.funnel(log, steps=["a", "b"], strict=True)["cases"].tolist() == [3, 1]
    either = stats.funnel(log, steps=["a", ("b", "y")])
    assert either["cases"].tolist() == [3, 3]
    assert either["activity"].tolist() == ["a", "b | y"]
    with pytest.warns(ia.MissingActivityWarning, match=r"funnel\(\).*'zzz'"):
        ghost = stats.funnel(log, steps=["zzz", "b"])
    assert ghost["cases"].tolist() == [0, 0]
    assert np.isnan(ghost["conversion"]).all()


def test_repeated_step_needs_two_occurrences() -> None:
    log = ia.EventLog.from_text("a, aa, aba")
    assert stats.funnel(log, steps=["a", "a"])["cases"].tolist() == [3, 2]


def visits() -> ia.EventLog:
    """One user views, comes back 100 minutes later and buys within 5 minutes."""
    return ia.EventLog.from_records(
        [
            (1, "view", "2024-01-01 09:00"),
            (1, "view", "2024-01-01 10:40"),
            (1, "pay", "2024-01-01 10:45"),
        ],
        columns=["case_id", "activity", "timestamp"],
    )


def test_window_applies_to_every_possible_start() -> None:
    table = stats.funnel(visits(), steps=["view", "pay"], within="10min")
    assert table["cases"].tolist() == [1, 1]
    assert table["median_from_previous"].tolist() == [0.0, 300.0]
    assert table["median_from_start"].tolist() == [0.0, 300.0]
    assert stats.conversion(visits(), start="view", goal="pay", within="4min") == 0
    assert stats.conversion(visits(), start="view", goal="pay", within="5min") == 1  # inclusive


def brute_reached(trace: ia.Trace, steps: list[str], strict: bool, limit: float) -> int:
    """Deepest step by trying every combination of events."""
    labels, ts = trace.activities, trace.timestamps
    for depth in range(len(steps), 0, -1):
        for chosen in combinations(range(len(labels)), depth):
            seconds = float((ts[chosen[-1]] - ts[chosen[0]]) / np.timedelta64(1, "s"))
            adjacent = chosen[-1] - chosen[0] == depth - 1
            if (
                [labels[i] for i in chosen] == steps[:depth]
                and seconds <= limit
                and (adjacent or not strict)
            ):
                return depth
    return 0


@given(
    ist.event_logs(timestamps=True, activities="abc"),
    st.lists(st.sampled_from("abc"), min_size=1, max_size=4),
    st.booleans(),
    st.integers(0, 200_000) | st.none(),
)
def test_funnel_matches_brute_force(
    log: ia.EventLog, steps: list[str], strict: bool, within: int | None
) -> None:
    limit = float("inf") if within is None else within
    depth = [brute_reached(t, steps, strict, limit) for t in log]
    with ia.ignore_missing_activities():
        table = stats.funnel(log, steps=steps, strict=strict, within=within)
    assert table["cases"].tolist() == [sum(d > k for d in depth) for k in range(len(steps))]


@given(ist.event_logs(), STEPS)
def test_funnel_counts_never_increase(log: ia.EventLog, steps: list[str]) -> None:
    with ia.ignore_missing_activities():
        table = stats.funnel(log, steps=steps)
        strict = stats.funnel(log, steps=steps, strict=True)
    assert (np.diff(table["cases"]) <= 0).all()
    assert (table["drop_off"] >= 0).all()
    assert (strict["cases"] <= table["cases"]).all()


def test_funnel_errors() -> None:
    with pytest.raises(ia.MissingRoleError, match="timestamp"):
        stats.funnel(TOY, steps=["view"], within="1h")
    with pytest.raises(ia.PieceError, match="list of activities"):
        stats.funnel(TOY, steps="view")
    with pytest.raises(ia.OptionError, match="at least one"):
        stats.funnel(TOY, steps=[])
    with pytest.raises(ia.OptionError, match="non-negative"):
        stats.funnel(visits(), steps=["view"], within=-1)


def test_conversion_and_drop_off() -> None:
    assert stats.conversion(TOY, start="view", goal="pay") == 0.4
    assert stats.drop_off(TOY, goal="pay").to_dict() == {
        "activity": ["view", "cart"], "cases": [2, 1], "share": [2 / 3, 1 / 3],
    }  # fmt: skip
    assert stats.drop_off(TOY, goal=["pay", "view"]).n_rows == 0
    assert stats.reaches(TOY, activity="pay").tolist() == [True, True, False, False, False]


@given(ist.event_logs(timestamps=True, activities="abc"))
def test_time_between_matches_brute_force(log: ia.EventLog) -> None:
    for how in ("first", "last", "shortest", "longest"):
        expected = []
        for trace in log:
            ts = trace.timestamps.astype(np.int64) / 1e9
            labels = trace.activities
            pairs = [
                (i, j)
                for i, j in combinations(range(len(labels)), 2)
                if labels[i] == "a" and labels[j] == "b"
            ]
            if not pairs:
                expected.append(np.nan)
                continue
            first = min(i for i, _ in pairs)
            last = max(j for _, j in pairs)
            i, j = {
                "first": (first, min(j for i, j in pairs if i == first)),
                "last": (max(i for i, j in pairs if j == last), last),
                "longest": (first, last),
                "shortest": min(pairs, key=lambda p: ts[p[1]] - ts[p[0]]),
            }[how]
            expected.append(ts[j] - ts[i])
        with ia.ignore_missing_activities():
            got = stats.time_between(log, source="a", target="b", occurrence=how)
        np.testing.assert_allclose(got, np.array(expected, dtype=float), atol=1e-5)


def test_empty_logs() -> None:
    empty = visits().head(0)
    with ia.ignore_missing_activities():
        assert stats.funnel(empty, steps=["a", "b"], within="1h")["cases"].tolist() == [0, 0]
        assert stats.time_between(empty, source="a", target="b").shape == (0,)
        assert stats.reaches(empty, activity="a").shape == (0,)
        assert stats.drop_off(empty, goal="a").n_rows == 0


@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("funnel", {"steps": ["view", ("pay", "pya")]}),
        ("conversion", {"start": "view", "goal": "pya"}),
        ("time_between", {"source": "view", "target": "pya"}),
        ("reaches", {"activity": "pya"}),
        ("drop_off", {"goal": ["pay", "pya"]}),
        ("transition_times", {"source": "pya", "target": "view"}),
    ],
)
def test_unknown_activities_warn_once_and_name_the_function(
    name: str, options: dict[str, Any]
) -> None:
    with pytest.warns(ia.MissingActivityWarning) as caught:
        getattr(stats, name)(visits(), **options)
    assert len(caught) == 1
    message = str(caught[0].message)
    assert message.startswith(f"{name}(): activity 'pya' does not occur")
    assert "Did you mean 'pay'?" in message
    assert caught[0].filename == __file__  # points at the caller


def test_arrays_are_read_only() -> None:
    log = visits()
    for how in ("first", "shortest"):
        assert not stats.time_between(
            log, source="view", target="pay", occurrence=how
        ).flags.writeable
    for array in (
        stats.reaches(log, activity="pay"),
        stats.case_durations(log),
        stats.case_lengths(log),
        stats.weekday_hour_matrix(log),
    ):
        assert not array.flags.writeable
    assert np.array(log.case_durations()).tolist() == stats.case_durations(log).tolist()


def test_statistics_work_in_pipelines() -> None:
    flow = ia.filters.top_variants(k=1) | stats.funnel(steps=["view", "pay"])
    assert flow(TOY)["cases"].tolist() == [2, 2]
    assert flow.get_params() == {"top_variants.k": 1, "funnel.steps": ["view", "pay"]}
