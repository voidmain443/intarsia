"""Prefix logs, targets and splits against per-case Python."""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia import predict as ip
from intarsia.testing import assert_log_equal
from intarsia.testing import strategies as ist


def expects_absent_names(test: Any) -> Any:
    """Random logs may lack the activities the test asks for."""

    @functools.wraps(test)
    def run(*args: Any, **kwargs: Any) -> None:
        with ia.ignore_missing_activities():
            test(*args, **kwargs)

    return run


@given(ist.event_logs(attributes=True))
def test_prefix_log_is_every_true_prefix(log: ia.EventLog) -> None:
    made = ip.prefixes(log)
    assert made.n_cases == log.case_lengths.sum() == log.n_events
    traces = log.to_traces()
    expected = [t[:k] for t in traces for k in range(1, len(t) + 1)]
    assert made.to_traces() == expected
    assert made.case_ids.tolist() == list(range(len(expected)))
    assert made.case_attr("original_case").tolist() == log.case_ids[log.case_index].tolist()
    assert made.case_attr("prefix_length").tolist() == [len(t) for t in expected]
    for i, prefix in enumerate(made):
        whole = log.trace(case_id=made.case_attr("original_case")[i])
        for column in ("amount", *(["timestamp"] if log.has_timestamps else [])):
            assert prefix[column].tolist() == whole[column][: len(prefix)].tolist()
        assert prefix.attr("segment") == whole.attr("segment")


@given(ist.event_logs(), st.integers(1, 4), st.none() | st.integers(1, 6), st.integers(1, 3))
def test_prefix_options(log: ia.EventLog, low: int, high: int | None, every: int) -> None:
    made = ip.prefixes(log, min_length=low, max_length=high, every=every)
    assert made.to_traces() == [
        t[:k] for t in log.to_traces() for k in range(low, min(len(t), high or len(t)) + 1, every)
    ]


def test_prefix_errors() -> None:
    log = ia.EventLog.from_text("abc")
    with pytest.raises(ia.SchemaError, match="original_case"):
        ip.prefixes(ip.prefixes(log))
    for bad in ({"min_length": 0}, {"max_length": 0}, {"every": 1.5}):
        with pytest.raises((ia.OptionError, ia.PieceError)):
            ip.prefixes(log, **bad)
    edited = ip.prefixes(log).filter_events(np.array([True] * 5 + [False]))
    with pytest.raises(ia.SchemaError, match="changed after"):
        ip.encode(edited)


@given(ist.event_logs(timestamps=True), st.integers(1, 3))
@expects_absent_names
def test_labels_equal_brute_force(log: ia.EventLog, low: int) -> None:
    chosen = ip.prefixes(log, min_length=low)
    rows = {
        name: [] for name in ("next", "end", "time", "events", "gap", "b", "last", "long", "len")
    }
    keep = []
    for trace in log:
        names, at = trace.activities, trace.timestamps.astype("datetime64[ns]").astype(np.int64)
        n = len(names)
        for k in range(1, n + 1):
            keep.append(k >= low)
            rows["next"].append(names[k] if k < n else None)
            rows["end"].append(names[k] if k < n else "END")
            rows["time"].append((at[-1] - at[k - 1]) / 1e9)
            rows["events"].append(n - k)
            rows["gap"].append((at[k] - at[k - 1]) / 1e9 if k < n else None)
            rows["b"].append("b" in names)
            rows["last"].append(names[-1] in ("b", "c"))
            rows["long"].append((at[-1] - at[0]) / 1e9 > 86400)
            rows["len"].append(n > 3)
    found = {
        "next": ip.next_activity(),
        "end": ip.next_activity(end="END"),
        "time": ip.remaining_time(),
        "events": ip.remaining_events(),
        "gap": ip.time_to_next_event(),
        "b": ip.outcome(reaches="b"),
        "last": ip.outcome(ends_with=["b", "c"]),
        "long": ip.outcome(longer_than="1d"),
        "len": ip.outcome(predicate=lambda t: len(t) > 3),
    }
    for name, label in found.items():
        full = [None if v != v else v for v in label(log).tolist()]
        assert full == rows[name], name
        part = label.with_params(prefixes=chosen)(log).tolist()
        assert [None if v != v else v for v in part] == [
            v for v, k in zip(rows[name], keep, strict=True) if k
        ], name


@given(ist.event_logs(timestamps=True))
@expects_absent_names
def test_decided_prefixes_are_masked(log: ia.EventLog) -> None:
    expected = [
        None if "b" in t[:k] else "b" in t for t in log.to_traces() for k in range(1, len(t) + 1)
    ]
    assert ip.outcome(log, reaches="b", decided="mask").tolist() == expected
    slow = ip.outcome(log, longer_than="1d", decided="mask")
    elapsed = (log.timestamps - log.timestamps[log.offsets[:-1]][log.case_index]) / np.timedelta64(1, "s")  # fmt: skip
    long = (log.case_durations() > 86400)[log.case_index]
    assert slow.tolist() == [
        None if e > 86400 else x for e, x in zip(elapsed.tolist(), long.tolist(), strict=True)
    ]


def test_outcome_per_case_and_errors() -> None:
    log = ia.EventLog.from_text("abc, ax")
    assert ip.outcome(log, reaches="b", per="case").tolist() == [True, False]
    with pytest.warns(
        ia.MissingActivityWarning, match=r"outcome\(reaches=...\): activity 'nowhere'"
    ):
        assert ip.outcome(log, reaches="nowhere", per="case").tolist() == [False, False]
    with pytest.warns(ia.MissingActivityWarning, match="ends_with"):
        ip.outcome(log, ends_with=(name for name in ("c", "z")))
    for bad in (
        {},
        {"reaches": "a", "ends_with": "b"},
        {"reaches": "a", "decided": "x"},
        {"reaches": "a", "per": "x"},
        {"reaches": "a", "per": "case", "decided": "mask"},
    ):
        with pytest.raises(ia.OptionError):
            ip.outcome(log, **bad)
    with pytest.raises(ia.SchemaError, match="is an activity"):
        ip.next_activity(log, end="a")
    with pytest.raises(ia.SchemaError, match="prefixes=prefix_log"):
        ip.next_activity(ip.prefixes(log))
    with pytest.raises(ia.PieceError, match="made by prefixes"):
        ip.next_activity(log, prefixes=log)
    with pytest.raises(ia.SchemaError, match="not in this log"):
        ip.next_activity(log, prefixes=ip.prefixes(ia.EventLog.from_text("abcd")))
    with pytest.raises(ia.SchemaError, match="not in this log"):
        ip.next_activity(log, prefixes=ip.prefixes(ia.EventLog.from_traces(["a"], case_ids=["z"])))


def test_errors_tell_a_wrong_type_from_a_wrong_value() -> None:
    log = ia.EventLog.from_text("abc", start="2024-01-01")
    for call in (
        lambda: ip.prefixes(log, every=0),
        lambda: ip.temporal_split(log, test=2),
        lambda: ip.LastState(k=0),
        lambda: ip.Ridge(alpha=-1),
        lambda: ip.Markov(smoothing=float("nan")),
        lambda: ip.TransitionSystem(state="tree"),
        lambda: ip.encode(log, method="magic"),
        lambda: ip.benchmark(log, task="weather"),
    ):
        with pytest.raises(ia.OptionError) as caught:
            call()
        assert isinstance(caught.value, ValueError)
    for call in (lambda: ip.prefixes(log, every="2"), lambda: ip.Ridge(alpha="much")):
        with pytest.raises(ia.PieceError):
            call()


def test_order_only_logs_have_no_time_targets() -> None:
    log = ia.EventLog.from_text("abc")
    calls = (
        ip.remaining_time(),
        ip.time_to_next_event(),
        ip.outcome(longer_than=3),
        ip.temporal_split(),
        ip.temporal_folds(k=2),
    )
    for call in calls:
        with pytest.raises(ia.MissingRoleError):
            call(log)
    assert ip.remaining_events(log).tolist() == [2, 1, 0]


@given(ist.event_logs(timestamps=True, min_cases=2), st.sampled_from([0.1, 0.3, 0.5, 0.9]))
@expects_absent_names
def test_temporal_split(log: ia.EventLog, share: float) -> None:
    train, test = ip.temporal_split(log, test=share)
    begins = test.timestamps[test.offsets[:-1]].min()
    assert train.n_cases + test.n_cases == log.n_cases
    assert train.timestamps[train.offsets[:-1]].max() <= begins
    assert train.timestamps.max() <= begins  # nothing from the test period
    assert_log_equal(test, log.filter_cases(np.isin(log.case_ids, test.case_ids)))
    truth = dict(zip(log.case_ids.tolist(), log.to_traces(), strict=True))
    y_next, y_time = ip.next_activity(train, end="END"), ip.remaining_time(train)
    y_end, y_left = ip.outcome(train, reaches="b"), ip.remaining_events(train)
    for i, trace in enumerate(train):
        whole = truth[trace.case_id]
        assert whole[: len(trace)] == trace.activities
        cut = len(trace) < len(whole)
        assert trace.attr("case_censored") == cut
        at = slice(train.offsets[i], train.offsets[i + 1])
        assert y_next[at].tolist()[-1] == (None if cut else "END")
        assert np.isnan(y_time[at]).all() == np.isnan(y_left[at]).all() == cut
        assert y_end[at].tolist() == [None if cut else "b" in whole] * len(trace)

    kept, _ = ip.temporal_split(log, test=share, overlap="keep")
    dropped, _ = ip.temporal_split(log, test=share, overlap="drop")
    assert_log_equal(kept, log.filter_cases(~np.isin(log.case_ids, test.case_ids)))
    whole_cases = kept.timestamps[kept.offsets[1:] - 1] <= begins
    assert_log_equal(dropped, kept.filter_cases(whole_cases))


def test_temporal_split_matches_the_experiment_module_on_cases(orders: ia.EventLog) -> None:
    from intarsia.experiment import train_test_split

    for ours, theirs in zip(
        ip.temporal_split(orders, overlap="keep"), train_test_split(orders, by="time"), strict=True
    ):
        assert_log_equal(ours, theirs)


def test_temporal_folds_and_split_errors(orders: ia.EventLog) -> None:
    folds = ip.temporal_folds(orders, k=4)
    seen: set[int] = set()
    for train, test in folds:
        assert not seen & set(test.case_ids.tolist())
        seen |= set(test.case_ids.tolist())
        assert train.timestamps.max() <= test.timestamps.min()
    assert [t.n_cases for t, _ in folds] == [120, 240, 360, 480]
    with pytest.raises(ia.SchemaError, match="Split the original log first"):
        ip.temporal_split(ip.prefixes(orders))
    for bad in ({"test": 0}, {"test": 1.0}, {"overlap": "x"}):
        with pytest.raises(ia.OptionError):
            ip.temporal_split(orders, **bad)
    with pytest.raises(ia.EmptyLogError):
        ip.temporal_split(orders.head(1))
    with pytest.raises(ia.EmptyLogError):
        ip.temporal_folds(orders.head(3), k=3)
