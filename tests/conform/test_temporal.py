"""Temporal profiles and temporal deviations."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from hypothesis import given

import intarsia as ia
from intarsia.conform import temporal_deviations, temporal_profile
from intarsia.testing import strategies as ist


def minutes_log(cases: dict[int, list[tuple[str, int]]]) -> ia.EventLog:
    """Cases given as ``[(activity, minute), ...]`` from a common start."""
    base = np.datetime64("2024-05-01T08:00")
    return ia.EventLog.from_records(
        [
            {"case_id": c, "activity": a, "timestamp": base + np.timedelta64(m, "m")}
            for c, events in cases.items()
            for a, m in events
        ]
    )


@pytest.fixture
def reference() -> ia.EventLog:
    return minutes_log(
        {
            1: [("a", 0), ("b", 10), ("c", 30)],
            2: [("a", 0), ("b", 20), ("c", 30)],
            3: [("a", 5), ("b", 20), ("c", 65)],
        }
    )


def test_profile_by_hand(reference: ia.EventLog) -> None:
    profile = temporal_profile(reference)
    assert profile.activities == ("a", "b", "c")
    rows = {(row["source"], row["target"]): row for row in profile.table().rows()}
    assert set(rows) == {("a", "b"), ("a", "c"), ("b", "c")}
    # a -> b: 10, 20, 15 minutes
    assert rows["a", "b"]["pairs"] == 3
    assert rows["a", "b"]["mean"] == pytest.approx(900.0)
    assert rows["a", "b"]["std"] == pytest.approx(np.std([600, 1200, 900]))
    # a -> c: 30, 30, 60 minutes
    assert rows["a", "c"]["mean"] == pytest.approx(2400.0)
    assert rows["a", "c"]["std"] == pytest.approx(np.std([1800, 1800, 3600]))
    # b -> c: 20, 10, 45 minutes
    assert rows["b", "c"]["mean"] == pytest.approx(1500.0)
    assert profile.pairs.tolist() == [[0, 3, 3], [0, 0, 3], [0, 0, 0]]
    assert np.isnan(profile.mean[1, 0])
    assert not profile.mean.flags.writeable
    assert repr(profile) == "TemporalProfile(3 activities · 3 pairs)"
    assert pickle.loads(pickle.dumps(profile)) == profile
    assert (reference | temporal_profile()) == profile
    assert profile != temporal_profile(reference.head(2))


def test_profile_counts_every_pair_of_repeated_activities() -> None:
    log = minutes_log({1: [("a", 0), ("b", 10), ("a", 30), ("b", 70)]})
    rows = {(row["source"], row["target"]): row for row in temporal_profile(log).table().rows()}
    # a(0)->b(10), a(0)->b(70), a(30)->b(70): 10, 70, 40 minutes
    assert rows["a", "b"]["pairs"] == 3
    assert rows["a", "b"]["mean"] == pytest.approx(40 * 60)
    assert rows["a", "a"]["mean"] == pytest.approx(30 * 60)
    assert rows["b", "a"]["mean"] == pytest.approx(20 * 60)
    assert rows["b", "b"]["pairs"] == 1
    assert rows["b", "b"]["std"] == 0.0


def test_deviations_against_a_reference(reference: ia.EventLog) -> None:
    new = minutes_log(
        {
            7: [("a", 0), ("b", 15), ("c", 40)],  # ordinary
            8: [("a", 0), ("b", 60), ("c", 75)],  # a -> b takes an hour
            9: [("a", 0), ("x", 5), ("c", 500)],  # x is unknown; a -> c is far too long
        }
    )
    found = temporal_deviations(new, reference=reference, zeta=2.0)
    assert found.columns == ("case_id", "source", "target", "duration", "mean", "std", "z")
    records = [(row["case_id"], row["source"], row["target"]) for row in found.rows()]
    assert records == [(8, "a", "b"), (8, "a", "c"), (9, "a", "c")]
    first = found.row(0)
    assert first["duration"] == 3600.0
    assert first["mean"] == pytest.approx(900.0)
    assert first["z"] == pytest.approx((3600 - 900) / np.std([600, 1200, 900]))
    # the same through a ready-made profile, and as a piece
    profile = temporal_profile(reference)
    assert temporal_deviations(new, reference=profile, zeta=2.0) == found
    assert (new | temporal_deviations(reference=profile, zeta=2.0)) == found
    # a higher tolerance flags less; zero tolerance flags everything that is not the mean
    assert temporal_deviations(new, reference=reference, zeta=20).n_rows == 1
    assert temporal_deviations(new, reference=reference, zeta=10_000).n_rows == 0
    everything = temporal_deviations(new, reference=reference, zeta=0)
    # case 7 sits exactly on the three means, so only cases 8 (3 pairs) and 9 (a -> c) remain
    assert everything.n_rows == 3 + 1
    assert set(everything["case_id"].tolist()) == {8, 9}
    short = temporal_deviations(minutes_log({1: [("b", 0), ("c", 1)]}), reference=reference, zeta=1)
    assert short["z"][0] < 0  # faster than usual is a deviation too


def test_deviations_within_the_log_itself() -> None:
    cases = {k: [("a", 0), ("b", 10 + k % 3)] for k in range(1, 30)}
    cases[99] = [("a", 0), ("b", 600)]
    log = minutes_log(cases)
    found = temporal_deviations(log)
    assert found["case_id"].tolist() == [99]
    assert found["source"].tolist() == ["a"]
    assert found["z"][0] > 2
    assert temporal_deviations(log, reference=None, zeta=2.0) == found


def test_zero_deviation_profiles() -> None:
    constant = minutes_log({1: [("a", 0), ("b", 10)], 2: [("a", 0), ("b", 10)]})
    assert temporal_deviations(constant).n_rows == 0
    late = minutes_log(
        {5: [("a", 0), ("b", 11)], 6: [("a", 0), ("b", 9)], 7: [("a", 3), ("b", 13)]}
    )
    found = temporal_deviations(late, reference=constant)
    assert found["case_id"].tolist() == [5, 6]
    assert found["z"].tolist() == [np.inf, -np.inf]
    assert found["std"].tolist() == [0.0, 0.0]


def test_missing_role_empty_log_and_bad_input(reference: ia.EventLog) -> None:
    order_only = ia.EventLog.from_text("abc")
    with pytest.raises(ia.MissingRoleError, match=r"temporal_profile\(\) needs the 'timestamp'"):
        temporal_profile(order_only)
    with pytest.raises(ia.MissingRoleError, match=r"temporal_deviations\(\) needs the 'timestamp'"):
        temporal_deviations(order_only, reference=reference)
    with pytest.raises(ia.MissingRoleError):
        temporal_deviations(reference, reference=order_only)
    empty = reference.filter_cases(np.zeros(reference.n_cases, dtype=bool))
    assert temporal_profile(empty).activities == ()
    assert temporal_profile(empty).table().n_rows == 0
    assert temporal_deviations(empty, reference=reference).n_rows == 0
    assert temporal_deviations(reference, reference=empty).n_rows == 0
    assert temporal_deviations(empty).columns == (
        "case_id",
        "source",
        "target",
        "duration",
        "mean",
        "std",
        "z",
    )
    with pytest.raises(ia.OptionError, match="zeta"):
        temporal_deviations(reference, zeta=-1)
    with pytest.raises(ia.PieceError, match="reference must be"):
        temporal_deviations(reference, reference=3)  # type: ignore[arg-type]
    single = minutes_log({1: [("a", 0)]})
    assert temporal_profile(single).table().n_rows == 0
    assert temporal_deviations(single).n_rows == 0


def test_hangul_and_request_handling() -> None:
    log = minutes_log({1: [("접수", 0), ("심사", 10)], 2: [("접수", 0), ("심사", 12)]})
    slow = minutes_log({3: [("접수", 0), ("심사", 300)]})
    found = temporal_deviations(slow, reference=log)
    assert (found.row(0)["source"], found.row(0)["target"]) == ("접수", "심사")
    requests = ia.datasets.request_handling()
    outliers = temporal_deviations(requests)
    assert outliers["case_id"].tolist() == [5, 5, 5]
    assert temporal_profile(requests).pairs.sum() == sum(
        n * (n - 1) // 2 for n in requests.case_lengths.tolist()
    )


@given(ist.event_logs(timestamps=True, min_cases=1, max_cases=6, max_length=6))
def test_profile_agrees_with_a_plain_loop(log: ia.EventLog) -> None:
    gaps: dict[tuple[str, str], list[float]] = {}
    for trace in log:
        seconds = (trace.timestamps - trace.timestamps[0]) / np.timedelta64(1, "s")
        labels = trace.activities
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                gaps.setdefault((labels[i], labels[j]), []).append(float(seconds[j] - seconds[i]))
    table = temporal_profile(log).table()
    got = {(row["source"], row["target"]): row for row in table.rows()}
    assert set(got) == set(gaps)
    for pair, values in gaps.items():
        assert got[pair]["pairs"] == len(values)
        assert got[pair]["mean"] == pytest.approx(np.mean(values), abs=1e-6)
        assert got[pair]["std"] == pytest.approx(np.std(values), abs=1e-3)
    found = temporal_deviations(log, zeta=1.0)
    for row in found.rows():
        assert abs(row["duration"] - row["mean"]) > row["std"]
