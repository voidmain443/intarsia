"""Flow and time statistics, checked against pandas and brute force."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia import stats
from intarsia.stats import toolkit
from intarsia.testing import strategies as ist

if TYPE_CHECKING:
    import pandas as pd
else:  # the oracle of these tests
    pd = pytest.importorskip("pandas")

L1 = ia.datasets.simple("L1")
REQ = ia.datasets.request_handling()
STATS = ("total", "mean", "median", "std", "min", "max")


def interval_log() -> ia.EventLog:
    """Two cases: overlapping work in case 1, a missing start in case 2."""
    return ia.EventLog.from_records(
        [
            (1, "a", "2024-01-01 09:00", "2024-01-01 09:10"),
            (1, "b", "2024-01-01 09:30", "2024-01-01 10:00"),
            (1, "c", "2024-01-01 09:50", "2024-01-01 10:20"),
            (2, "a", None, "2024-01-01 12:00"),
            (2, "b", "2024-01-01 12:05", "2024-01-01 12:06"),
        ],
        columns=["case_id", "activity", "start_timestamp", "timestamp"],
    )


def transitions(log: ia.EventLog) -> pd.DataFrame:
    df = pd.DataFrame(log.to_columns())
    group = df.groupby("case_id")
    df["target"] = group["activity"].shift(-1)
    df["seconds"] = (group["timestamp"].shift(-1) - df["timestamp"]).dt.total_seconds()
    return df.dropna(subset=["target"])


@given(ist.event_logs(min_cases=1, timestamps=True))
def test_directly_follows_matches_pandas_and_dfg(log: ia.EventLog) -> None:
    table = stats.directly_follows(log)
    edges = dict(
        zip(
            zip(table["source"].tolist(), table["target"].tolist(), strict=True),
            table.rows(),
            strict=True,
        )
    )
    assert {k: r["frequency"] for k, r in edges.items()} == dict(ia.DFG.from_log(log).edges)
    assert (np.diff(table["frequency"]) <= 0).all()
    df = transitions(log)
    if df.empty:
        return
    expected = df.groupby(["activity", "target"])["seconds"].agg(
        ["sum", "mean", "median", "std", "min", "max"]
    )
    in_cases = df.groupby(["activity", "target"])["case_id"].nunique()
    for key, row in edges.items():
        assert row["cases"] == in_cases[key]
        got = [row[f"{s}_duration"] for s in STATS]
        np.testing.assert_allclose(got, expected.loc[key].to_numpy(dtype=float), atol=1e-6)


@given(ist.event_logs())
def test_eventually_follows_matches_brute_force(log: ia.EventLog) -> None:
    expected: defaultdict[tuple[str, str], int] = defaultdict(int)
    for trace in log.to_traces():
        for pair in set(combinations(trace, 2)):
            expected[pair] += 1
    table = stats.eventually_follows(log)
    assert {(r["source"], r["target"]): r["cases"] for r in table.rows()} == expected
    has = {a: sum(a in t for t in log.to_traces()) for a in log.activities}
    for r in table.rows():
        assert r["confidence"] == pytest.approx(r["cases"] / has[r["source"]])


def brute_profile(log: ia.EventLog, distance: int) -> dict[tuple[str, str], list[float]]:
    out: defaultdict[tuple[str, str], list[float]] = defaultdict(list)
    for trace in log:
        ts, labels = trace.timestamps, trace.activities
        for i, j in combinations(range(len(labels)), 2):
            if j - i <= distance:
                out[labels[i], labels[j]].append(float((ts[j] - ts[i]) / np.timedelta64(1, "s")))
    return out


@pytest.mark.parametrize(("chunk", "dense"), [(1 << 22, 1 << 22), (3, 1 << 22), (3, 1)])
def test_temporal_profile_matches_brute_force(
    monkeypatch: pytest.MonkeyPatch, chunk: int, dense: int
) -> None:
    monkeypatch.setattr(toolkit, "_CHUNK", chunk)
    monkeypatch.setattr(toolkit, "_DENSE", dense)
    for distance in (None, 2):
        expected = brute_profile(REQ, distance or 10**6)
        table = stats.temporal_profile(REQ, max_distance=distance)
        assert table.n_rows == len(expected)
        for r in table.rows():
            values = pd.Series(expected[r["source"], r["target"]])
            assert r["pairs"] == len(values)
            assert r["mean_duration"] == pytest.approx(values.mean())
            assert r["std_duration"] == pytest.approx(values.std(), nan_ok=True)
    ef = stats.eventually_follows(REQ)
    assert ef["cases"].sum() == sum(len(set(combinations(t, 2))) for t in REQ.to_traces())


def test_temporal_profile_options() -> None:
    with pytest.raises(ia.OptionError, match="max_distance"):
        stats.temporal_profile(REQ, max_distance=0)


def test_transition_times() -> None:
    table = stats.transition_times(REQ)
    assert table.n_rows == REQ.n_events - REQ.n_cases
    np.testing.assert_allclose(table["duration"], transitions(REQ)["seconds"])
    one = stats.transition_times(REQ, source="check ticket", target="decide")
    assert one["case_id"].tolist() == [1, 3, 5, 5, 6]
    assert set(one["source"].tolist()) == {"check ticket"}
    with ia.ignore_missing_activities():
        assert stats.transition_times(REQ, source="nope").n_rows == 0
    timed = stats.transition_times(interval_log())
    assert timed["duration"].tolist() == [20 * 60, 0, 5 * 60]  # overlap counts as zero
    np.testing.assert_array_equal(ia.to_seconds(timed["end"] - timed["start"]), timed["duration"])


@given(ist.event_logs(min_cases=1, timestamps=True))
def test_times_without_starts_attribute_everything_to_the_target(log: ia.EventLog) -> None:
    df = transitions(log)
    expected = df.groupby("target")["seconds"].sum().to_dict()
    for func in (stats.waiting_times, stats.service_times, stats.sojourn_times):
        table = func(log)
        got = dict(zip(table["activity"].tolist(), table["total_duration"].tolist(), strict=True))
        assert got == pytest.approx(expected)
        if table["total_duration"].sum() > 0:
            assert table["share"].sum() == pytest.approx(1)


def test_times_with_starts() -> None:
    log = interval_log()
    totals = {
        f.__name__: {r["activity"]: (r["events"], r["total_duration"]) for r in f(log).rows()}
        for f in (stats.waiting_times, stats.service_times, stats.sojourn_times)
    }
    minute = 60.0
    assert totals["waiting_times"] == {"b": (2, 25 * minute), "c": (1, 0.0)}
    assert totals["service_times"] == {
        "a": (1, 10 * minute),
        "b": (2, 31 * minute),
        "c": (1, 30 * minute),
    }
    assert totals["sojourn_times"] == {
        "a": (1, 10 * minute),
        "b": (2, 56 * minute),
        "c": (1, 30 * minute),
    }


def test_bottlenecks() -> None:
    full = stats.bottlenecks(REQ, k=None)
    df = transitions(REQ).groupby(["activity", "target"])["seconds"].agg(["sum", "median"])
    assert full["total_duration"].tolist() == sorted(df["sum"].tolist(), reverse=True)
    assert full["share"].sum() == pytest.approx(1)
    slow = stats.bottlenecks(REQ, rank="median", k=1).row(0)
    assert (slow["source"], slow["target"]) == df["median"].idxmax()
    by_activity = stats.bottlenecks(REQ, by="activity", k=None)
    assert by_activity["activity"].tolist() == stats.waiting_times(REQ)["activity"].tolist()
    assert stats.bottlenecks(interval_log(), k=1).row(0)["total_duration"] == 25 * 60
    assert stats.bottlenecks(interval_log(), by="activity")["events"].tolist() == [2, 1, 1]
    assert stats.bottlenecks(REQ, k=0).n_rows == 0
    with pytest.raises(ia.OptionError, match="rank"):
        stats.bottlenecks(REQ, rank="slowest")  # type: ignore[arg-type]


@st.composite
def logs_with_starts(draw: st.DrawFn) -> ia.EventLog:
    """Logs whose events have start timestamps, some missing, some overlapping."""
    log = draw(ist.event_logs(min_cases=1, timestamps=True))
    work = draw(
        st.lists(st.integers(0, 200_000) | st.none(), min_size=log.n_events, max_size=log.n_events)
    )
    seconds = np.array([0 if w is None else w for w in work], dtype="timedelta64[s]")
    start = log.timestamps - seconds
    start[[w is None for w in work]] = np.datetime64("NaT", "ns")
    return log.with_column("began", start).with_roles(start_timestamp="began")


@given(logs_with_starts() | ist.event_logs(min_cases=1, timestamps=True))
def test_one_number_per_arrow_and_per_activity(log: ia.EventLog) -> None:
    """The DFG, the tables and the single transitions give exactly the same durations."""
    dfg = ia.DFG.from_log(log)
    follows, slow = stats.directly_follows(log), stats.bottlenecks(log, k=None)
    for table in (follows, slow):
        edges = list(zip(table["source"].tolist(), table["target"].tolist(), strict=True))
        assert dict(zip(edges, table["frequency"].tolist(), strict=True)) == dict(dfg.edges)
        for name in ("mean_duration", "median_duration", "min_duration", "max_duration"):
            if name in table and edges:
                layer = dict(zip(edges, table[name].tolist(), strict=True))
                assert layer == dict(dfg.edge_metrics[name])
    single = stats.transition_times(log)
    assert single["duration"].sum() == pytest.approx(follows["total_duration"].sum())

    inside = stats.bottlenecks(log, by="activity", k=None)
    service = stats.service_times(log)
    assert inside["activity"].tolist() == service["activity"].tolist()
    assert inside["total_duration"].tolist() == service["total_duration"].tolist()
    if log.has_start_timestamps and dfg.node_metrics:
        for name in ("mean", "median", "max"):
            layer = dict(
                zip(inside["activity"].tolist(), inside[f"{name}_duration"].tolist(), strict=True)
            )
            assert layer == dict(dfg.node_metrics[f"{name}_service_time"])


@pytest.mark.parametrize(
    ("every", "freq"), [("1d", "D"), ("6h", "6h"), ("1w", "W-SUN"), ("month", "M"), ("year", "Y")]
)
def test_events_over_time_matches_pandas(every: str, freq: str) -> None:
    log = ia.EventLog.from_text("abcde*20", start="2023-11-27 05:00", step="31h", case_step="40h")
    table = stats.events_over_time(log, every=every)
    series = pd.Series(1, index=pd.DatetimeIndex(log.timestamps))
    period = series.index.to_period(freq) if freq != "6h" else series.index.floor("6h")
    starts = period.start_time if freq != "6h" else period
    expected = series.groupby(starts).sum()
    got = pd.Series(table["events"], index=pd.DatetimeIndex(table["time"]))
    assert got[got > 0].to_dict() == expected.to_dict()
    assert got.sum() == log.n_events
    assert (np.diff(table["time"].astype(np.int64)) > 0).all()


def test_cases_over_time() -> None:
    log = REQ
    arrivals, done, active = (
        f(log)
        for f in (
            stats.arrivals_over_time,
            stats.throughput_over_time,
            stats.active_cases_over_time,
        )
    )
    assert arrivals["cases"].tolist() == [2, 1, 1, 1, 1]
    assert done["cases"].tolist() == [1, 1, 0, 2, 0, 0, 0, 1, 0, 1]
    cases = stats.case_table(log)
    for r in active.rows():
        end = r["time"] + np.timedelta64(1, "D")
        assert r["cases"] == ((cases["start"] < end) & (cases["end"] >= r["time"])).sum()


def test_utc_offset_moves_day_boundaries() -> None:
    log = ia.EventLog.from_text("ab", start="2024-01-01 14:30", step="1h")
    assert stats.events_over_time(log)["events"].tolist() == [2]
    seoul = stats.events_over_time(log, utc_offset="9h")
    assert seoul["events"].tolist() == [1, 1]
    matrix = stats.weekday_hour_matrix(log, utc_offset="9h")
    assert matrix[0, 23] == matrix[1, 0] == 1


def test_weekday_hour_matrix_matches_pandas() -> None:
    index = pd.DatetimeIndex(REQ.timestamps)
    expected = np.zeros((7, 24), dtype=int)
    np.add.at(expected, (index.day_of_week, index.hour), 1)
    np.testing.assert_array_equal(stats.weekday_hour_matrix(REQ), expected)


def test_bucket_errors() -> None:
    with pytest.raises(ia.OptionError, match="time buckets"):
        stats.events_over_time(REQ, every="1ms")
    with pytest.raises(ia.OptionError, match="positive"):
        stats.events_over_time(REQ, every=0)
    for offset in (float("inf"), float("nan"), "2d"):
        with pytest.raises(ia.IntarsiaError):
            stats.weekday_hour_matrix(REQ, utc_offset=offset)


def test_dates_before_1970() -> None:
    log = ia.EventLog.from_text("ab", start="1969-12-30 12:00", step="1d")
    assert stats.events_over_time(log)["time"][0] == np.datetime64("1969-12-30")
    assert stats.events_over_time(log, every="month")["time"].tolist() == [
        np.datetime64("1969-12-01", "ns").astype(int)
    ]
    assert stats.weekday_hour_matrix(log)[1, 12] == 1


TIMED = [
    "active_cases_over_time", "arrivals_over_time", "bottlenecks", "case_durations", "duration_quantiles",
    "events_over_time", "service_times", "sojourn_times", "temporal_profile", "throughput_over_time",
    "transition_times", "waiting_times", "weekday_hour_matrix",
]  # fmt: skip


@pytest.mark.parametrize("name", TIMED)
def test_time_statistics_need_timestamps(name: str) -> None:
    with pytest.raises(ia.MissingRoleError, match="timestamp"):
        getattr(stats, name)(L1)
