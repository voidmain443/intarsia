"""Preparation pieces: exact results, invariants and brute-force references."""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia import prep
from intarsia.testing import assert_log_equal
from intarsia.testing import strategies as ist

L1 = ia.datasets.simple("L1")
REQ = ia.datasets.request_handling()


# ---------------------------------------------------------------------- sessionize


@given(ist.event_logs(timestamps=True, attributes=True))
def test_infinite_gap_changes_nothing_but_the_case_name(log: ia.EventLog) -> None:
    out = prep.sessionize(log, gap=float("inf"))
    assert out.to_traces() == log.to_traces()
    assert out.timestamps.tolist() == log.timestamps.tolist()
    assert out.case_attr("case_id").tolist() == log.case_ids.tolist()
    assert out.case_attr("segment").tolist() == log.case_attr("segment").tolist()


@given(ist.event_logs(timestamps=True), st.integers(0, 90_000))
def test_sessions_match_brute_force(log: ia.EventLog, gap: int) -> None:
    expected = defaultdict(list)
    for trace in log:
        last = None
        for label, ts in zip(trace.activities, trace.timestamps, strict=True):
            if last is None or (ts - last) / np.timedelta64(1, "s") > gap:
                expected[trace.case_id].append([])
            expected[trace.case_id][-1].append(label)
            last = ts
    out = prep.sessionize(log, gap=gap)
    got = defaultdict(list)
    for trace in out:
        got[trace.attr("case_id")].append(list(trace.activities))
    assert got == expected
    assert out.n_events == log.n_events


def test_session_ids_sort_in_time_order() -> None:
    log = ia.EventLog.from_traces(["abcdefghijkl"], case_ids=["u"], start="2024-01-01", step="1h")
    out = prep.sessionize(log, gap="30min")
    assert out.case_ids[[0, 9, 11]].tolist() == ["u/01", "u/10", "u/12"]
    assert "".join(t[0] for t in out.to_traces()) == "abcdefghijkl"
    assert prep.sessionize(log, gap="1h").n_cases == 1  # exactly the gap: same session


def test_sessionize_uses_start_timestamps_and_validates() -> None:
    log = ia.EventLog.from_records(
        [
            (1, "a", "2024-01-01 09:00", "2024-01-01 09:00"),
            (1, "b", "2024-01-01 09:10", "2024-01-01 11:00"),
        ],
        columns=["case_id", "activity", "start_timestamp", "timestamp"],
    )
    assert prep.sessionize(log, gap="30min").n_cases == 1
    with pytest.raises(ia.MissingRoleError):
        prep.sessionize(L1)
    with pytest.raises(ia.SchemaError, match="visit_id"):
        prep.sessionize(prep.sessionize(log))


# ---------------------------------------------------------------------- recase


def test_recase_regroups_events() -> None:
    out = prep.recase(REQ, by="resource")
    assert out.n_events == REQ.n_events
    assert not out.has_resources
    assert out.case_lengths.tolist() == [6, 12, 6, 4, 9, 3, 2]
    assert (np.diff(out.trace(case_id="Hana").timestamps).astype(np.int64) > 0).all()
    assert prep.recase(REQ, by="tier").case_ids.tolist() == ["gold", "standard"]
    assert prep.recase(REQ, by="case_id") is REQ


def test_recase_by_several_columns() -> None:
    out = prep.recase(REQ, by=["case_id", "resource"], name="job")
    assert out.roles.case == "job"
    assert out.case_ids[0] == "1/Dami"
    assert out.case_columns == ("channel", "tier")  # constant, because the old case is in `by`
    log = ia.EventLog.from_columns(
        {"case_id": [1, 2], "activity": ["a", "b"], "x": ["p/q", "p"], "y": ["r", "q/r"]}
    )
    assert prep.recase(log, by=["x", "y"]).n_cases == 2  # "p/q" + "r" is not "p" + "q/r"


def test_recase_missing_and_errors() -> None:
    log = ia.EventLog.from_columns(
        {
            "case_id": [1, 1, 2],
            "activity": ["a", "b", "c"],
            "user": ["u", None, "v"],
            "n": [1, 2, 3],
        }
    )
    for by in ("user", ["user", "n"]):
        with pytest.raises(ia.MissingValueError, match="missing='drop'"):
            prep.recase(log, by=by)
        assert prep.recase(log, by=by, missing="drop").n_events == 2
    with pytest.raises(ia.SchemaError, match="activity column"):
        prep.recase(log, by="activity")
    with pytest.raises(ia.ColumnNotFoundError):
        prep.recase(log, by="nope")
    with pytest.raises(ia.OptionError, match="at least one"):
        prep.recase(log, by=[])


# ---------------------------------------------------------------------- merge_lifecycle


def lifecycle_log(rows: list[tuple[int, str, str, int]]) -> ia.EventLog:
    return ia.EventLog.from_columns(
        {
            "case_id": np.array([r[0] for r in rows], dtype=np.int64),
            "activity": [r[1] for r in rows],
            "lifecycle:transition": [r[2] for r in rows],
            "timestamp": np.datetime64("2024-01-01", "ns")
            + np.array([r[3] for r in rows], dtype="timedelta64[s]"),
        }
    )


@given(
    st.lists(
        st.tuples(
            st.integers(0, 2),
            st.sampled_from("ab"),
            st.sampled_from(["start", "COMPLETE", "schedule"]),
        ),
        max_size=25,
    ),
    st.sampled_from(["keep", "drop"]),
)
def test_merge_lifecycle_matches_a_queue(rows: list[tuple[int, str, str]], unmatched: str) -> None:
    timed = [(*row, i) for i, row in enumerate(rows)]
    waiting: defaultdict[tuple[int, str], deque[int]] = defaultdict(deque)
    pairs, orphans = [], []
    for case, activity, step, t in timed:
        if step == "start":
            waiting[case, activity].append(t)
        elif step == "COMPLETE":
            if waiting[case, activity]:
                pairs.append((case, activity, waiting[case, activity].popleft(), t))
            else:
                orphans.append((case, activity, None, t))
    orphans += [(c, a, t, t) for (c, a), queue in waiting.items() for t in queue]
    expected = pairs + (orphans if unmatched == "keep" else [])

    out = prep.merge_lifecycle(lifecycle_log(timed), unmatched=unmatched)
    base = np.datetime64("2024-01-01", "ns")
    ends = ((out.timestamps - base) / np.timedelta64(1, "s")).tolist()
    starts = [
        None if np.isnat(s) else float((s - base) / np.timedelta64(1, "s"))
        for s in out.start_timestamps
    ]
    got = list(zip(out["case_id"].tolist(), out.labels.tolist(), starts, ends, strict=True))
    assert sorted(got, key=str) == sorted(
        [(c, a, None if s is None else float(s), float(t)) for c, a, s, t in expected], key=str
    )
    assert "lifecycle:transition" not in out


def test_merge_lifecycle_by_instance_and_ties() -> None:
    log = lifecycle_log(
        [
            (1, "a", "start", 0),
            (1, "a", "start", 1),
            (1, "a", "complete", 2),
            (1, "a", "complete", 9),
        ]
    )
    log = log.with_column("who", ["x", "y", "y", "x"])
    seconds = ia.to_seconds
    first_in = prep.merge_lifecycle(log)
    assert seconds(first_in.timestamps - first_in.start_timestamps).tolist() == [2, 8]
    paired = prep.merge_lifecycle(log, by="who")
    assert seconds(paired.timestamps - paired.start_timestamps).tolist() == [1, 9]
    tie = lifecycle_log([(1, "a", "complete", 5), (1, "a", "start", 5)])
    assert prep.merge_lifecycle(tie).n_events == 1


def test_merge_lifecycle_errors() -> None:
    with pytest.raises(ia.SchemaError, match="no lifecycle column"):
        prep.merge_lifecycle(REQ)
    merged = prep.merge_lifecycle(lifecycle_log([(1, "a", "start", 0), (1, "a", "complete", 2)]))
    with pytest.raises(ia.SchemaError, match="already has start timestamps"):
        prep.merge_lifecycle(merged)
    assert ia.stats.service_times(merged)["total_duration"].tolist() == [2]


# ---------------------------------------------------------------------- repeats and labels


@given(ist.event_logs())
def test_collapse_repeats(log: ia.EventLog) -> None:
    for keep in ("first", "last"):
        out = prep.collapse_repeats(log, keep=keep)
        assert ia.stats.self_loops(out).n_rows == 0
        assert out.n_cases == log.n_cases
        assert_log_equal(prep.collapse_repeats(out, keep=keep), out)


def test_collapse_repeats_keep_and_within() -> None:
    log = ia.EventLog.from_text("aab", start="2024-01-01", step="1min")
    assert prep.collapse_repeats(log, keep="last").timestamps[0] == log.timestamps[1]
    assert prep.collapse_repeats(log, within="59s").n_events == 3
    assert prep.collapse_repeats(log, within="60s").n_events == 2


def test_relabel() -> None:
    log = ia.EventLog.from_text("접수 심사 지급, 접수 반려")
    out = prep.relabel(log, mapping={"지급": "종료", "반려": "종료"})
    assert out.to_traces() == [("접수", "심사", "종료"), ("접수", "종료")]
    assert prep.relabel(log, mapping=lambda a: a[0]).activities == ("반", "심", "접", "지")
    pages = ia.EventLog.from_text("p/1 q/2")
    swapped = prep.relabel(pages, mapping={r"(\w)/(\d)": r"\2\1", "p": "never"}, regex=True)
    assert swapped.to_traces() == [("1p", "2q")]
    with pytest.raises(ia.OptionError, match="invalid regular expression"):
        prep.relabel(log, mapping={"(": "x"}, regex=True)
    with pytest.raises(ia.OptionError, match="invalid replacement"):
        prep.relabel(pages, mapping={"p": r"\7"}, regex=True)
    with pytest.warns(ia.MissingActivityWarning, match=r"relabel\(\): activity '지금'"):
        assert prep.relabel(log, mapping={"지금": "종료"}).to_traces() == log.to_traces()
    with pytest.raises(ia.OptionError, match="only apply"):
        prep.relabel(log, mapping=str.upper, other="x")
    with pytest.raises(ia.PieceError, match="dict or a function"):
        prep.relabel(log, mapping=3)  # type: ignore[call-overload]


# ---------------------------------------------------------------------- start / end, features


@given(ist.event_logs(attributes=True))
def test_start_and_end_wrap_every_case_and_can_be_removed(log: ia.EventLog) -> None:
    out = prep.add_start_end(log)
    assert out.to_traces() == [("START", *t, "END") for t in log.to_traces()]
    assert out.case_attr("segment").tolist() == log.case_attr("segment").tolist()
    with ia.ignore_missing_activities():  # the log may be empty
        back = ia.filters.activities(out, drop=["START", "END"])
    assert back.to_traces() == log.to_traces()
    assert back["amount"].tolist() == log["amount"].tolist()
    if log.has_timestamps:
        np.testing.assert_array_equal(out.case_durations(), log.case_durations())


def test_add_start_end_columns_and_errors() -> None:
    out = prep.add_start_end(REQ, start=None, end="done")
    assert out.trace(0).activities[-1] == "done"
    assert out.resources[5] is None
    assert np.isnan(out["cost"][5])
    assert out.timestamps[5] == out.timestamps[4]
    assert ia.org.resource_summary(out)["events"].sum() == REQ.n_events
    with pytest.raises(ia.SchemaError, match="differ"):
        prep.add_start_end(REQ, start="decide")
    with pytest.raises(ia.SchemaError, match="differ"):
        prep.add_start_end(REQ, start="x", end="x")
    assert prep.add_start_end(REQ, start=None, end=None) is REQ


@given(ist.event_logs(timestamps=True))
def test_enrich_matches_traces(log: ia.EventLog) -> None:
    out = prep.enrich(log)
    assert set(prep.FEATURES) <= set(out.columns)
    for before, trace in zip(log, out, strict=True):
        labels = list(before.activities)
        seconds = (before.timestamps - before.timestamps[0]) / np.timedelta64(1, "s")
        assert trace["position"].tolist() == list(range(len(labels)))
        assert trace["next_activity"].tolist() == [*labels[1:], None]
        assert trace["previous_activity"].tolist() == [None, *labels[:-1]]
        np.testing.assert_allclose(trace["elapsed"], seconds)
        np.testing.assert_allclose(trace["remaining"], seconds[-1] - seconds)
        np.testing.assert_allclose(trace["since_previous"], [np.nan, *np.diff(seconds)])


def test_enrich_options() -> None:
    assert prep.enrich(L1).columns[2:] == ("position", "previous_activity", "next_activity")
    with pytest.raises(ia.MissingRoleError):
        prep.enrich(L1, features=["elapsed"])
    with pytest.raises(ia.OptionError, match="`features` must be one of"):
        prep.enrich(L1, features=["speed"])
    once = prep.enrich(L1, features=["position"])
    with pytest.raises(ia.SchemaError, match="prefix"):
        prep.enrich(once, features=["position"])
    assert "x_position" in prep.enrich(once, features=["position"], prefix="x_")


# ---------------------------------------------------------------------- pseudonymize


def test_pseudonymize_is_stable_keyed_and_structure_preserving() -> None:
    out = prep.pseudonymize(REQ, salt="s1")
    assert_log_equal(prep.pseudonymize(REQ, salt="s1"), out)
    assert not set(out.case_ids.tolist()) & set(prep.pseudonymize(REQ, salt="s2").case_ids.tolist())
    assert out.case_columns == REQ.case_columns
    assert sorted(out.to_traces()) == sorted(REQ.to_traces())
    counts = [ia.org.handover_of_work(log)["frequency"].tolist() for log in (REQ, out)]
    assert counts[0] == counts[1]
    part = prep.pseudonymize(REQ.head(2), salt="s1")
    assert set(part.case_ids.tolist()) <= set(out.case_ids.tolist())
    names = {"Mina", "Jun", "Sora", "Hana", "Dami", "Teo", "Yuri"}
    assert not names & set(out.resources.tolist())


def test_names_must_be_strings() -> None:
    for call in (
        lambda: prep.recase(REQ, by=3),  # type: ignore[call-overload]
        lambda: prep.enrich(REQ, features=[None]),  # type: ignore[list-item]
        lambda: prep.enrich(REQ, prefix=1),  # type: ignore[call-overload]
        lambda: prep.sessionize(REQ, name=["x"]),  # type: ignore[call-overload]
        lambda: prep.add_start_end(REQ, start=0),  # type: ignore[call-overload]
        lambda: prep.pseudonymize(REQ, salt="k", columns=7),  # type: ignore[call-overload]
    ):
        with pytest.raises(ia.PieceError, match="must hold names"):
            call()


def test_pseudonymize_columns() -> None:
    out = prep.pseudonymize(REQ, salt="k", columns=["channel", "activity"], length=8)
    assert out.case_ids.tolist() == REQ.case_ids.tolist()
    assert all(len(a) == 8 for a in out.activities)
    assert len(set(out.case_attr("channel").tolist())) == 3
    gaps = ia.EventLog.from_columns({"case_id": [1, 1], "activity": ["a", "b"], "who": ["x", None]})
    assert prep.pseudonymize(gaps, salt="k", columns="who")["who"][1] is None
    for bad in ({"salt": ""}, {"salt": "k", "length": 4}):
        with pytest.raises(ia.IntarsiaError):
            prep.pseudonymize(REQ, **bad)
    with pytest.raises(ia.SchemaError, match="timestamps"):
        prep.pseudonymize(REQ, salt="k", columns=["timestamp"])
    with pytest.raises(ia.ColumnNotFoundError):
        prep.pseudonymize(REQ, salt="k", columns=["nope"])


def test_salt_is_not_shown() -> None:
    step = prep.pseudonymize(salt="hunter2-secret")
    flow = ia.filters.prefix(n=2) | step | ia.stats.summary()
    for shown in (step, flow):
        assert "hunter2-secret" not in repr(shown) + str(shown)
        assert "pseudonymize(salt=***)" in repr(shown)
        assert "hunter2-secret" not in str(shown.get_params(redact=True))
        assert shown.get_params()["pseudonymize.salt"] == "hunter2-secret"
    assert_log_equal(REQ | step, prep.pseudonymize(REQ, salt="hunter2-secret"))


def test_enrich_is_retrospective_with_overlapping_starts() -> None:
    log = ia.EventLog.from_records(
        [
            (1, "short", "2024-01-02 10:00", "2024-01-02 09:00"),
            (1, "long", "2024-01-02 12:00", "2024-01-01 09:00"),
        ],
        columns=["case_id", "activity", "timestamp", "start_timestamp"],
    )
    out = prep.enrich(log)
    assert out["elapsed"].tolist() == [90_000, 97_200]  # from the start of "long"
    assert out["remaining"].tolist() == [7_200, 0]
    assert (out["elapsed"] + out["remaining"]).tolist() == [log.case_durations()[0]] * 2
    np.testing.assert_array_equal(out["since_previous"], [np.nan, 7_200])


def test_empty_log() -> None:
    empty = REQ.head(0)
    assert prep.sessionize(empty).n_cases == 0
    assert prep.recase(empty, by=["resource", "tier"]).n_cases == 0
    assert prep.collapse_repeats(empty).n_cases == 0
    assert prep.add_start_end(empty).n_cases == 0
    assert prep.enrich(empty).n_cases == 0
    assert prep.pseudonymize(empty, salt="k").n_cases == 0
    assert prep.relabel(empty, mapping={}).n_cases == 0
    assert prep.merge_lifecycle(lifecycle_log([])).n_cases == 0
