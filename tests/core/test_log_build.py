"""EventLog constructors and the canonical layout."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

import intarsia as ia
from intarsia.testing import assert_log_equal

RECORDS = [
    {"order": "o2", "step": "pay", "at": "2024-01-02 09:00", "amount": 5.0},
    {"order": "o1", "step": "ship", "at": "2024-01-01 12:00", "amount": 1.0},
    {"order": "o1", "step": "create", "at": "2024-01-01 10:00", "amount": 2.0},
    {"order": "o2", "step": "create", "at": "2024-01-02 08:00", "amount": 3.0},
    {"order": "o1", "step": "pay", "at": "2024-01-01 11:00", "amount": 4.0},
]


@pytest.fixture
def log() -> ia.EventLog:
    return ia.EventLog.from_records(RECORDS, case="order", activity="step", timestamp="at")


def test_direct_construction_is_refused() -> None:
    with pytest.raises(
        TypeError, match="from_traces, from_variants, from_text, from_records or from_columns"
    ):
        ia.EventLog()


def test_canonical_layout(log: ia.EventLog) -> None:
    assert (log.n_cases, log.n_events, log.n_activities, len(log)) == (2, 5, 3, 2)
    assert log.case_ids.tolist() == ["o1", "o2"]
    assert log.offsets.tolist() == [0, 3, 5]
    assert log.offsets.dtype == np.int64
    assert log.case_lengths.tolist() == [3, 2]
    assert log.case_index.tolist() == [0, 0, 0, 1, 1]
    assert log.positions.tolist() == [0, 1, 2, 0, 1]
    assert log.activities == ("create", "pay", "ship")
    assert log.activity_codes.tolist() == [0, 1, 2, 0, 1]
    assert log.activity_codes.dtype == np.int32
    assert log.labels.tolist() == ["create", "pay", "ship", "create", "pay"]
    assert log.timestamps.dtype == np.dtype("datetime64[ns]")
    assert log.timestamps[0] == np.datetime64("2024-01-01T10:00")
    assert (
        np.diff(log.timestamps)[log.case_index[1:] == log.case_index[:-1]]
        >= np.timedelta64(0, "ns")
    ).all()
    assert log["amount"].tolist() == [2.0, 4.0, 1.0, 3.0, 5.0]  # extra columns follow the events
    assert log["order"].tolist() == ["o1", "o1", "o1", "o2", "o2"]
    assert log["step"].tolist() == log.labels.tolist()
    assert log["at"] is log.timestamps
    assert log.columns == ("order", "step", "at", "amount")
    assert log.case_columns == ()
    assert log.roles == ia.Roles(case="order", activity="step", timestamp="at")
    assert (log.has_timestamps, log.has_start_timestamps, log.has_resources) == (True, False, False)
    assert log.time_range == (np.datetime64("2024-01-01T10:00"), np.datetime64("2024-01-02T09:00"))
    assert log.case_durations().tolist() == [7200.0, 3600.0]
    assert log.case_durations().dtype == np.float64
    assert (log.code_of("pay"), "amount" in log, "nope" in log) == (1, True, False)
    with pytest.raises(KeyError, match="no activity 'zz'"):
        log.code_of("zz")


def test_every_exposed_array_is_read_only(log: ia.EventLog) -> None:
    lifted = log.with_case_attr("n", log.case_lengths)
    arrays = [
        log.case_ids, log.offsets, log.case_lengths, log.case_index, log.positions,
        log.activity_codes, log.labels, log.timestamps, log["amount"], log["order"], log["step"],
        log.variant_index, lifted.case_attr("n"), log.to_columns()["amount"],
        lifted.to_columns(case_attributes=True)["n"], log.trace(0)["amount"], log.trace(0).timestamps,
    ]  # fmt: skip
    for arr in arrays:
        assert not arr.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            arr[0] = arr[0]


def test_input_arrays_are_neither_frozen_nor_aliased() -> None:
    cols = {
        "case_id": np.array([1, 1, 2]),
        "activity": np.array(["a", "b", "a"]),
        "timestamp": np.array(["2024-01-01", "2024-01-02", "2024-01-03"], dtype="datetime64[ns]"),
        "x": np.array([1.0, 2.0, 3.0]),
    }
    log = ia.EventLog.from_columns(cols)  # already canonical: the fast path
    for arr in cols.values():
        assert arr.flags.writeable
    cols["x"][0] = 99.0
    cols["timestamp"][0] = np.datetime64("1999-01-01")
    assert log["x"][0] == 1.0
    assert log.timestamps[0] == np.datetime64("2024-01-01")


def test_order_only_log_is_valid_and_time_operations_explain_themselves() -> None:
    log = ia.EventLog.from_traces([["a", "b"], ["a"]])
    assert (log.has_timestamps, log.time_range, log.columns) == (
        False,
        None,
        ("case_id", "activity"),
    )
    assert log.roles.timestamp is None
    for use in (
        lambda: log.timestamps,
        lambda: log.case_durations(),
        lambda: log.trace(0).duration,
    ):
        with pytest.raises(ia.MissingRoleError, match="needs the 'timestamp' role"):
            use()
    with pytest.raises(ia.MissingRoleError, match="start_timestamp"):
        log.start_timestamps
    with pytest.raises(ia.MissingRoleError, match="resource"):
        log.resources
    assert repr(log) == "EventLog(2 cases · 3 events · 2 activities)"


def test_canonical_order_is_independent_of_input_row_order() -> None:
    rng = np.random.default_rng(3)
    n = 400
    cols = {
        "case_id": rng.integers(0, 40, n),
        "activity": rng.choice(list("abcde"), n),
        "timestamp": np.datetime64("2024-01-01", "ns")
        + rng.permutation(n).astype("timedelta64[s]"),
        "x": rng.random(n),
    }
    reference = ia.EventLog.from_columns(cols)
    for _ in range(5):
        perm = rng.permutation(n)
        shuffled = ia.EventLog.from_columns({k: v[perm] for k, v in cols.items()})
        assert_log_equal(shuffled, reference)
        assert shuffled.fingerprint() == reference.fingerprint()
    # column order does not matter either
    assert ia.EventLog.from_columns(dict(reversed(cols.items()))) == reference


def test_duplicate_timestamps_keep_input_order() -> None:
    same = "2024-01-01T00:00:00"
    log = ia.EventLog.from_records(
        [(1, "c", same), (1, "a", same), (1, "b", same), (1, "z", "2023-12-31")],
        columns=["case_id", "activity", "timestamp"],
    )
    assert log.to_traces() == [("z", "c", "a", "b")]


def test_unsorted_order_only_input_groups_stably() -> None:
    log = ia.EventLog.from_records(
        [(2, "x"), (1, "a"), (2, "y"), (1, "b"), (2, "z")], columns=["case_id", "activity"]
    )
    assert log.to_traces() == [("a", "b"), ("x", "y", "z")]


@pytest.mark.parametrize(
    ("case_ids", "expected", "kind"),
    [
        ([3, 1, 2], [1, 2, 3], "i"),
        ([10, 9, 100], [9, 10, 100], "i"),  # numeric, not lexicographic
        (["b", "a", "c"], ["a", "b", "c"], "U"),
        (["10", "9", "100"], ["10", "100", "9"], "U"),
        ([3.0, 1.0, 2.0], [1, 2, 3], "i"),  # integral floats become ints
        ([1.5, 0.5, 2.5], ["0.5", "1.5", "2.5"], "U"),
        ([1, "x", 2.5], ["1", "2.5", "x"], "U"),  # mixed types become str
        ([np.int32(2), np.int64(1), 3], [1, 2, 3], "i"),
        ([True, False, True], ["False", "True"], "U"),
        (
            [dt.date(2024, 1, 2), dt.date(2024, 1, 1), dt.date(2024, 1, 3)],
            ["2024-01-01", "2024-01-02", "2024-01-03"],
            "U",
        ),
    ],
)
def test_case_ids_are_normalized_and_sorted(
    case_ids: list[object], expected: list[object], kind: str
) -> None:
    log = ia.EventLog.from_columns({"case_id": case_ids, "activity": ["a"] * len(case_ids)})
    assert log.case_ids.tolist() == expected
    assert log.case_ids.dtype.kind == kind
    as_array = ia.EventLog.from_columns(
        {"case_id": np.array(case_ids, dtype=object), "activity": ["a"] * len(case_ids)}
    )
    assert as_array == log


@pytest.mark.parametrize(
    ("labels", "vocabulary"),
    [
        ([2, 1, 10], ("1", "10", "2")),
        ([1.5, "x", None.__class__.__name__], ("1.5", "NoneType", "x")),
        ([True, False, True], ("False", "True")),
        (["b", "a", "b"], ("a", "b")),
        ([1, "1", 1.0], ("1",)),  # labels that collide after str() merge
        (np.array([3, 1, 2]), ("1", "2", "3")),
        (np.array([b"x", b"y", b"x"]), ("x", "y")),
        (["결제", "주문", "배송"], ("결제", "배송", "주문")),
        (["", " ", "a"], ("", " ", "a")),  # empty strings are labels, not missing values
    ],
)
def test_activity_labels_are_always_str(labels: object, vocabulary: tuple[str, ...]) -> None:
    n = len(labels)  # type: ignore[arg-type]
    log = ia.EventLog.from_columns({"case_id": np.arange(n), "activity": labels})  # type: ignore[dict-item]
    assert log.activities == vocabulary
    assert all(type(a) is str for a in log.activities)
    assert log.labels.dtype.kind == "U"
    assert sorted(log.activities) == list(log.activities)


def test_timezone_aware_timestamps_become_naive_utc() -> None:
    kst = dt.timezone(dt.timedelta(hours=9))
    expected = [np.datetime64("2024-01-01T00:00"), np.datetime64("2024-01-01T01:00")]
    for values in (
        ["2024-01-01T09:00:00+09:00", "2024-01-01T01:00:00Z"],
        [dt.datetime(2024, 1, 1, 9, tzinfo=kst), dt.datetime(2024, 1, 1, 1, tzinfo=dt.UTC)],
        ["2024-01-01T09:00:00+09:00", dt.datetime(2024, 1, 1, 1)],
    ):
        log = ia.EventLog.from_columns(
            {"case_id": [1, 1], "activity": ["a", "b"], "timestamp": values}
        )
        assert log.timestamps.tolist() == [t.astype("datetime64[ns]").item() for t in expected]
        assert log.timestamps.dtype == np.dtype("datetime64[ns]")


def test_pandas_timestamps_are_understood() -> None:
    pd = pytest.importorskip("pandas")
    stamps = [
        pd.Timestamp("2024-01-01 09:00", tz="Asia/Seoul"),
        pd.Timestamp("2024-01-01 00:00:00.000000001"),
    ]
    log = ia.EventLog.from_columns({"case_id": [1, 2], "activity": ["a", "a"], "timestamp": stamps})
    assert log.timestamps[0] == np.datetime64("2024-01-01T00:00")
    assert log.timestamps[1] == np.datetime64("2024-01-01T00:00:00.000000001")
    series = pd.Series(pd.to_datetime(["2024-01-02", "2024-01-01"]))
    log = ia.EventLog.from_columns(
        {"case_id": [1, 1], "activity": ["b", "a"], "timestamp": series.to_numpy()}
    )
    assert log.to_traces() == [("a", "b")]


def test_foreign_array_likes_are_accepted_without_importing_their_library() -> None:
    pd = pytest.importorskip("pandas")
    pl = pytest.importorskip("polars")
    expected = ia.EventLog.from_columns(
        {
            "case_id": ["x", "x", "y"],
            "activity": ["b", "a", "a"],
            "timestamp": ["2024-01-02", "2024-01-01", "2024-01-03"],
            "n": [1.5, 2.5, 3.5],
        }
    )
    frame = pd.DataFrame(expected.to_columns()).iloc[[1, 0, 2]]
    assert ia.EventLog.from_columns({name: frame[name] for name in frame.columns}) == expected
    polars_frame = pl.from_pandas(frame)
    assert (
        ia.EventLog.from_columns({name: polars_frame[name] for name in polars_frame.columns})
        == expected
    )
    zoned = frame.assign(
        timestamp=frame["timestamp"].dt.tz_localize("UTC").dt.tz_convert("Asia/Seoul")
    )
    assert ia.EventLog.from_columns({name: zoned[name] for name in zoned.columns}) == expected


def test_epoch_timestamps_need_a_unit() -> None:
    cols = {"case_id": [1, 1], "activity": ["b", "a"], "timestamp": [1700000060, 1700000000]}
    with pytest.raises(ia.SchemaError, match=r"column 'timestamp'.*unit="):
        ia.EventLog.from_columns(cols)
    log = ia.EventLog.from_columns(cols, unit="s")
    assert log.to_traces() == [("a", "b")]
    assert log.case_durations().tolist() == [60.0]
    assert (
        ia.EventLog.from_columns({**cols, "timestamp": [1700000060000, 1700000000000]}, unit="ms")
        == log
    )


def test_start_timestamps_and_resources() -> None:
    log = ia.EventLog.from_records(
        [
            {
                "case": 1,
                "task": "a",
                "start_time": "2024-01-01 09:00",
                "end_time": "2024-01-01 10:00",
                "resource": "kim",
            },
            {
                "case": 1,
                "task": "b",
                "start_time": None,
                "end_time": "2024-01-01 12:00",
                "resource": "lee",
            },
        ]
    )
    assert log.roles == ia.Roles("case", "task", "end_time", "start_time", "resource")
    assert log.has_start_timestamps
    assert log.has_resources
    assert np.isnat(log.start_timestamps[1])  # a missing start is allowed
    assert log.resources.tolist() == ["kim", "lee"]
    assert log.case_durations().tolist() == [3 * 3600.0]  # from the earliest start
    assert log.trace(0).start_timestamps[0] == np.datetime64("2024-01-01T09:00")


def test_missing_values_policy() -> None:
    cols = {
        "case_id": [1, None, 2, 2, 3],
        "activity": ["a", "b", None, "c", "d"],
        "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", None],
        "x": [1, 2, 3, 4, 5],
    }
    with pytest.raises(ia.MissingValueError) as info:
        ia.EventLog.from_columns(cols)
    message = str(info.value)
    assert "3 of 5 events" in message
    assert "1 in 'case_id'" in message
    assert "1 in 'activity'" in message
    assert "1 in 'timestamp'" in message
    assert "missing='drop'" in message
    log = ia.EventLog.from_columns(cols, missing="drop")
    assert log.to_traces() == [("a",), ("c",)]
    assert log.case_ids.tolist() == [1, 2]  # case 3 lost its only event
    assert log.activities == ("a", "c")  # the vocabulary is compact
    assert log["x"].tolist() == [1, 4]
    with pytest.raises(ValueError, match="'error' or 'drop'"):
        ia.EventLog.from_columns(cols, missing="ignore")  # type: ignore[arg-type]


@pytest.mark.parametrize("missing_value", [None, float("nan"), np.nan, np.datetime64("NaT", "ns")])
def test_every_kind_of_missing_value_is_detected(missing_value: object) -> None:
    for column in ("case_id", "activity"):
        cols = {"case_id": ["x", "y"], "activity": ["a", "b"]}
        cols[column] = [cols[column][0], missing_value]  # type: ignore[list-item]
        with pytest.raises(ia.MissingValueError):
            ia.EventLog.from_columns(cols)
        assert ia.EventLog.from_columns(cols, missing="drop").n_events == 1
    floats = {"case_id": np.array([1.0, np.nan]), "activity": ["a", "b"]}
    assert ia.EventLog.from_columns(floats, missing="drop").case_ids.tolist() == [1]


def test_pandas_na_is_missing() -> None:
    pd = pytest.importorskip("pandas")
    cols = {
        "case_id": [1, 2, 3],
        "activity": ["a", pd.NA, "c"],
        "timestamp": [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), pd.NaT],
    }
    assert ia.EventLog.from_columns(cols, missing="drop").to_traces() == [("a",)]


def test_from_columns_errors() -> None:
    with pytest.raises(
        ia.SchemaError, match="same length.*'case_id' has 2 values, 'activity' has 1"
    ):
        ia.EventLog.from_columns({"case_id": [1, 2], "activity": ["a"]})
    with pytest.raises(ia.SchemaError, match="same length"):
        ia.EventLog.from_columns({"case_id": [1], "activity": ["a"], "x": [1, 2]})
    with pytest.raises(ia.SchemaError, match="mapping"):
        ia.EventLog.from_columns([{"case_id": 1}])  # type: ignore[arg-type]
    with pytest.raises(ia.SchemaError, match="names must be str"):
        ia.EventLog.from_columns({1: [1], "activity": ["a"]})  # type: ignore[dict-item]
    with pytest.raises(ia.SchemaError, match="hashable"):
        ia.EventLog.from_columns({"case_id": [[1], [2]], "activity": ["a", "b"]})
    with pytest.raises(ia.SchemaError, match="column 'timestamp'.*cannot parse 'yesterday'"):
        ia.EventLog.from_columns({"case_id": [1], "activity": ["a"], "timestamp": ["yesterday"]})
    with pytest.raises(ia.SchemaError, match="case attribute 'zz' is not a column"):
        ia.EventLog.from_columns({"case_id": [1], "activity": ["a"]}, case_attributes=["zz"])
    with pytest.raises(ia.SchemaError, match="cannot also be a case attribute"):
        ia.EventLog.from_columns({"case_id": [1], "activity": ["a"]}, case_attributes=["activity"])
    with pytest.raises(ia.SchemaError, match="not constant inside each case .*case 1"):
        ia.EventLog.from_columns(
            {"case_id": [1, 1], "activity": ["a", "b"], "x": [1, 2]}, case_attributes=["x"]
        )


def test_from_columns_accepts_any_iterable_and_extra_column_kinds() -> None:
    log = ia.EventLog.from_columns(
        {
            "case_id": (c for c in [1, 1, 2]),
            "activity": iter("aba"),
            "tags": [("x", "y"), None, ("z",)],
            "flag": [True, False, True],
            "note": ["메모", "b", "c"],
            "n": range(3),
        }
    )
    assert log["tags"].tolist() == [("x", "y"), None, ("z",)]
    assert log["flag"].dtype.kind == "b"
    assert log["note"][0] == "메모"
    assert log["n"].tolist() == [0, 1, 2]


def test_case_attributes_from_columns() -> None:
    log = ia.EventLog.from_columns(
        {
            "case_id": [2, 1, 2],
            "activity": ["a", "b", "c"],
            "tier": ["gold", "free", "gold"],
            "score": [np.nan, 1.0, np.nan],
        },
        case_attributes=["tier", "score"],
    )
    assert log.columns == ("case_id", "activity")
    assert log.case_columns == ("tier", "score")
    assert log.case_attr("tier").tolist() == ["free", "gold"]
    assert np.isnan(log.case_attr("score")[1])  # nan counts as constant
    assert log.case_attr("case_id") is log.case_ids
    with pytest.raises(
        ia.ColumnNotFoundError, match=r"'tier' is a case attribute.*log.case_attr\('tier'\)"
    ):
        log["tier"]
    with pytest.raises(
        ia.ColumnNotFoundError, match=r"'activity' is an event column.*log\['activity'\]"
    ):
        log.case_attr("activity")
    with pytest.raises(ia.ColumnNotFoundError, match="no event column 'zz'.*case_id"):
        log["zz"]
    with pytest.raises(ia.ColumnNotFoundError, match="no case attribute 'zz'"):
        log.case_attr("zz")


def test_from_records() -> None:
    log = ia.EventLog.from_records(RECORDS, case="order", activity="step", timestamp="at")
    assert log.to_traces() == [("create", "pay", "ship"), ("create", "pay")]
    tuples = [tuple(r.values()) for r in RECORDS]
    assert (
        ia.EventLog.from_records(
            tuples, columns=list(RECORDS[0]), case="order", activity="step", timestamp="at"
        )
        == log
    )
    assert (
        ia.EventLog.from_records(iter(RECORDS), case="order", activity="step", timestamp="at")
        == log
    )
    ragged = ia.EventLog.from_records(
        [{"case_id": 1, "activity": "a"}, {"case_id": 1, "activity": "b", "x": 5}]
    )
    assert ragged["x"].tolist() == [None, 5]
    picked = ia.EventLog.from_records(
        RECORDS, columns=["order", "step"], case="order", activity="step"
    )
    assert picked.columns == ("order", "step")
    with pytest.raises(ia.SchemaError, match="need their column names"):
        ia.EventLog.from_records([(1, "a")])
    with pytest.raises(ia.SchemaError, match="does not have 2 values"):
        ia.EventLog.from_records([(1, "a", 3)], columns=["case_id", "activity"])
    with pytest.raises(ia.MissingValueError):
        ia.EventLog.from_records([{"case_id": 1}, {"case_id": 1, "activity": "a"}])


def test_from_traces() -> None:
    log = ia.EventLog.from_traces([["a", "b", "c"], ["a", "c"]])
    assert log.case_ids.tolist() == [0, 1]
    assert log.to_traces() == [("a", "b", "c"), ("a", "c")]
    assert ia.EventLog.from_traces(["abc", ("a", "c")]) == log  # strings and tuples work too
    assert ia.EventLog.from_traces(iter([iter("abc"), iter("ac")])) == log
    assert ia.EventLog.from_traces([[1, 2], [2.5]]).activities == ("1", "2", "2.5")
    named = ia.EventLog.from_traces(
        [["a"], ["b"], ["c"]], case_ids=["z", "x", "y"], case_attributes={"w": [1, 2, 3]}
    )
    assert named.case_ids.tolist() == ["x", "y", "z"]
    assert named.to_traces() == [("b",), ("c",), ("a",)]
    assert named.case_attr("w").tolist() == [2, 3, 1]  # attributes follow their case
    custom = ia.EventLog.from_traces(["ab"], case="order", activity="step")
    assert custom.columns == ("order", "step")
    assert ia.EventLog.from_traces([["a"]], case_ids=np.array([7])).case_ids.tolist() == [7]
    with pytest.raises(ia.SchemaError, match="trace 1 is empty"):
        ia.EventLog.from_traces([["a"], []])
    with pytest.raises(ia.SchemaError, match="2 case ids for 1 traces"):
        ia.EventLog.from_traces([["a"]], case_ids=[1, 2])
    with pytest.raises(ia.SchemaError, match="must be unique"):
        ia.EventLog.from_traces([["a"], ["b"]], case_ids=[1, 1])
    with pytest.raises(ia.SchemaError, match="3 values for 1 traces"):
        ia.EventLog.from_traces([["a"]], case_attributes={"w": [1, 2, 3]})
    with pytest.raises(ia.SchemaError, match="clashes"):
        ia.EventLog.from_traces([["a"]], case_attributes={"activity": [1]})


def test_from_traces_synthetic_timestamps() -> None:
    log = ia.EventLog.from_traces(
        ["abc", "ab"], start="2024-01-01T08:00", step="30min", case_step="2d"
    )
    assert log.timestamps.astype("datetime64[m]").astype(str).tolist() == [
        "2024-01-01T08:00", "2024-01-01T08:30", "2024-01-01T09:00", "2024-01-03T08:00", "2024-01-03T08:30",
    ]  # fmt: skip
    assert log.case_durations().tolist() == [3600.0, 1800.0]
    assert ia.EventLog.from_traces(
        ["ab"], start=dt.datetime(2024, 1, 1), step=60
    ).case_durations().tolist() == [60.0]
    zero = ia.EventLog.from_traces(["abc"], start="2024-01-01", step=0)
    assert zero.to_traces() == [("a", "b", "c")]  # ties keep the given order
    assert (
        ia.EventLog.from_traces(["ab"], start="2024-01-01", timestamp="when").roles.timestamp
        == "when"
    )
    with pytest.raises(ia.SchemaError, match="negative"):
        ia.EventLog.from_traces(["ab"], start="2024-01-01", step=-1)


def test_from_variants() -> None:
    log = ia.EventLog.from_variants({("a", "b", "c"): 3, ("a", "c"): 1})
    assert (log.n_cases, log.n_events) == (4, 11)
    assert log.to_traces() == [("a", "b", "c")] * 3 + [("a", "c")]
    assert ia.EventLog.from_variants([("abc", 3), ("ac", 1)]) == log
    assert ia.EventLog.from_variants({"ab": 0, "c": 2}).to_variants() == {("c",): 2}
    assert ia.EventLog.from_variants(log.to_variants()) == log
    assert ia.EventLog.from_variants({}).n_cases == 0
    for bad in (-1, 1.5, True, "2"):
        with pytest.raises(ia.SchemaError, match="non-negative int"):
            ia.EventLog.from_variants({("a",): bad})  # type: ignore[dict-item]


@pytest.mark.parametrize(
    ("text", "variants"),
    [
        (
            "abcd*3, acbd*2, aed",
            {("a", "b", "c", "d"): 3, ("a", "c", "b", "d"): 2, ("a", "e", "d"): 1},
        ),
        ("abc^2;ac\nab * 3,", {("a", "b"): 3, ("a", "b", "c"): 2, ("a", "c"): 1}),
        (
            "register check pay*2, register reject",
            {("register", "check", "pay"): 2, ("register", "reject"): 1},
        ),
        ("접수 심사*2, 접수", {("접수", "심사"): 2, ("접수",): 1}),
        ("가나다*2", {("가", "나", "다"): 2}),
        ("a", {("a",): 1}),
        ("", {}),
        (" , ,", {}),
    ],
)
def test_from_text(text: str, variants: dict[tuple[str, ...], int]) -> None:
    assert ia.EventLog.from_text(text).to_variants() == variants


def test_from_text_separator_and_errors() -> None:
    assert ia.EventLog.from_text("register*2", sep=" ").to_variants() == {("register",): 2}
    assert ia.EventLog.from_text("a b, cd", sep="").to_variants() == {("a", "b"): 1, ("c", "d"): 1}
    assert ia.EventLog.from_text("a b>c d*2", sep=">").to_variants() == {("a b", "c d"): 2}
    assert ia.EventLog.from_text("ab*2", start="2024-01-01").has_timestamps
    for bad in ("abc*", "abc*x", "*3", "abc*2.5"):
        with pytest.raises(ia.ParseError, match="cannot parse trace"):
            ia.EventLog.from_text(bad)
    with pytest.raises(TypeError):
        ia.EventLog.from_text(["abc"])  # type: ignore[arg-type]


def test_empty_log() -> None:
    builders = [
        lambda: ia.EventLog.from_traces([]),
        lambda: ia.EventLog.from_variants({}),
        lambda: ia.EventLog.from_text(""),
        lambda: ia.EventLog.from_columns({"case_id": [], "activity": []}),
        lambda: ia.EventLog.from_records([], columns=["case_id", "activity"]),
        lambda: ia.EventLog.from_text("ab").filter_cases([False]),
    ]
    for build in builders:
        log = build()
        assert (log.n_cases, log.n_events, log.activities, len(log)) == (0, 0, (), 0)
        assert log.offsets.tolist() == [0]
        assert log.to_traces() == []
        assert log.to_variants() == {}
        assert log.variants().n_rows == 0
        assert log.labels.shape == log.case_index.shape == log.variant_index.shape == (0,)
        assert list(log) == []
        assert repr(log) == "EventLog(0 cases · 0 events · 0 activities)"
        assert log.describe()["value"].tolist()[:4] == [0, 0, 0, 0]
        assert log.head().n_cases == log.sample(0).n_cases == 0
        assert log == ia.EventLog.from_traces([])
        assert "EventLog" in log._repr_html_()
    timed = ia.EventLog.from_columns({"case_id": [], "activity": [], "timestamp": []})
    assert timed.has_timestamps
    assert timed.time_range is None
    assert timed.case_durations().shape == (0,)
    with pytest.raises(ia.EmptyLogError):
        ia.EventLog.from_traces([]).sample(3, replace=True)


def test_single_event_cases_and_very_long_traces() -> None:
    singles = ia.EventLog.from_traces([["a"], ["b"], ["a"]], start="2024-01-01")
    assert singles.case_lengths.tolist() == [1, 1, 1]
    assert singles.case_durations().tolist() == [0.0, 0.0, 0.0]
    assert singles.to_variants() == {("a",): 2, ("b",): 1}
    assert ia.DFG.from_log(singles).n_edges == 0
    long = ia.EventLog.from_traces([list("ab") * 50_000, ["a"]])
    assert long.case_lengths.tolist() == [100_000, 1]
    assert long.variants()["cases"].tolist() == [1, 1]
    assert len(long.to_traces()[0]) == 100_000
    assert ia.DFG.from_log(long).edges == {("a", "b"): 50_000, ("b", "a"): 49_999}
