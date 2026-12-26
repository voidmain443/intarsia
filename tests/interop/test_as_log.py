"""``as_log``: every kind of input gives the same log."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import datetime as dt
import decimal
import sqlite3
import subprocess
import sys
import uuid
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from hypothesis import given

import intarsia as ia
from intarsia.testing import assert_log_equal
from intarsia.testing import strategies as ist

pd = pytest.importorskip("pandas")
pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")
duckdb = pytest.importorskip("duckdb")

T0 = dt.datetime(2024, 1, 1, 9, 0)
COLUMNS: dict[str, list[Any]] = {
    "case_id": ["주문-2", "주문-1", "주문-1", "주문-2", "주문-1"],
    "activity": ["접수", "접수", "결제 💳", '취소, "고객"', "배송"],
    "timestamp": [T0 + dt.timedelta(minutes=m) for m in (5, 0, 7, 9, 30)],
    "resource": ["kim", None, "lee", "kim", None],
    "amount": [10, 20, None, 40, 50],
    "price": [1.5, 2.0, None, 4.25, 0.0],
    "vip": [True, False, True, True, False],
    "seen": [dt.date(2024, 1, 1), None, dt.date(2024, 1, 3), None, dt.date(2024, 1, 5)],
}
ROWS = [dict(zip(COLUMNS, row, strict=True)) for row in zip(*COLUMNS.values(), strict=True)]


class OnlyCapsule:
    """An unknown library that offers nothing but the Arrow stream interface."""

    def __init__(self, table: Any) -> None:
        self._table = table

    def __arrow_c_stream__(self, requested_schema: object = None) -> object:
        return self._table.__arrow_c_stream__(requested_schema)


class OnlyInterchange:
    """An unknown library that offers nothing but the dataframe interchange protocol."""

    def __init__(self, frame: Any) -> None:
        self._frame = frame

    def __dataframe__(self, nan_as_null: bool = False, allow_copy: bool = True) -> Any:
        return self._frame.__dataframe__(nan_as_null, allow_copy)


def _nullable_pandas() -> Any:
    frame = pd.DataFrame(COLUMNS)
    return frame.astype({"amount": "Int64", "price": "Float64", "vip": "boolean"})


def _categorical_pandas() -> Any:
    frame = pd.DataFrame(COLUMNS).astype({"activity": "category", "resource": "category"})
    frame["activity"] = frame["activity"].cat.add_categories("never used")
    return frame


def _duckdb() -> Any:
    table = pa.table(COLUMNS)
    connection = duckdb.connect()
    return connection.from_arrow(table)


KINDS: dict[str, Callable[[], Any]] = {
    "dict of columns": lambda: COLUMNS,
    "dict of numpy": lambda: {k: np.array(v, dtype=object) for k, v in COLUMNS.items()},
    "dict of pandas series": lambda: dict(pd.DataFrame(COLUMNS).items()),
    "dict of polars series": lambda: {s.name: s for s in pl.DataFrame(COLUMNS)},
    "dict of arrow arrays": lambda: {k: pa.array(v) for k, v in COLUMNS.items()},
    "dict of iterables": lambda: {k: iter(v) for k, v in COLUMNS.items()},
    "list of dicts": lambda: ROWS,
    "generator of dicts": lambda: (row for row in ROWS),
    "namedtuples": lambda: [collections.namedtuple("Event", list(COLUMNS))(**r) for r in ROWS],
    "intarsia table": lambda: ia.Table(COLUMNS),
    "pandas": lambda: pd.DataFrame(COLUMNS),
    "pandas object": lambda: pd.DataFrame(COLUMNS, dtype=object),
    "pandas nullable": _nullable_pandas,
    "pandas categorical": _categorical_pandas,
    "pandas arrow": lambda: pa.table(COLUMNS).to_pandas(types_mapper=pd.ArrowDtype),
    "pandas index": lambda: pd.DataFrame(COLUMNS).set_index("case_id"),
    "polars": lambda: pl.DataFrame(COLUMNS),
    "polars lazy": lambda: pl.LazyFrame(COLUMNS),
    "polars categorical": lambda: pl.DataFrame(COLUMNS).with_columns(
        pl.col("activity").cast(pl.Categorical),
        pl.col("resource").cast(pl.Enum(["zoe", "lee", "kim"])),
        pl.col("amount").cast(pl.UInt8),
    ),
    "arrow table": lambda: pa.table(COLUMNS),
    "arrow batch": lambda: pa.table(COLUMNS).to_batches()[0],
    "arrow reader": lambda: pa.table(COLUMNS).to_reader(max_chunksize=2),
    "arrow dictionary": lambda: pa.table(
        {k: pa.array(v).dictionary_encode() for k, v in COLUMNS.items()}
    ),
    "arrow chunks": lambda: pa.concat_tables(
        [
            pa.table(
                {
                    k: pa.array(v[i : i + 2]).cast(pa.array(v).type).dictionary_encode()
                    for k, v in COLUMNS.items()
                }
            )
            for i in (0, 2, 4)
        ]
    ),
    "duckdb": _duckdb,
    "capsule": lambda: OnlyCapsule(pa.table(COLUMNS)),
}


@pytest.fixture(scope="module")
def expected() -> ia.EventLog:
    order = [1, 2, 4, 0, 3]
    stamps = np.array(COLUMNS["timestamp"], dtype="datetime64[ns]")
    return ia.EventLog.from_columns(
        {
            "case_id": [COLUMNS["case_id"][i] for i in order],
            "activity": [COLUMNS["activity"][i] for i in order],
            "timestamp": stamps[order],
            "resource": np.array([None, "lee", None, "kim", "kim"], dtype=object),
            "amount": np.array([20, np.nan, 50, 10, 40]),
            "price": np.array([2.0, np.nan, 0.0, 1.5, 4.25]),
            "vip": np.array([False, True, False, True, True]),
            "seen": np.array(
                ["NaT", "2024-01-03", "2024-01-05", "2024-01-01", "NaT"], dtype="datetime64[ns]"
            ),
        }
    )


@pytest.mark.parametrize("kind", KINDS)
def test_every_table_kind_gives_an_equal_log(kind: str, expected: ia.EventLog) -> None:
    log = ia.as_log(KINDS[kind]())
    assert_log_equal(log, expected)
    assert log.fingerprint() == expected.fingerprint()


def test_interchange_protocol(expected: ia.EventLog) -> None:
    simple = [c for c in COLUMNS if c not in ("seen",)]
    frame = pd.DataFrame({k: COLUMNS[k] for k in simple})
    assert_log_equal(ia.as_log(OnlyInterchange(frame)), expected.drop_columns("seen"))


def test_database_cursor(expected: ia.EventLog) -> None:
    names = ("case_id", "activity", "timestamp", "resource", "amount", "price")
    rows = [[str(r[n]) if n == "timestamp" else r[n] for n in names] for r in ROWS]
    with contextlib.closing(sqlite3.connect(":memory:")) as connection:
        cursor = connection.execute(f"create table e ({', '.join(names)})")
        with pytest.raises(ia.SchemaError, match="execute a SELECT"):
            ia.as_log(cursor)
        connection.executemany("insert into e values (?, ?, ?, ?, ?, ?)", rows)
        log = ia.as_log(connection.execute("select * from e"))
    assert_log_equal(log, expected.drop_columns("vip", "seen"))


def test_a_library_that_only_converts(expected: ia.EventLog) -> None:
    class Spark:
        def toPandas(self) -> Any:
            return pd.DataFrame(COLUMNS)

    assert_log_equal(ia.as_log(Spark()), expected)


def test_structured_array_and_dataclasses() -> None:
    rows = [(2, "b", "2024-01-02"), (1, "a", "2024-01-01")]
    array = np.array(rows, dtype=[("case_id", "i4"), ("activity", "U5"), ("timestamp", "M8[D]")])

    @dataclasses.dataclass
    class Event:
        case_id: int
        activity: str
        timestamp: str

    a, b, c = ia.as_log(array), ia.as_log([Event(*r) for r in rows]), ia.as_log(rows)
    assert a == b == c
    assert a.case_ids.tolist() == [1, 2]


@given(ist.event_logs(attributes=True))
def test_round_trip_through_every_library(log: ia.EventLog) -> None:
    assert_log_equal(ia.as_log(log.to_arrow()), log)
    if log.n_events == 0:
        return
    options: dict[str, Any] = {"case_attributes": ["segment"]}
    assert_log_equal(ia.as_log(log.to_pandas(), **options), log)
    assert_log_equal(ia.as_log(log.to_polars(), **options), log)
    assert_log_equal(ia.as_log(log.to_columns(case_attributes=True), **options), log)


# ------------------------------------------------------------------ dtypes


@pytest.mark.parametrize(
    "make",
    [
        lambda s: pd.DataFrame({"case_id": [1, 1], "activity": ["a", "b"], "timestamp": s}),
        lambda s: pl.from_pandas(
            pd.DataFrame({"case_id": [1, 1], "activity": ["a", "b"], "timestamp": s})
        ),
        lambda s: pa.table({"case_id": [1, 1], "activity": ["a", "b"], "timestamp": pa.array(s)}),
        lambda s: {"case_id": [1, 1], "activity": ["a", "b"], "timestamp": list(s)},
    ],
)
def test_aware_timestamps_become_utc(make: Callable[[Any], Any]) -> None:
    stamps = pd.Series(pd.to_datetime(["2024-01-01 09:00", "2024-07-01 09:00"])).dt.tz_localize(
        "Europe/Berlin"
    )
    log = ia.as_log(make(stamps))
    assert log.timestamps.astype("M8[m]").astype(str).tolist() == [
        "2024-01-01T08:00",
        "2024-07-01T07:00",
    ]


def test_nanoseconds_survive() -> None:
    stamp = "2024-01-01T00:00:00.123456789"
    frame = pd.DataFrame({"case_id": [1], "activity": ["a"], "timestamp": [pd.Timestamp(stamp)]})
    for data in (frame, pl.from_pandas(frame), pa.Table.from_pandas(frame), frame.to_dict("list")):
        assert str(ia.as_log(data).timestamps[0]) == stamp


def test_odd_types_agree_across_libraries() -> None:
    columns = {
        "case_id": [1, 1, 2],
        "activity": ["a", "b", "a"],
        "price": [decimal.Decimal("1.50"), None, decimal.Decimal("3.25")],
        "tags": [["x", "y"], None, []],
        "info": [{"k": 1}, {"k": 2}, None],
        "wait": [dt.timedelta(hours=1), None, dt.timedelta(seconds=3)],
        "flag": [True, None, False],
        "big": [2**60 + 1, None, 3],
    }
    logs = [
        ia.as_log(columns),
        ia.as_log(pa.table(columns)),
        ia.as_log(pl.DataFrame(columns)),
        ia.as_log(pd.DataFrame(columns, dtype=object)),
        ia.as_log(duckdb.connect().from_arrow(pa.table(columns))),
    ]
    first = logs[0]
    assert first["price"].dtype == np.float64
    assert first["wait"].dtype == np.dtype("m8[ns]")
    assert first["tags"].tolist() == [("x", "y"), None, ()]
    assert first["info"].tolist() == [{"k": 1}, {"k": 2}, None]
    assert first["big"].tolist() == [2**60 + 1, None, 3]
    for other in logs[1:4]:
        assert_log_equal(other, first)
    assert_log_equal(logs[4].drop_columns("big"), first.drop_columns("big"))


def test_duckdb_sums_and_uuids() -> None:
    relation = duckdb.connect().sql(
        "select k as case_id, 'a' as activity, sum(v) as total, "
        "'6a2f41a3-c54c-fce8-32d2-0324e1c32e22'::uuid as u "
        "from (values (1, 2), (1, 3), (2, 4)) t(k, v) group by k"
    )
    log = ia.as_log(relation)
    assert log["total"].dtype == np.int64
    assert log["total"].tolist() == [5, 4]
    same = ia.as_log({**log.to_columns(), "u": [uuid.UUID(u) for u in log["u"].tolist()]})
    assert_log_equal(same, log)


def test_whole_decimals_and_floats_are_integer_case_ids() -> None:
    frame = pd.DataFrame({"case_id": [1.0, 2.0], "activity": ["a", "b"]})
    assert ia.as_log(frame).case_ids.dtype == np.int64
    table = pa.table(
        {"case_id": pa.array([1, 2]).cast(pa.decimal128(38, 0)), "activity": ["a", "b"]}
    )
    assert ia.as_log(table).case_ids.tolist() == [1, 2]


def test_placeholder_dates_stay_in_other_columns() -> None:
    rows = [{"case_id": 1, "activity": "a", "due": dt.datetime(9999, 12, 31)}]
    for data in (rows, pl.DataFrame(rows), pa.Table.from_pylist(rows)):
        assert str(ia.as_log(data)["due"][0]) == "9999-12-31T00:00:00.000000"
        with pytest.raises(ia.SchemaError, match="outside the supported range"):
            ia.as_log(data, timestamp="due")


def test_one_long_text_does_not_explode_memory() -> None:
    n = 3000
    notes = ["short"] * (n - 1) + ["x" * 200_000]
    log = ia.as_log({"case_id": list(range(n)), "activity": ["a"] * n, "note": notes})
    assert log["note"].dtype == object
    assert len(log["note"][-1]) == 200_000


def test_input_is_not_modified_or_aliased() -> None:
    cost = np.array([1.0, 2.0])
    log = ia.as_log({"case_id": [1, 2], "activity": ["a", "b"], "cost": cost})
    cost[0] = 99
    assert cost.flags.writeable
    assert log["cost"].tolist() == [1.0, 2.0]


# ------------------------------------------------------------------ timestamps


def test_text_and_epoch_timestamps() -> None:
    base = {"case_id": [1, 1], "activity": ["a", "b"]}
    want = ia.as_log({**base, "timestamp": ["2024-01-31 10:00", "2024-02-01 11:30"]})
    same = [
        ia.as_log(
            {**base, "timestamp": ["31/01/2024 10:00", "01/02/2024 11:30"]},
            timestamp_format="%d/%m/%Y %H:%M",
        ),
        ia.as_log(
            {**base, "timestamp": ["Jan 31 2024 10:00AM", "Feb 1 2024 11:30AM"]},
            timestamp_format="%b %d %Y %I:%M%p",
        ),
        ia.as_log(
            {**base, "timestamp": ["202401311000", "202402011130"]}, timestamp_format="%Y%m%d%H%M"
        ),
        ia.as_log(
            {**base, "timestamp": [202401311000, 202402011130]}, timestamp_format="%Y%m%d%H%M"
        ),
        ia.as_log({**base, "timestamp": [1706695200, 1706787000]}, unit="s"),
        ia.as_log({**base, "timestamp": ["2024-01-31 10:00:00 UTC", "2024-02-01 11:30:00 UTC"]}),
        ia.as_log(
            {**base, "timestamp": ["2024-01-31 19:00 +0900", "2024-02-01 20:30 +0900"]},
            timestamp_format="%Y-%m-%d %H:%M %z",
        ),
    ]
    for log in same:
        assert_log_equal(log, want)


@pytest.mark.parametrize("bad", ["2024-02-30", "2024-13-01", "x024-01-01"])
def test_timestamp_format_checks_the_calendar(bad: str) -> None:
    with pytest.raises(ia.SchemaError, match="does not match timestamp_format"):
        ia.as_log(
            {"case_id": [1], "activity": ["a"], "timestamp": [bad]}, timestamp_format="%Y-%m-%d"
        )


def test_unreadable_timestamps_name_the_fix() -> None:
    data = {"case_id": [1], "activity": ["a"], "timestamp": ["31/01/2024"]}
    with pytest.raises(ia.SchemaError, match=r"column 'timestamp'.*31/01/2024.*timestamp_format="):
        ia.as_log(data)
    with pytest.raises(ia.SchemaError, match="unit='s'"):
        ia.as_log({**data, "timestamp": [1706695200]})
    with pytest.raises(ia.SchemaError, match="outside the supported range"):
        ia.as_log({**data, "timestamp": ["9999-12-31"]})


def test_missing_values_policy() -> None:
    data = {"case_id": ["a", None], "activity": ["x", "y"], "timestamp": ["2024-01-01", ""]}
    with pytest.raises(ia.MissingValueError, match="missing='drop'"):
        ia.as_log(data)
    assert ia.as_log(data, missing="drop").n_events == 1


# ------------------------------------------------------------------ plain Python shapes


def test_sequences_and_variants() -> None:
    traces = [["a", "b", "c"], ["a", "c"]]
    want = ia.EventLog.from_traces(traces)
    assert ia.as_log(traces) == want
    assert ia.as_log([tuple(t) for t in traces]) == want
    assert ia.as_log(tuple(traces)) == want
    assert ia.as_log(iter(want)) == want  # Trace objects
    assert ia.as_log({("a", "b", "c"): 1, ("a", "c"): 1}) == want
    assert ia.as_log({0: ["a", "b", "c"], 1: ["a", "c"]}) == want
    counter = collections.Counter({("a", "b"): 3})
    assert ia.as_log(counter).n_cases == 3
    named = ia.as_log({"c1": ["a", "b"], "c2": ["a", "c"]})
    assert named.case_ids.tolist() == ["c1", "c2"]


def test_case_mapping_with_times() -> None:
    log = ia.as_log({"c1": [("b", "2024-01-02"), ("a", "2024-01-01")]})
    assert log.to_traces() == [("a", "b")]
    assert log.has_timestamps


def test_tuples_as_events() -> None:
    assert ia.as_log([(1, "a"), (2, "a"), (1, "b")]).to_traces() == [("a", "b"), ("a",)]
    timed = ia.as_log([("c", "b", T0 + dt.timedelta(1)), ("c", "a", T0)])
    assert timed.to_traces() == [("a", "b")]
    texts = ia.as_log([("c", "b", "2024-01-02"), ("c", "a", "2024-01-01")])
    assert texts.to_traces() == [("a", "b")]
    rows = [("c", "a", "kim", 3)]
    log = ia.as_log(rows, columns=["case_id", "activity", "who", "n"], resource="who")
    assert log.resources.tolist() == ["kim"]
    with pytest.raises(ia.SchemaError, match="need names"):
        ia.as_log([(1, "a", "kim", 3)])


def test_ambiguous_pairs_must_be_named() -> None:
    pairs = [("c1", "a"), ("c1", "b")]
    with pytest.raises(ia.SchemaError, match="shape='traces'"):
        ia.as_log(pairs)
    assert ia.as_log(pairs, columns=["case_id", "activity"]).to_traces() == [("a", "b")]
    assert ia.as_log(pairs, shape="records").n_cases == 1
    assert ia.as_log(pairs, shape="traces").n_cases == 2
    with pytest.raises(ia.SchemaError, match="may hold"):
        ia.as_log([(1, 2), (1, 3)])
    # Evidence for traces: a label occurs in both places, or the lengths differ.
    assert ia.as_log([("a", "b"), ("b", "c")]).n_cases == 2
    assert ia.as_log([("a", "b"), ("a",)]).n_cases == 2
    assert ia.as_log([("a", "b", "c"), ("a", "c", "b")]).n_cases == 2


def test_columns_are_never_mistaken_for_cases() -> None:
    with pytest.raises(ia.SchemaError, match="Cannot infer the 'case' role"):
        ia.as_log({"order": ["o1", "o1"], "step": ["a", "b"]})
    log = ia.as_log({"order": ["o1", "o1"], "what": ["a", "b"]}, case="order", activity="what")
    assert log.to_traces() == [("a", "b")]


def test_strings_are_never_split_silently() -> None:
    for data in (["register", "pay"], {"abc": 3}, {"c1": "abc"}):
        with pytest.raises(ia.SchemaError, match="does not split strings"):
            ia.as_log(data)


def test_one_row_per_case_with_list_cells() -> None:
    frame = pl.DataFrame(
        {
            "case_id": [2, 1],
            "activity": [["a", "b"], ["a"]],
            "timestamp": [[T0, T0 + dt.timedelta(1)], [T0]],
            "country": ["KR", "DE"],
        }
    )
    log = ia.as_log(frame, case_attributes=["country"])
    assert log.to_traces() == [("a",), ("a", "b")]
    assert log.case_attr("country").tolist() == ["DE", "KR"]
    assert ia.as_log(frame.to_pandas(), case_attributes=["country"]) == log


def test_event_log_passes_through() -> None:
    log = ia.as_log(COLUMNS)
    assert ia.as_log(log) is log
    assert ia.as_log(log, resource=None).roles.resource is None
    assert ia.as_log(log.drop_columns("vip"), case_attributes=[]).roles == log.roles


def test_empty_inputs() -> None:
    assert ia.as_log([]).n_cases == 0
    assert ia.as_log({}).n_cases == 0
    empty = pd.DataFrame({"case_id": [], "activity": [], "timestamp": []})
    for data in (empty, pl.from_pandas(empty), pa.Table.from_pandas(empty), empty.to_dict("list")):
        log = ia.as_log(data)
        assert (log.n_cases, log.n_events, log.has_timestamps) == (0, 0, True)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (42, "cannot read a int"),
        (None, "cannot read a NoneType"),
        (b"abc", "cannot read a bytes"),
        ([1, 2, 3], "list of int"),
        ([{"case_id": 1, "activity": "a"}, 5], "contains a int"),
        ([ia.EventLog.from_text("a")], "concat"),
        ({"case_id": [1, 2], "activity": ["a"]}, "same length"),
        ({"x": [1], "y": [2]}, "case=<case column>"),
        ({"case_id": 1.5, "activity": 2.5}, "single value"),
        (np.zeros((2, 2, 2)), "two dimensions"),
    ],
)
def test_errors_say_what_to_do(data: Any, message: str) -> None:
    with pytest.raises(ia.SchemaError, match=message):
        ia.as_log(data)


def test_frame_errors() -> None:
    twice = pd.DataFrame([[1, "a", "b"]], columns=["case_id", "activity", "activity"])
    with pytest.raises(ia.SchemaError, match="unique"):
        ia.as_log(twice)
    with pytest.raises(ia.SchemaError, match=r"as_log\(data, case="):
        ia.as_log(pd.DataFrame({"x": [1], "y": ["a"]}))
    with pytest.raises(TypeError, match="only when the data is a path"):
        ia.as_log([["a"]], delimiter=";")
    with pytest.raises(ia.OptionError, match="shape must be one of"):
        ia.as_log([["a"]], shape="nope")  # type: ignore[arg-type]
    with pytest.raises(ia.SchemaError, match="no columns"):
        ia.as_log([["a"]], shape="traces", case="x")


def test_paths(tmp_path: Any) -> None:
    log = ia.as_log(COLUMNS)
    ia.write_csv(log, tmp_path / "log.csv", delimiter=";")
    assert_log_equal(ia.as_log(tmp_path / "log.csv"), log)
    assert_log_equal(ia.as_log(str(tmp_path / "log.csv"), delimiter=";", resource="resource"), log)
    with pytest.raises(FileNotFoundError, match=r"nothing\.csv"):
        ia.as_log("nothing.csv")
    with pytest.raises(ia.SchemaError, match="cannot tell the format"):
        ia.as_log("abc, abd")


NO_FRAMES = """
import sys, tempfile, pathlib, io
for name in ("pandas", "polars", "pyarrow", "duckdb"):
    sys.modules[name] = None  # makes "import <name>" fail
import intarsia as ia

rows = [{"order": 1, "step": "a", "at": "2024-01-01"}, {"order": 1, "step": "b", "at": "2024-01-02"}]
log = ia.as_log(rows, case="order", activity="step", timestamp="at")
assert log.to_traces() == [("a", "b")]
assert ia.as_log([["a", "b"]]).n_events == 2
with tempfile.TemporaryDirectory() as folder:
    folder = pathlib.Path(folder)
    for name in ("l.csv", "l.csv.gz", "l.jsonl", "l.xes", "l.xes.gz", "l.json"):
        ia.io.write(log, folder / name)
        options = {} if "xes" in name or name == "l.json" else dict(case="order", activity="step", timestamp="at")
        assert ia.io.read(folder / name, **options).equals(log), name
    ia.write_csv(ia.concat([log.take_cases([0] * 40000, reindex=True)]), folder / "big.csv")
    assert ia.read_csv(folder / "big.csv", case="order", activity="step", timestamp="at").n_events == 80000
    for call in (lambda: ia.io.write_parquet(log, folder / "l.parquet"), log.to_pandas, log.to_polars, log.to_arrow):
        try:
            call()
        except ia.OptionalDependencyError as error:
            assert "pip install" in str(error)
        else:
            raise AssertionError("expected OptionalDependencyError")
print("ok")
"""


def test_no_dataframe_library_is_needed() -> None:
    done = subprocess.run(
        [sys.executable, "-W", "error", "-c", NO_FRAMES],
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_capsule_through_polars_without_pyarrow(expected: ia.EventLog) -> None:
    code = """
import sys
sys.modules["pyarrow"] = None
import polars as pl, intarsia as ia
class Only:
    def __init__(self, t): self.t = t
    def __arrow_c_stream__(self, s=None): return self.t.__arrow_c_stream__(s)
assert ia.as_log(Only(pl.DataFrame({"case_id": [1], "activity": ["a"]}))).to_traces() == [("a",)]
import duckdb
rel = duckdb.sql("select 1 as case_id, 'a' as activity, timestamptz '2024-01-01 00:00:00+00' as ts")
log = ia.as_log(rel)
con = duckdb.connect()
assert ia.as_log(ia.interop.to_duckdb(log, con, "t")).equals(log)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("value", [1706695200000, -(10**12), 1e300])
def test_epoch_numbers_with_the_wrong_unit_do_not_wrap_around(value: float) -> None:
    with pytest.raises(ia.SchemaError, match="another unit"):
        ia.as_log({"case_id": [1, 1], "activity": ["a", "b"], "timestamp": [1, value]}, unit="s")


def test_unnamed_table_rows() -> None:
    want = [("a", "b")]
    assert ia.as_log(np.array([[1, "a"], [1, "b"]], dtype=object)).to_traces() == want
    assert ia.as_log([[1, "a"], [1, "b"]]).to_traces() == want  # rows, as JSON delivers them
    with pytest.raises(ia.SchemaError, match="Say which one you mean"):
        ia.as_log(np.array([["c", "a"], ["c", "b"]]))
    assert ia.as_log([["c", "a"], ["c", "b"]]).to_traces() == [("c", "a"), ("c", "b")]
    assert ia.as_log([[1, 2], [1, 3]]).to_traces() == [("1", "2"), ("1", "3")]


def test_masked_scalars_are_missing() -> None:
    gap = np.ma.masked  # what list() of a masked array holds
    log = ia.as_log(
        {
            "case_id": [1, 1, 1],
            "activity": ["a", "b", "c"],
            "n": [1, gap, 3],
            "s": ["x", gap, "y"],
            "nested": [(1, gap), gap, (2,)],
        }
    )
    assert log["n"].tolist()[::2] == [1.0, 3.0]
    assert np.isnan(log["n"][1])
    assert log["s"].tolist() == ["x", None, "y"]
    assert log["nested"].tolist() == [(1, None), None, (2,)]
