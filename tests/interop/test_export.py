"""Exports keep names, types and content."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia.interop import to_arrow, to_duckdb, to_pandas, to_polars
from intarsia.testing import assert_log_equal

pd = pytest.importorskip("pandas")
pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")
duckdb = pytest.importorskip("duckdb")


@pytest.fixture
def log() -> ia.EventLog:
    return ia.as_log(
        {
            "주문": ["b", "a", "a"],
            "step": ["접수", "결제", "접수"],
            "at": ["2024-01-01", "2024-01-03", "2024-01-02"],
            "who": ["kim", None, "lee"],
            "n": [1, 2, 3],
            "x": [0.5, None, 1.5],
            "ok": [True, None, False],
            "tags": [("u", "v"), None, ()],
            "wait": np.array([1, 2, "NaT"], dtype="m8[s]"),
            "tier": ["gold", "free", "free"],
        },
        case="주문",
        activity="step",
        timestamp="at",
        resource="who",
        case_attributes=["tier"],
    )


def test_pandas(log: ia.EventLog) -> None:
    frame = to_pandas(log)
    assert list(frame.columns) == [*log.columns, "tier"]
    assert isinstance(frame["step"].dtype, pd.CategoricalDtype)
    assert frame["at"].dtype == np.dtype("M8[ns]")
    assert frame["n"].dtype == np.int64
    assert frame["tier"].tolist() == ["free", "free", "gold"]
    assert list(to_pandas(log, case_attributes=False).columns) == list(log.columns)
    assert to_pandas(log, categorical=False)["step"].tolist() == log.labels.tolist()
    frame.loc[0, "n"] = 7  # the frame is a copy the user may change
    assert log["n"].tolist() == [3, 2, 1]
    assert log.to_pandas().shape == (3, 10)


def test_polars(log: ia.EventLog) -> None:
    frame = to_polars(log)
    assert frame.columns == [*log.columns, "tier"]
    assert frame.schema["step"] == pl.Categorical
    assert frame.schema["at"] == pl.Datetime("ns")
    assert frame.schema["tags"] == pl.List(pl.String)
    assert frame["x"].null_count() == 1
    assert to_polars(log, categorical=False).schema["step"] == pl.String


def test_arrow(log: ia.EventLog) -> None:
    table = to_arrow(log)
    assert table.column_names == [*log.columns, "tier"]
    assert pa.types.is_dictionary(table.schema.field("step").type)
    assert table.schema.field("at").type == pa.timestamp("ns")
    assert table.schema.field("ok").type == pa.bool_()
    assert table["x"].null_count == 1


def test_back_again(log: ia.EventLog) -> None:
    roles: Any = {k: v for k, v in log.roles.as_dict().items() if v is not None}
    options: Any = {**roles, "case_attributes": ["tier"]}
    assert_log_equal(ia.as_log(to_arrow(log)), log)
    assert_log_equal(ia.as_log(to_pandas(log), **options), log)
    assert_log_equal(ia.as_log(to_polars(log), **options), log)
    with duckdb.connect() as connection:
        relation = to_duckdb(log, connection, 'my "log"')
        assert_log_equal(ia.as_log(relation, **options), log)


def test_arrow_metadata_is_a_default_not_a_rule(log: ia.EventLog) -> None:
    table = to_arrow(log)
    assert ia.as_log(table, activity="who", missing="drop").roles.activity == "who"
    assert ia.as_log(table, case_attributes=[]).case_columns == ()
    renamed = table.rename_columns(["case_id", "activity", *table.column_names[2:]])
    assert ia.as_log(renamed, timestamp="at").roles.case == "case_id"
    edited = table.set_column(9, "tier", pa.array(["x", "y", "z"]))
    assert "tier" in ia.as_log(edited)


def test_duckdb_replace(log: ia.EventLog) -> None:
    with duckdb.connect() as connection:
        to_duckdb(log, connection, "log")
        with pytest.raises(ia.SchemaError, match="replace=True"):
            to_duckdb(log, connection, "log")
        relation = to_duckdb(log.head(1), connection, "log", replace=True)
        assert len(relation.fetchall()) == 2
    with pytest.raises(TypeError, match="connection"):
        to_duckdb(log, "file.db", "log")


def test_mixed_types_and_empty_logs() -> None:
    mixed = ia.as_log({"case_id": [1, 1], "activity": ["a", "b"], "v": [1, "x"]})
    assert to_arrow(mixed)["v"].to_pylist() == ["1", "x"]
    assert to_polars(mixed)["v"].to_list() == ["1", "x"]
    assert to_pandas(mixed)["v"].tolist() == [1, "x"]
    empty = ia.EventLog.from_traces([], start="2024-01-01")
    for export in (to_pandas, to_polars, to_arrow):
        assert_log_equal(ia.as_log(export(empty)), empty)
    with pytest.raises(TypeError, match="EventLog"):
        to_pandas([1])  # type: ignore[arg-type]


def test_broken_unicode_is_reported() -> None:
    log = ia.EventLog.from_traces([["\ud800"]])
    for export in (log.to_arrow, log.to_polars):
        with pytest.raises(ia.SchemaError, match="not valid Unicode"):
            export()


CUSTOM = {
    "Order No": ["o1", "o1", "o2"],
    "Step Name": ["a", "b", "a"],
    "When": ["2024-01-01", "2024-01-02", "2024-01-03"],
    "Who": ["kim", None, "lee"],
    "country": ["KR", "KR", "DE"],
}


def custom_log() -> ia.EventLog:
    return ia.as_log(
        CUSTOM,
        case="Order No",
        activity="Step Name",
        timestamp="When",
        resource="Who",
        case_attributes=["country"],
    )


def test_pandas_remembers_the_roles() -> None:
    log = custom_log()
    frame = log.to_pandas()
    assert_log_equal(ia.as_log(frame), log)
    assert_log_equal(ia.as_log(log.to_pandas(categorical=False)), log)
    assert_log_equal(ia.as_log(frame.set_index("Order No")), log)
    # What people do with a frame in between.
    kept = ia.as_log(frame[frame["country"] == "KR"].assign(price=1.5).sort_values("When"))
    assert kept.roles == log.roles
    assert kept.case_columns == ("country",)
    assert kept.to_traces() == [("a", "b")]
    json.dumps(frame.attrs)  # DataFrame.to_parquet() needs that


def test_remembered_roles_give_way() -> None:
    log = custom_log()
    frame = log.to_pandas()
    # Explicit arguments win over the memory, role by role.
    assert ia.as_log(frame, resource=None).roles == log.roles.replace(resource=None)
    swapped = ia.as_log(frame, activity="Who", missing="drop")
    assert swapped.roles == log.roles.replace(activity="Who", resource=None)
    assert ia.as_log(frame, case_attributes=[]).case_columns == ()
    # A column that is gone leaves its role to inference; the others are still known.
    assert ia.as_log(frame.drop(columns="Who")).roles == log.roles.replace(resource=None)
    renamed = frame.rename(columns={"When": "timestamp", "Order No": "case_id"})
    assert ia.as_log(renamed).roles == log.roles.replace(case="case_id", timestamp="timestamp")
    with pytest.raises(ia.SchemaError, match="Cannot infer the 'activity' role from the columns"):
        ia.as_log(frame.rename(columns={"Step Name": "x y"}))
    assert ia.as_log(frame.rename(columns={"Step Name": "x y"}), activity="x y").n_events == 3
    # A case attribute that no longer is one stays an event column.
    edited = frame.assign(country=["KR", "US", "DE"])
    assert ia.as_log(edited).case_columns == ()
    for damaged in (None, "x", {"roles": 3}, {"roles": {"case": 5, "color": "x"}}):
        frame.attrs["intarsia"] = damaged
        with pytest.raises(ia.SchemaError, match="Cannot infer the 'case' role"):
            ia.as_log(frame)


CONTAINERS: dict[str, Any] = {
    "pandas": lambda log: pd.DataFrame(log.to_columns(case_attributes=True)),
    "polars": lambda log: log.to_polars(),
    "polars lazy": lambda log: log.to_polars(categorical=False).lazy(),
    "arrow": lambda log: log.to_arrow().replace_schema_metadata(None),
    "dict": lambda log: log.to_columns(case_attributes=True),
    "records": lambda log: log.to_records(case_attributes=True),
    "duckdb": lambda log: to_duckdb(log, duckdb.connect(), "events"),
}


@pytest.mark.parametrize("kind", CONTAINERS)
def test_roles_of_another_log(kind: str) -> None:
    log = custom_log()
    make = CONTAINERS[kind]
    assert_log_equal(ia.as_log(make(log), roles=log), log)
    want = ia.as_log(make(log), case="Order No", activity="Step Name", timestamp="When",
                     start_timestamp=None, resource="Who")  # fmt: skip
    assert_log_equal(ia.as_log(make(log), roles=log.roles, case_attributes=[]), want)
    assert_log_equal(ia.as_log(make(log), roles=log.roles.as_dict()), want)
    assert ia.as_log(make(log), roles=log, resource=None).roles.resource is None


@pytest.mark.parametrize("name", ["l.csv", "l.jsonl", "l.xes", "l.parquet", "l.json"])
def test_roles_of_another_log_for_files(tmp_path: Any, name: str) -> None:
    log = custom_log()
    ia.io.write(log, tmp_path / name)
    if name != "l.json":  # a saved object takes no options
        assert_log_equal(ia.as_log(tmp_path / name, roles=log), log)


def test_wrong_roles_argument() -> None:
    log = custom_log()
    frame = log.to_polars()
    with pytest.raises(ia.SchemaError, match=r"as_log\(data, roles=log\.roles\)"):
        ia.as_log(frame)
    with pytest.raises(ia.SchemaError, match="DuckDB table cannot remember"):
        ia.as_log(to_duckdb(log, duckdb.connect(), "events"))
    with pytest.raises(ia.SchemaError, match="case='x' is not a column") as caught:
        ia.as_log(frame, roles={"case": "x", "activity": "Step Name"})
    assert "cannot remember" not in str(caught.value)
    with pytest.raises(ia.SchemaError, match="unknown roles"):
        ia.as_log(frame, roles={"cases": "x"})
    with pytest.raises(ia.SchemaError, match="roles= takes"):
        ia.as_log(frame, roles="Order No")  # type: ignore[arg-type]
    with pytest.raises(ia.SchemaError, match="is not a column"):
        ia.as_log([["a", "b"]], roles=log)


def test_polars_text_with_gaps_and_unused_categories() -> None:
    names = ["x", None, "가", "", "x"]
    want = {"case_id": [1] * 5, "activity": ["b", "a", "b", "c", "a"], "note": names}
    categories = pl.Enum(["unused", "x", "가", "", "a", "b", "c"])
    pl.Series(["earlier", "strings", "take", "numbers"], dtype=pl.Categorical)
    for kind in (pl.String, pl.Categorical, categories):
        frame = pl.DataFrame(want, schema_overrides={"activity": kind, "note": kind})
        assert_log_equal(ia.as_log(frame), ia.as_log(want))
        assert_log_equal(
            ia.as_log(frame.slice(1, 3)), ia.as_log({k: v[1:4] for k, v in want.items()})
        )
    empty = pl.DataFrame(
        {"case_id": [], "activity": []}, schema=dict.fromkeys(["case_id", "activity"], pl.String)
    )
    assert ia.as_log(empty).n_events == 0
    void = pl.DataFrame({**want, "note": pl.Series([None] * 5, dtype=pl.String)})
    assert ia.as_log(void)["note"].tolist() == [None] * 5


HUGE = [2**63 - 1, 2**63, 2**64 - 1]


@pytest.mark.parametrize("gap", [False, True])
def test_large_integers_of_every_library(gap: bool) -> None:
    ints: list[Any] = [*HUGE, None] if gap else HUGE
    base = {"case_id": ["c"] * len(ints), "activity": ["a"] * len(ints)}
    frames: dict[str, Any] = {
        "python": {**base, "x": ints},
        "pandas": pd.DataFrame(base).assign(x=pd.array(ints, dtype="UInt64")),
        "pandas arrow": pd.DataFrame(base).assign(x=pd.array(ints, dtype="uint64[pyarrow]")),
        "polars": pl.DataFrame({**base, "x": pl.Series(ints, dtype=pl.UInt64)}),
        "polars decimal": pl.DataFrame(base).with_columns(
            x=pl.Series([None if v is None else str(v) for v in ints]).cast(pl.Decimal(30, 0))
        ),
        "arrow": pa.table({**base, "x": pa.array(ints, type=pa.uint64())}),
        "arrow decimal": pa.table({**base, "x": pa.array(ints, type=pa.decimal128(30, 0))}),
    }
    with duckdb.connect() as connection:
        for kind in ("UBIGINT", "HUGEINT", "UHUGEINT", "DECIMAL(30,0)"):
            rows = ", ".join(f"('c', 'a', {'NULL' if v is None else v}::{kind})" for v in ints)
            query = f"select * from (values {rows}) t(case_id, activity, x)"
            frames[f"duckdb {kind}"] = {"log": ia.as_log(connection.sql(query))}
    for name, frame in frames.items():
        log = frame["log"] if name.startswith("duckdb") else ia.as_log(frame)
        assert sorted(log["x"].tolist(), key=str) == sorted(ints, key=str), name


def test_duckdb_table_with_a_quote_in_its_name(log: ia.EventLog) -> None:
    with duckdb.connect() as connection:
        assert len(to_duckdb(log, connection, 'my "events"').fetchall()) == 3


def timed_log() -> ia.EventLog:
    return ia.as_log(
        {
            "Order No": [1, 1, 2, 2],
            "Step": ["a", "b", "a", "b"],
            "Done": ["2024-01-01 10:00", "2024-01-01 11:00", "2024-01-02 10:00", None],
            "Began": ["2024-01-01 09:00", None, "2024-01-02 09:00", "2024-01-03 09:00"],
            "Who": ["kim", "lee", None, "kim"],
            "tier": ["gold", "gold", "basic", "basic"],
            "age": [30, 30, None, None],
            "cost": [1.5, None, 2.0, 3.0],
        },
        case="Order No",
        activity="Step",
        timestamp="Done",
        start_timestamp="Began",
        resource="Who",
        case_attributes=["tier", "age"],
        missing="drop",
    )


@pytest.mark.parametrize("kind", CONTAINERS)
def test_reading_a_table_like_a_log(kind: str) -> None:
    log = timed_log()
    assert log.case_columns == ("tier", "age")
    frame = CONTAINERS[kind](log)
    assert ia.as_log(frame, roles=log) == log
    assert ia.as_log(frame, roles=log.roles) == log
    # what the caller says wins; hand-written roles know nothing about case attributes
    assert ia.as_log(frame, roles=log.roles, case_attributes=["tier"]).case_columns == ("tier",)
    assert ia.as_log(frame, roles=log.roles, case_attributes=[]).case_columns == ()
    assert ia.as_log(frame, roles=log.roles.as_dict()).case_columns == ()
    assert ia.as_log(frame, roles=ia.Roles(**log.roles.as_dict())).case_columns == ()


def test_roles_of_a_log_with_missing_or_edited_attributes() -> None:
    log = timed_log()
    frame = log.to_polars()
    assert ia.as_log(frame.drop("tier"), roles=log.roles).case_columns == ("age",)
    edited = frame.with_columns(tier=pl.Series(["x", "y", "z"]))
    back = ia.as_log(edited, roles=log.roles)
    assert back.case_columns == ("age",)
    assert "tier" in back.columns
    assert ia.as_log(frame, roles=log.roles, resource=None).case_columns == ("tier", "age")


def test_roles_of_a_log_keep_what_the_table_remembers() -> None:
    log = custom_log()
    for frame in (log.to_pandas(), log.to_arrow()):
        assert_log_equal(ia.as_log(frame, roles=log.roles), ia.as_log(frame))
