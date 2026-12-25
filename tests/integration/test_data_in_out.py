"""Any data in, the same log out: containers, files and the statistics that follow."""

from __future__ import annotations

import pathlib
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia import interop, io
from intarsia.testing import assert_log_equal, assert_table_equal

duckdb = pytest.importorskip("duckdb")
pd = pytest.importorskip("pandas")
pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")

ROWS = [
    {"Order No": 7, "Step Name": "create", "When": "2024-01-01 10:00", "country": "KR"},
    {"Order No": 7, "Step Name": "pay", "When": "2024-01-01 10:05", "country": "KR"},
    {"Order No": 7, "Step Name": "ship", "When": "2024-01-02 09:00", "country": "KR"},
    {"Order No": 9, "Step Name": "create", "When": "2024-01-02 08:00", "country": "DE"},
    {"Order No": 9, "Step Name": "ship", "When": "2024-01-03 08:00", "country": "DE"},
]
ROLES: dict[str, Any] = {
    "case": "Order No",
    "activity": "Step Name",
    "timestamp": "When",
    "case_attributes": ["country"],
}


@pytest.fixture
def base() -> ia.EventLog:
    return ia.as_log(ROWS, **ROLES)


def role_arguments(log: ia.EventLog) -> dict[str, Any]:
    """What a text format needs to be told to restore ``log``."""
    roles = log.roles
    named = {
        "case": roles.case,
        "activity": roles.activity,
        "timestamp": roles.timestamp,
        "start_timestamp": roles.start_timestamp,
        "resource": roles.resource,
        "case_attributes": list(log.case_columns),
    }
    return {key: value for key, value in named.items() if value is not None}


# --- the same data in different containers -------------------------------------------------


def _pandas_text() -> Any:
    return pd.DataFrame(ROWS)


def _pandas_datetime() -> Any:
    frame = pd.DataFrame(ROWS)
    return frame.assign(When=pd.to_datetime(frame["When"]))


def _pandas_shuffled() -> Any:
    return pd.DataFrame(ROWS).iloc[[4, 2, 0, 3, 1]].reset_index(drop=True)


def _polars_frame() -> Any:
    return pl.DataFrame(ROWS)


def _polars_lazy() -> Any:
    return pl.DataFrame(ROWS).lazy()


def _arrow_table() -> Any:
    return pa.Table.from_pylist(ROWS)


def _duckdb_relation() -> Any:
    frame = pd.DataFrame(ROWS)
    connection = duckdb.connect()
    connection.register("events", frame)
    return connection.sql('select * from events order by "When" desc')


def _dict_of_columns() -> Any:
    return {key: [row[key] for row in ROWS] for key in ROWS[0]}


def _numpy_structured() -> Any:
    return np.array(
        [tuple(row.values()) for row in ROWS],
        dtype=[("Order No", "i8"), ("Step Name", "U10"), ("When", "U16"), ("country", "U2")],
    )


CONTAINERS = [
    _pandas_text,
    _pandas_datetime,
    _pandas_shuffled,
    _polars_frame,
    _polars_lazy,
    _arrow_table,
    _duckdb_relation,
    _dict_of_columns,
    _numpy_structured,
]


@pytest.mark.parametrize("make", CONTAINERS, ids=lambda f: f.__name__.strip("_"))
def test_every_container_gives_the_same_log(make: Any, base: ia.EventLog) -> None:
    assert_log_equal(ia.as_log(make(), **ROLES), base)


@pytest.mark.parametrize("make", CONTAINERS, ids=lambda f: f.__name__.strip("_"))
def test_statistics_do_not_depend_on_the_container(make: Any, base: ia.EventLog) -> None:
    log = ia.as_log(make(), **ROLES)
    assert_table_equal(ia.stats.variants(log), ia.stats.variants(base))
    assert_table_equal(ia.stats.directly_follows(log), ia.stats.directly_follows(base))
    assert_table_equal(ia.stats.case_table(log), ia.stats.case_table(base))
    assert ia.discover.dfg(log) == ia.discover.dfg(base)


def test_wide_and_path_tables_describe_the_same_process(base: ia.EventLog) -> None:
    wide = pd.DataFrame(
        {
            "Order No": [7, 9],
            "country": ["KR", "DE"],
            "created": ["2024-01-01 10:00", "2024-01-02 08:00"],
            "paid": ["2024-01-01 10:05", None],
            "shipped": ["2024-01-02 09:00", "2024-01-03 08:00"],
        }
    )
    from_wide = interop.from_wide(
        wide,
        case="Order No",
        milestones={"created": "create", "paid": "pay", "shipped": "ship"},
        activity="Step Name",
        timestamp="When",
    )
    assert_log_equal(from_wide, base)

    paths = {"path": ["create > pay > ship", "create > ship"], "n": [1, 1]}
    from_paths = interop.from_paths(paths, path="path", count="n")
    assert from_paths.to_variants() == base.to_variants()


def test_dataframes_come_back_with_the_users_columns(base: ia.EventLog) -> None:
    assert list(base.to_pandas().columns) == ["Order No", "Step Name", "When", "country"]
    assert base.to_polars().columns == ["Order No", "Step Name", "When", "country"]
    assert_log_equal(ia.as_log(base.to_arrow()), base)  # Arrow remembers the roles
    assert_log_equal(ia.as_log(base.to_pandas(), **ROLES), base)
    assert_log_equal(ia.as_log(base.to_polars(), **ROLES), base)


def test_pandas_round_trip_needs_no_roles(base: ia.EventLog) -> None:
    """F-014: pandas carries the roles in ``DataFrame.attrs``; ``roles=`` is the short way."""
    assert_log_equal(ia.as_log(base.to_pandas()), base)
    assert_log_equal(ia.as_log(base.to_polars(), roles=base), base)
    # R-007: the roles of a log know its case attributes
    assert_log_equal(ia.as_log(base.to_polars(), roles=base.roles), base)


def test_duckdb_export_and_back(base: ia.EventLog) -> None:
    connection = duckdb.connect()
    interop.to_duckdb(base, connection, "events")
    assert_log_equal(ia.as_log(connection.sql("select * from events"), **ROLES), base)


# --- files ---------------------------------------------------------------------------------

SELF_DESCRIBING = ("xes", "xes.gz", "parquet", "arrow", "json")
TEXT_FORMATS = ("csv", "tsv", "jsonl", "csv.gz")


@pytest.mark.parametrize("extension", SELF_DESCRIBING)
def test_self_describing_formats_round_trip_every_dataset(
    dataset: ia.EventLog, extension: str, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / f"log.{extension}"
    io.write(dataset, path)
    assert_log_equal(io.read(path), dataset)


@pytest.mark.parametrize("extension", TEXT_FORMATS)
def test_text_formats_round_trip_every_dataset_given_the_roles(
    dataset: ia.EventLog, extension: str, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / f"log.{extension}"
    io.write(dataset, path)
    assert_log_equal(io.read(path, **role_arguments(dataset)), dataset)


@pytest.mark.parametrize("extension", ["xes", "parquet", "json", "csv"])
def test_statistics_survive_a_round_trip(
    dataset: ia.EventLog, extension: str, tmp_path: pathlib.Path
) -> None:
    path = tmp_path / f"log.{extension}"
    io.write(dataset, path)
    arguments = role_arguments(dataset) if extension == "csv" else {}
    back = io.read(path, **arguments)
    assert_table_equal(ia.stats.summary(back), ia.stats.summary(dataset))
    assert_table_equal(ia.stats.variants(back), ia.stats.variants(dataset))
    assert_table_equal(ia.stats.activity_frequency(back), ia.stats.activity_frequency(dataset))
    if dataset.has_timestamps:
        assert_table_equal(ia.stats.bottlenecks(back), ia.stats.bottlenecks(dataset))
    assert back.fingerprint() == dataset.fingerprint()


def test_generators_round_trip(tmp_path: pathlib.Path) -> None:
    from intarsia import simulate as sim

    tree = ia.seq("a", ia.xor("b", "c"), ia.par("d", "e"))
    process = sim.Process(
        tree,
        durations={"b": sim.lognormal("2min", 0.5)},
        waits={"*": sim.exponential("1min")},
        attributes={"tier": sim.categorical({"gold": 0.3, "free": 0.7})},
    )
    logs = {
        "play_out": sim.play_out(tree, n_cases=50, seed=1),
        "process": process.generate(50, seed=1),
        "ab_test": sim.ab_test(process, process.with_probability("b", 0.9), n_cases=60, seed=1),
        "noisy": sim.play_out(tree, n_cases=50, seed=1) | sim.add_noise(swap=0.2, seed=1),
        "from_text": ia.EventLog.from_text("abc*3, acb", start="2024-01-01"),
    }
    for name, log in logs.items():
        for extension in SELF_DESCRIBING:
            path = tmp_path / f"{name}.{extension}"
            io.write(log, path)
            assert_log_equal(io.read(path), log)


def test_ocel_files_round_trip(tmp_path: pathlib.Path) -> None:
    ocel = ia.ocel.datasets.order_management()
    for extension in ("json", "sqlite", "xml"):
        path = tmp_path / f"orders.{extension}"
        ia.ocel.write(ocel, path)
        assert ia.ocel.read(path) == ocel
