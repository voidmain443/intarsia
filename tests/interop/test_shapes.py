"""Wide, path, interval and edge tables."""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia.interop import from_edges, from_intervals, from_paths, from_wide
from intarsia.testing import assert_log_equal

pd = pytest.importorskip("pandas")
pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")
duckdb = pytest.importorskip("duckdb")

LIBRARIES = {
    "columns": lambda c: c,
    "records": lambda c: [dict(zip(c, r, strict=True)) for r in zip(*c.values(), strict=True)],
    "pandas": lambda c: pd.DataFrame(c),
    "polars": lambda c: pl.DataFrame(c, strict=False),
    "arrow": lambda c: pa.table(c),
    "duckdb": lambda c: duckdb.connect().from_arrow(pa.table(c)),
    "table": lambda c: ia.Table(c),
}
every_library = pytest.mark.parametrize("make", LIBRARIES.values(), ids=LIBRARIES)

WIDE = {
    "order": ["o2", "o1", "o3"],
    "country": ["KR", "DE", "US"],
    "created_at": ["2024-01-02", "2024-01-01", None],
    "paid_at": ["2024-01-02", None, None],
    "shipped_at": ["2024-01-05", "2024-01-03", None],
}
STEPS = {"created_at": "주문", "paid_at": "결제", "shipped_at": "배송"}


@every_library
def test_from_wide(make: Any) -> None:
    log = from_wide(make(WIDE), case="order", milestones=STEPS)
    assert log.case_ids.tolist() == ["o1", "o2"]  # o3 reached no milestone
    assert log.to_traces() == [("주문", "배송"), ("주문", "결제", "배송")]
    assert log.case_attr("country").tolist() == ["DE", "KR"]
    assert log.columns == ("order", "activity", "timestamp")


def test_from_wide_options() -> None:
    typed = {
        k: [None if v is None else dt.datetime.fromisoformat(v) for v in WIDE[k]] for k in STEPS
    }
    log = from_wide(pd.DataFrame({**WIDE, **typed}), case=None, case_attributes=[])
    assert log.case_ids.tolist() == [0, 1]
    assert log.activities == ("created_at", "paid_at", "shipped_at")
    assert log.case_columns == ()
    listed = from_wide(WIDE, case="order", milestones=["shipped_at"])
    assert set(listed.case_columns) == {"country", "created_at", "paid_at"}
    # Ties follow the order in which the milestones are listed.
    tie = {"id": [1], "a": ["2024-01-01"], "b": ["2024-01-01"]}
    assert from_wide(tie, case="id", milestones=["b", "a"]).to_traces() == [("b", "a")]
    epoch = {"id": [1, 2], "a": [0, 60], "b": [30, None]}
    log = from_wide(epoch, case="id", milestones=["a", "b"], unit="s")
    assert log.case_durations().tolist() == [30.0, 0.0]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"case": "nope", "milestones": STEPS}, "case='nope' is not a column"),
        ({"case": "order", "milestones": {"x": "y"}}, "milestones"),
        ({"case": "order", "milestones": "paid_at"}, "not a str"),
        ({"case": "order"}, "found no timestamp columns"),
        ({"case": "order", "milestones": STEPS, "activity": "country"}, "exists already"),
        ({"case": "order", "milestones": STEPS, "case_attributes": ["paid_at"]}, "case attribute"),
    ],
)
def test_from_wide_errors(options: dict[str, Any], message: str) -> None:
    with pytest.raises(ia.SchemaError, match=message):
        from_wide(WIDE, **options)


def test_from_wide_wants_one_row_per_case() -> None:
    with pytest.raises(ia.SchemaError, match="one row per case"):
        from_wide({"id": [1, 1], "a": ["2024-01-01"] * 2}, case="id", milestones=["a"])


@every_library
def test_from_paths(make: Any) -> None:
    export = {
        "journey": ["홈 > 검색 > 구매", "홈 > 이탈", "홈"],
        "n": [3, 2, 0],
        "device": ["m", "w", "m"],
    }
    log = from_paths(make(export), path="journey", count="n", case_attributes=["device"])
    assert log.to_variants() == {("홈", "검색", "구매"): 3, ("홈", "이탈"): 2}
    assert log.case_attr("device").tolist() == ["m", "m", "m", "w", "w"]


def test_from_paths_shapes() -> None:
    want = {("a", "b"): 2, ("a", "c", "b"): 1}
    assert from_paths({"a>b": 2, "a>c>b": 1}).to_variants() == want
    assert from_paths(["a>b", "a > b", "a>c>b"]).to_variants() == want
    assert from_paths(["a -> b", "a->b", "a -> c -> b"]).to_variants() == want
    assert from_paths(["a|b", "a|b", "a|c|b"], sep="|").to_variants() == want
    lists = pl.DataFrame({"path": [["a", "b"], ["a", "c", "b"]], "n": [2.0, 1.0]})
    assert from_paths(lists, path="path", count="n").to_variants() == want
    assert from_paths(["a>b"], start="2024-01-01", step="1min").case_durations().tolist() == [60.0]
    variants = ia.EventLog.from_variants(want).variants()
    assert from_paths(variants, path="variant", count="cases").to_variants() == want


@pytest.mark.parametrize(
    ("data", "options", "message"),
    [
        ({"p": ["a>b"], "n": [1.5]}, {"path": "p", "count": "n"}, "whole counts, got 1.5"),
        ({"p": ["a>b"], "n": [-1]}, {"path": "p", "count": "n"}, "whole counts, got -1"),
        ({"p": ["a>b"], "n": ["many"]}, {"path": "p", "count": "n"}, "got 'many'"),
        ({"p": ["a>b", None]}, {"path": "p"}, "row 1 .* no activities"),
        ({"p": ["a>b"]}, {}, "path=<column>"),
        ({"p": ["a>b"]}, {"path": "q"}, "is not a column"),
        (["a>b"], {"sep": " "}, "non-blank"),
    ],
)
def test_from_paths_errors(data: Any, options: dict[str, Any], message: str) -> None:
    with pytest.raises((ia.SchemaError, ia.OptionError), match=message):
        from_paths(data, **options)


HISTORY = {
    "ticket": [2, 1, 1, 2],
    "status": ["open", "closed", "open", "open"],
    "valid_from": ["2024-01-05", "2024-01-03", "2024-01-01", "2024-01-06"],
    "valid_to": ["2024-01-06", None, "2024-01-03", "9999-12-31"],
    "owner": ["a", "b", "c", "d"],
}
INTERVAL = {"case": "ticket", "state": "status", "start": "valid_from", "end": "valid_to"}


@every_library
def test_from_intervals(make: Any) -> None:
    log = from_intervals(make(HISTORY), **INTERVAL)
    assert log.to_traces() == [("open", "closed"), ("open", "open")]
    assert (log.roles.timestamp, log.roles.start_timestamp) == ("valid_to", "valid_from")
    assert (log.timestamps - log.start_timestamps).astype("m8[D]").astype(int).tolist() == [
        2,
        0,
        1,
        0,
    ]
    assert log["owner"].tolist() == ["c", "b", "a", "d"]


def test_from_intervals_open_ends() -> None:
    def days(**options: Any) -> list[int]:
        log = from_intervals(HISTORY, **INTERVAL, **options)
        spent = log.timestamps - log.start_timestamps
        return spent.astype("m8[D]").astype(int).tolist()

    assert days(open_end="latest") == [2, 3, 1, 0]
    assert days(open_end="drop") == [2, 1]
    assert days(open_end="2024-01-10") == [2, 7, 1, 4]
    assert days(open_end=dt.datetime(2024, 1, 10)) == [2, 7, 1, 4]
    with pytest.raises(ia.SchemaError, match="open_end must be"):
        days(open_end="whenever")


def test_from_intervals_without_end_column() -> None:
    data = {k: v for k, v in HISTORY.items() if k != "valid_to"}
    options = {k: v for k, v in INTERVAL.items() if k != "end"}
    log = from_intervals(data, **options)
    assert log.roles.timestamp == "timestamp"
    assert (log.timestamps - log.start_timestamps).astype("m8[D]").astype(int).tolist() == [
        2,
        0,
        1,
        0,
    ]
    with pytest.raises(ia.SchemaError, match="exists already"):
        from_intervals({**data, "timestamp": HISTORY["valid_to"]}, **options)


def test_from_intervals_errors() -> None:
    swapped = {**INTERVAL, "start": "valid_to", "end": "valid_from"}
    whole = {k: v[:1] for k, v in HISTORY.items()}
    with pytest.raises(ia.SchemaError, match="swapped"):
        from_intervals(whole, **swapped)
    gaps = {**HISTORY, "status": ["open", None, "open", "open"]}
    with pytest.raises(ia.MissingValueError, match="1 of 4 rows"):
        from_intervals(gaps, **INTERVAL)
    assert from_intervals(gaps, missing="drop", **INTERVAL).n_events == 3
    empty = from_intervals({k: [] for k in HISTORY}, **INTERVAL)
    assert empty.n_events == 0


@every_library
def test_from_edges(make: Any) -> None:
    moves = {
        "a": [None, "cart", "cart", "cart", "pay"],
        "b": ["cart", "pay", "leave", "pay", None],
        "n": [10, 5, 3, 2, 7],
    }
    dfg = from_edges(make(moves), source="a", target="b", count="n")
    assert dict(dfg.edges) == {("cart", "leave"): 3, ("cart", "pay"): 7}
    assert dict(dfg.start_activities) == {"cart": 10}
    assert dict(dfg.end_activities) == {"pay": 7}
    assert dfg.n_cases == 10


def test_from_edges_options() -> None:
    moves = {"a": ["(in)", "x"], "b": ["x", "(out)"], "s": [1.0, 2.0]}
    dfg = from_edges(moves, source="a", target="b", start="(in)", end="(out)")
    assert (dict(dfg.edges), dict(dfg.start_activities), dict(dfg.end_activities)) == (
        {},
        {"x": 1},
        {"x": 1},
    )
    dfg = from_edges({"a": ["x"], "b": ["y"], "s": [2.5]}, source="a", target="b", metrics=["s"])
    assert dfg.edge_metrics["s"]["x", "y"] == 2.5
    with pytest.raises(ia.SchemaError, match="occurs twice"):
        from_edges(
            {"a": ["x"] * 2, "b": ["y"] * 2, "s": [1, 2]}, source="a", target="b", metrics=["s"]
        )
    with pytest.raises(ia.SchemaError, match="neither"):
        from_edges({"a": [None], "b": [None]}, source="a", target="b")
    with pytest.raises(ia.SchemaError, match="not a numeric column"):
        from_edges(moves, source="a", target="b", metrics=["a"])


def test_from_edges_inverts_the_edge_table() -> None:
    dfg = ia.DFG.from_log(ia.EventLog.from_text("abcd*3, acbd*2, aed"))
    table = dfg.to_table()
    rebuilt = from_edges(table, source=table.columns[0], target=table.columns[1], count="frequency")
    assert dict(rebuilt.edges) == dict(dfg.edges)


def test_shapes_read_files_and_refuse_non_tables(tmp_path: Any) -> None:
    path = tmp_path / "wide.csv"
    pd.DataFrame(WIDE).to_csv(path, index=False)
    assert_log_equal(
        from_wide(path, case="order", milestones=STEPS),
        from_wide(WIDE, case="order", milestones=STEPS),
    )
    for name in ("wide.jsonl", "wide.parquet", "wide.arrow"):
        ia.io.write(ia.Table(WIDE), tmp_path / name)
        assert from_wide(tmp_path / name, case="order", milestones=STEPS).n_cases == 2
    with pytest.raises(ia.SchemaError, match="not a table file"):
        from_wide(tmp_path / "x.xes", case="order")
    with pytest.raises(ia.SchemaError, match="expects a table"):
        from_wide(5, case="order")
    log = ia.as_log({"case_id": [1, 1], "activity": ["a", "b"], "ts": np.array([1, 2])}, unit="s")
    assert from_edges(log, source="case_id", target="activity").n_edges == 2
