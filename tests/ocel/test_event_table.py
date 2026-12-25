"""`from_event_table` and `from_log`: the front doors."""

from __future__ import annotations

import numpy as np
import pytest

import intarsia as ia
from intarsia.testing import assert_log_equal

OCEL = ia.ocel.OCEL
BASE = {"activity": ["a", "b", "c"], "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03"]}


def pairs(ocel: ia.ocel.OCEL) -> list[tuple[str, str, str]]:
    r = ocel.relations
    return list(
        zip(r["event_id"].tolist(), r["object_type"].tolist(), r["object_id"].tolist(), strict=True)
    )


@pytest.mark.parametrize(
    "cells",
    [
        [["x", "y"], [], ["x"]],
        [("x", "y"), None, "x"],
        [{"x", "y"}, "", np.array(["x"])],
        [["x", None, "y", "x"], float("nan"), ["", "x"]],
    ],
)
def test_id_cells(cells: list[object]) -> None:
    ocel = OCEL.from_event_table({**BASE, "t": cells}, objects=["t"])
    assert pairs(ocel) == [("e1", "t", "x"), ("e1", "t", "y"), ("e3", "t", "x")]
    assert ocel.n_events == 3
    assert ocel.event_attributes == ()


def test_delimited_cells() -> None:
    table = {**BASE, "t": ["x, y", None, "x,"], "n": [1, 2, 3]}
    ocel = OCEL.from_event_table(table, objects=["t", "n"], sep=",")
    assert [p[2] for p in pairs(ocel) if p[1] == "t"] == ["x", "y", "x"]
    assert "x, y" in OCEL.from_event_table(table, objects=["t"]).object_ids  # no guessing
    with pytest.raises(ia.SchemaError, match="sep must not be empty"):
        OCEL.from_event_table(table, objects=["t"], sep="")


def test_numeric_ids_with_gaps_and_shared_numbers() -> None:
    table = {**BASE, "order": [1.0, np.nan, 2.0], "user": [1, 1, 7]}
    with pytest.raises(ia.SchemaError, match="id '1' is used by.*prefix_ids=True"):
        OCEL.from_event_table(table, objects=["order", "user"])
    ocel = OCEL.from_event_table(table, objects=["order", "user"], prefix_ids=True)
    assert ocel.object_ids.tolist() == ["order:1", "order:2", "user:1", "user:7"]


def test_several_columns_for_one_type() -> None:
    table = {**BASE, "sender": ["u1", "u2", None], "receiver": ["u2", "u2", None]}
    ocel = OCEL.from_event_table(table, objects={"user": ["sender", "receiver"]})
    assert ocel.n_objects == 2
    assert ocel.relations["qualifier"].tolist() == ["sender", "receiver", "receiver", "sender"]


def test_object_attributes_become_a_history() -> None:
    table = {**BASE, "o": ["o1", "o1", "o1"], "price": [5, 5, 6], "x": [1, 2, 3]}
    ocel = OCEL.from_event_table(table, objects=["o"], object_attributes={"o": ["price"]})
    assert ocel.event_attributes == ("x",)
    assert ocel.objects["price"].tolist() == [5]
    assert ocel.object_changes.to_dict()["value"] == [6]
    assert ocel.object_changes["timestamp"][0] == np.datetime64("2024-01-03")
    with pytest.raises(ia.SchemaError, match="object type 'q'"):
        OCEL.from_event_table(table, objects=["o"], object_attributes={"q": ["price"]})


def test_object_attributes_with_simultaneous_values_keep_the_last() -> None:
    table = {"activity": ["a", "b"], "timestamp": ["2024-01-01"] * 2, "o": ["o1"] * 2, "p": [1, 2]}
    ocel = OCEL.from_event_table(table, objects=["o"], object_attributes={"o": "p"})
    assert ocel.object_attr("p").tolist() == [2]


def test_time_zones_become_utc() -> None:
    table = {
        **BASE,
        "timestamp": ["2024-01-01T09:00:00+09:00", "2024-01-01T00:00:01Z", "2024-01-01 00:00:02"],
    }
    ocel = OCEL.from_event_table(table, objects=[])
    assert ocel.timestamps.astype("datetime64[s]").astype(int).tolist() == [
        1704067200,
        1704067201,
        1704067202,
    ]


def test_missing_values_and_errors() -> None:
    table = {
        "activity": ["a", None],
        "timestamp": ["2024-01-01", None],
        "o": ["o1", "o2"],
        "k": [1, 2],
    }
    with pytest.raises(ia.MissingValueError, match="1 of 2 events"):
        OCEL.from_event_table(table, objects=["o"])
    ocel = OCEL.from_event_table(table, objects=["o"], missing="drop")
    assert (ocel.n_events, ocel.object_ids.tolist(), ocel.event_attr("k").tolist()) == (
        1,
        ["o1"],
        [1],
    )
    with pytest.raises(ia.ColumnNotFoundError, match="no column 'nope'"):
        OCEL.from_event_table(BASE, objects=["nope"])
    with pytest.raises(ia.SchemaError, match="which column is the activity"):
        OCEL.from_event_table({"q": [1]}, objects=[])
    with pytest.raises(ia.SchemaError, match="equally plausible"):
        OCEL.from_event_table({**BASE, "concept:name": ["a"] * 3}, objects=[])
    with pytest.raises(ia.SchemaError, match="unit="):
        OCEL.from_event_table({"activity": ["a"], "ts": [3]}, objects=[])
    with pytest.raises(ia.SchemaError, match="dicts"):
        OCEL.from_event_table({**BASE, "o": [{"a": 1}] * 3}, objects=["o"])
    with pytest.raises(ia.SchemaError, match="event id 'q'"):
        OCEL.from_event_table({**BASE, "id": ["q", "q", "r"]}, objects=[], event_id="id")


def test_hangul() -> None:
    ocel = OCEL.from_event_table(
        {**BASE, "activity": ["주문", "결제", "배송"], "주문": ["가", "가", "나"]}, objects=["주문"]
    )
    assert ocel.object_types == ("주문",)
    assert ia.ocel.flatten(ocel, object_type="주문").to_traces() == [("주문", "결제"), ("배송",)]


def _frames() -> dict[str, object]:
    stamps = np.array(BASE["timestamp"], dtype="datetime64[ns]")
    data = {
        "activity": BASE["activity"],
        "timestamp": stamps,
        "o": ["x", None, "y"],
        "items": [["i"], [], ["i", "j"]],
    }
    return {**data}


def test_dataframes() -> None:
    data = _frames()
    expected = OCEL.from_event_table(data, objects=["o", "items"])
    assert OCEL.from_event_table(ia.Table(data), objects=["o", "items"]) == expected
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame(data)
    assert OCEL.from_event_table(frame, objects=["o", "items"]) == expected
    frame["timestamp"] = frame["timestamp"].dt.tz_localize("UTC").dt.tz_convert("Asia/Seoul")
    frame["o"] = frame["o"].astype("category")
    assert OCEL.from_event_table(frame, objects=["o", "items"]) == expected
    pl = pytest.importorskip("polars")
    polars = pl.DataFrame(
        {
            **data,
            "timestamp": pl.Series(data["timestamp"])
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("Asia/Seoul"),
        }
    )
    assert OCEL.from_event_table(polars, objects=["o", "items"]) == expected
    assert OCEL.from_event_table(polars.lazy(), objects=["o", "items"]) == expected
    pytest.importorskip("pyarrow")
    assert OCEL.from_event_table(polars.to_arrow(), objects=["o", "items"]) == expected


def test_from_log_round_trip() -> None:
    log = ia.datasets.request_handling()
    ocel = OCEL.from_log(log, object_type="request", objects=["resource"])
    roles = log.roles
    flat = ia.ocel.flatten(
        ocel, object_type="request", case=roles.case, activity=roles.activity,
        timestamp=str(roles.timestamp), event_id=None,
    )  # fmt: skip
    # The resources are objects now, so they are related objects and not the resource role.
    assert (flat.roles.case, flat.roles.activity) == (roles.case, roles.activity)
    assert flat.roles.timestamp == roles.timestamp
    assert flat["resource"].tolist() == log["resource"].tolist()
    assert flat.to_traces() == log.to_traces()
    assert flat.case_columns == tuple(sorted(log.case_columns))
    with pytest.raises(ia.MissingRoleError):
        OCEL.from_log(ia.EventLog.from_text("ab"))
    with pytest.raises(ia.SchemaError, match="given twice"):
        OCEL.from_log(log, object_type="resource", objects=["resource"])


def test_from_log_keeps_ties_in_order() -> None:
    log = ia.EventLog.from_columns(
        {"case_id": ["c"] * 12, "activity": list("lkjihgfedcba"), "timestamp": ["2024-01-01"] * 12}
    )
    assert_log_equal(ia.ocel.flatten(OCEL.from_log(log), object_type="case", event_id=None), log)
