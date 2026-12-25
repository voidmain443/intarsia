"""Flattening, object-centric DFG and statistics against results worked out by hand."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import intarsia as ia
from intarsia.testing import assert_table_equal

DAY = 86400.0


def rows(table: ia.Table, *columns: str) -> list[tuple[object, ...]]:
    return list(zip(*(table[c].tolist() for c in columns), strict=True))


# ---------------------------------------------------------------------- flattening


def test_flatten_by_each_type(shop: ia.ocel.OCEL) -> None:
    flat = ia.ocel.flatten_all(shop)
    assert list(flat) == ["item", "order", "package"]
    assert flat["order"].to_traces() == [("place", "pick", "pick", "pay"), ("place", "pick")]
    assert flat["item"].to_traces() == [("place", "pick", "pack", "ship")] * 3
    assert flat["package"].to_traces() == [("pack", "ship")] * 2
    assert flat["order"]["event_id"].tolist() == ["e1", "e3", "e4", "e8", "e2", "e5"]
    assert flat["item"]["case_id"].tolist() == ["i1"] * 4 + ["i2"] * 4 + ["i3"] * 4


def test_flatten_related_objects(shop: ia.ocel.OCEL) -> None:
    order = ia.ocel.flatten(shop, object_type="order")
    assert order["item"].tolist()[:4] == [("i1", "i2"), ("i1",), ("i2",), ()]
    item = ia.ocel.flatten(shop, object_type="item")
    assert item["package"].tolist()[:4] == [None, None, "p1", "p1"]
    bare = ia.ocel.flatten(shop, object_type="item", related=False, event_id=None)
    assert set(bare.columns) == {"case_id", "activity", "timestamp", "cost"}


def test_flatten_names_and_collisions() -> None:
    ocel = ia.ocel.OCEL.from_event_table(
        {"activity": ["a"], "timestamp": ["2024"], "o": ["x"], "case_id": [5], "event_id": ["q"]},
        objects=["o"],
    )
    log = ia.ocel.flatten(ocel, object_type="o")
    assert log["event.case_id"].tolist() == [5]
    log = ia.ocel.flatten(ocel, object_type="o", case="o", activity="what", timestamp="when")
    assert (log.roles.case, log.roles.activity, log.roles.timestamp) == ("o", "what", "when")
    with pytest.raises(ia.SchemaError, match="different names"):
        ia.ocel.flatten(ocel, object_type="o", case="activity")
    with pytest.raises(ia.SchemaError, match="nope"):
        ia.ocel.flatten(ocel, object_type="nope")
    with pytest.raises(ValueError, match="attributes must be"):
        ia.ocel.flatten(ocel, object_type="o", attributes="all")


def test_flatten_changing_attributes() -> None:
    ocel = ia.ocel.OCEL.from_event_table(
        {
            "activity": ["a", "b", "c"],
            "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "o": ["x", "x", "x"],
            "state": ["new", "open", "done"],
        },
        objects=["o"],
        object_attributes={"o": "state"},
    )
    final = ia.ocel.flatten(ocel, object_type="o")
    assert "state" in final.case_columns
    assert final.case_attr("state").tolist() == ["done"]
    seen = ia.ocel.flatten(ocel, object_type="o", attributes="event")
    assert seen["state"].tolist() == ["new", "open", "done"]
    assert "state" not in seen.case_columns


def test_flattening_effects(shop: ia.ocel.OCEL) -> None:
    effects = ia.ocel.flattening_effects(shop)
    assert rows(effects, "object_type", "events", "lost_events", "flat_events") == [
        ("item", 9, 2, 12),
        ("order", 6, 5, 6),
        ("package", 4, 7, 4),
    ]
    assert effects["duplicated_events"].tolist() == [3, 0, 0]
    # Only o1 repeats "pick", once for i1 and once for i2.
    assert effects["divergent_events"].tolist() == [0, 2, 0]
    np.testing.assert_allclose(effects["divergence"], [0, 1 / 3, 0])


def test_repeating_with_the_same_objects_is_not_divergence() -> None:
    table = {
        "activity": ["a", "a"],
        "timestamp": ["2024-01-01", "2024-01-02"],
        "o": ["x", "x"],
        "i": ["i1", "i1"],
    }
    ocel = ia.ocel.OCEL.from_event_table(table, objects=["o", "i"])
    assert ia.ocel.flattening_effects(ocel)["divergent_events"].tolist() == [0, 0]


# ---------------------------------------------------------------------- object-centric DFG


def test_ocdfg_edges(shop: ia.ocel.OCEL) -> None:
    graph = ia.ocel.discover_ocdfg(shop)
    assert dict(graph.edges) == {
        ("item", "pack", "ship"): 3,
        ("item", "pick", "pack"): 3,
        ("item", "place", "pick"): 3,
        ("order", "pick", "pay"): 1,
        ("order", "pick", "pick"): 1,
        ("order", "place", "pick"): 2,
        ("package", "pack", "ship"): 2,
    }
    assert graph.n_edges == 7
    assert dict(graph.activity_counts) == {
        "backup": 1, "pack": 2, "pay": 1, "pick": 3, "place": 2, "ship": 2,
    }  # fmt: skip
    assert dict(graph.n_objects) == {"item": 3, "order": 2, "package": 2}
    assert dict(graph.project("order").start_activities) == {"place": 2}
    assert dict(graph.project("order").end_activities) == {"pay": 1, "pick": 1}
    assert graph.event_counts["item", "pack"] == 2
    table = graph.to_table()
    mean = dict(zip(rows(table, "object_type", "source"), table["mean_duration"], strict=True))
    assert mean["item", "pick"] == pytest.approx((3 + 3 + 1) / 3 * DAY)
    pairs = graph.activity_table().filter(graph.activity_table()["object_type"] == "item")
    assert rows(pairs, "activity", "events", "objects", "pairs", "starts", "ends") == [
        ("pack", 2, 3, 3, 0, 0),
        ("pick", 3, 3, 3, 0, 0),
        ("place", 2, 3, 3, 3, 0),
        ("ship", 2, 3, 3, 0, 3),
    ]


def test_ocdfg_with_start_times() -> None:
    """The time on an arrow ends when the next activity starts; work goes to the activity."""
    ocel = ia.ocel.OCEL.from_event_table(
        {
            "activity": ["a", "b", "a", "b"],
            "start_timestamp": ["2024-01-01 00", "2024-01-01 03", "2024-01-02 00", "2024-01-02 00"],
            "timestamp": ["2024-01-01 01", "2024-01-01 05", "2024-01-02 01", "2024-01-02 02"],
            "o": ["x", "x", "y", "y"],
        },
        objects=["o"],
    )
    graph = ocel.ocdfg()
    flat = ia.DFG.from_log(ia.ocel.flatten(ocel, object_type="o"))
    assert graph.project("o") == flat
    assert dict(graph.project("o").meta) == dict(flat.meta) == {"overlapping_pairs": 1}
    assert graph.to_table()["max_duration"].tolist() == [2 * 3600.0]
    assert graph.to_table()["min_duration"].tolist() == [0.0]
    assert graph.activity_table()["mean_service_time"].tolist() == [3600.0, 2 * 3600.0]
    assert graph.filter() == graph
    # Text that is no time does not break anything.
    odd = ocel.events.with_column("start_timestamp", ["soon"] * 4)
    ocel = ia.ocel.OCEL.from_tables(events=odd, objects=ocel.objects, relations=ocel.relations)
    assert ia.ocel.flatten(ocel, object_type="o").roles.start_timestamp is None
    assert ocel.ocdfg().project("o") == ia.DFG.from_log(ia.ocel.flatten(ocel, object_type="o"))


def test_ocdfg_as_a_value(shop: ia.ocel.OCEL) -> None:
    graph = shop.ocdfg()
    assert ia.ocel.OCDFG.from_dict(graph.to_dict()) == graph
    assert pickle.loads(pickle.dumps(graph)) == graph
    assert graph != ia.ocel.discover_ocdfg(shop, object_types="order")
    assert repr(graph) == "OCDFG(3 object types · 6 activities · 7 edges)"
    with pytest.raises(ia.ModelError):
        ia.ocel.OCDFG({"x": "not a graph"})
    with pytest.raises(ia.ModelError, match="activity_counts lacks"):
        ia.ocel.OCDFG({"x": ia.DFG({("a", "b"): 1})}, activity_counts={"a": 1})
    with pytest.raises(ia.SchemaError, match="nope"):
        graph.project("nope")


def test_ocdfg_filter(shop: ia.ocel.OCEL) -> None:
    graph = shop.ocdfg()
    assert graph.filter() == graph
    assert set(graph.filter(min_frequency=3).edges) == {
        ("item", "pack", "ship"),
        ("item", "pick", "pack"),
        ("item", "place", "pick"),
    }
    assert ("package", "pack", "ship") in graph.filter(min_share=0.9).edges
    assert ("order", "pick", "pay") not in graph.filter(min_share=0.9).edges
    orders = graph.filter(object_types="order")
    assert orders.activities == ("pay", "pick", "place")
    assert orders.project("order") == graph.project("order")
    assert "backup" not in graph.filter(min_events=2).activities
    assert graph.filter(activities=["pick"]).n_edges == 1


# ---------------------------------------------------------------------- statistics


def test_type_statistics(shop: ia.ocel.OCEL) -> None:
    stats = ia.ocel.object_type_stats(shop)
    assert rows(stats, "object_type", "objects", "events", "events_per_object") == [
        ("item", 3, 9, 4.0),
        ("order", 2, 6, 3.0),
        ("package", 2, 4, 2.0),
    ]
    events = ia.ocel.event_type_stats(shop)
    assert rows(events, "activity", "events", "item", "order", "package")[1] == (
        "pack", 2, 1.5, 0.0, 1.0,
    )  # fmt: skip


def test_objects_per_event(shop: ia.ocel.OCEL) -> None:
    table = ia.ocel.objects_per_event(shop)
    assert rows(table, "object_type", "events", "median", "max") == [
        ("item", 9, 1.0, 2),
        ("order", 6, 1.0, 1),
        ("package", 4, 1.0, 1),
    ]
    assert table["mean"][0] == pytest.approx(12 / 9)
    spread = ia.ocel.objects_per_event(shop, distribution=True)
    assert rows(spread, "object_type", "objects", "events") == [
        ("item", 0, 2), ("item", 1, 6), ("item", 2, 3),
        ("order", 0, 5), ("order", 1, 6),
        ("package", 0, 7), ("package", 1, 4),
    ]  # fmt: skip


def test_lifecycles(shop: ia.ocel.OCEL) -> None:
    life = ia.ocel.object_lifecycles(shop)
    days = dict(zip(life["object_id"].tolist(), (life["duration"] / DAY).tolist(), strict=True))
    assert days == {"i1": 8, "i2": 9, "i3": 7, "o1": 7, "o2": 3, "p1": 3, "p2": 3}
    summary = ia.ocel.lifecycle_durations(shop)
    assert (summary["median"] / DAY).tolist() == [8, 5, 3]


def test_interactions(shop: ia.ocel.OCEL) -> None:
    matrix = ia.ocel.interaction_matrix(shop)
    assert rows(matrix, "object_type", "item", "order", "package") == [
        ("item", 3, 5, 4),
        ("order", 5, 0, 0),
        ("package", 4, 0, 0),
    ]
    graph = ia.ocel.object_graph(shop)
    assert rows(graph, "source_id", "target_id", "events") == [
        ("i1", "i2", 1), ("i1", "i3", 2), ("i1", "o1", 2), ("i1", "p1", 2),
        ("i2", "o1", 2), ("i2", "p2", 2), ("i3", "o2", 2), ("i3", "p1", 2),
    ]  # fmt: skip
    assert ia.ocel.object_graph(shop, relations="objects").n_rows == 0


def test_objects_without_events() -> None:
    ocel = ia.ocel.OCEL.from_tables(
        events={"event_id": ["e"], "activity": ["a"], "timestamp": ["2024"]},
        objects={"object_id": ["x", "y"], "object_type": ["T", "U"]},
        relations={"event_id": ["e"], "object_id": ["x"]},
        object_relations={"source_id": ["y"], "target_id": ["x"], "qualifier": ["of"]},
    )
    assert ia.ocel.object_type_stats(ocel)["objects_without_events"].tolist() == [0, 1]
    life = ia.ocel.object_lifecycles(ocel)
    assert np.isnat(life["start"][1])
    assert np.isnan(life["duration"][1])
    assert ia.ocel.flatten(ocel, object_type="U").n_cases == 0
    assert ia.ocel.flatten(ocel, object_type="T").to_traces() == [("a",)]
    assert ocel.ocdfg().project("U").n_cases == ia.ocel.flatten(ocel, object_type="U").n_cases
    assert ia.ocel.object_graph(ocel)["qualifier"].tolist() == ["of"]
    assert ia.ocel.executions(ocel)["objects"].tolist() == [2]


def test_empty_log_everywhere() -> None:
    empty = ia.ocel.OCEL.from_event_table({"activity": [], "timestamp": []}, objects=[])
    for name in (
        "object_type_stats", "event_type_stats", "objects_per_event", "object_lifecycles",
        "lifecycle_durations", "interaction_matrix", "object_graph", "executions",
        "flattening_effects",
    ):  # fmt: skip
        assert getattr(ia.ocel, name)(empty).n_rows == 0, name
    assert ia.ocel.flatten_all(empty) == {}
    assert empty.ocdfg().n_edges == 0
    assert empty.ocdfg().to_table().n_rows == 0
    assert ia.ocel.sample_executions(empty, frac=0.5) == empty
    assert ia.ocel.plot_ocdfg(empty).to_svg().startswith("<svg")


def test_statistics_are_tables_with_stable_order(shop: ia.ocel.OCEL) -> None:
    again = ia.ocel.OCEL.from_tables(
        events=shop.events.take(np.arange(shop.n_events)[::-1]),
        objects=shop.objects,
        relations=shop.relations,
    )
    assert_table_equal(ia.ocel.object_graph(again), ia.ocel.object_graph(shop))
