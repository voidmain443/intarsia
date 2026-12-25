"""The data model: constructors, canonical form, validation, identity, views."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import intarsia as ia
from intarsia.testing import assert_table_equal

OCEL = ia.ocel.OCEL

EVENTS = [
    {"event_id": "e10", "activity": "b", "timestamp": "2024-01-02", "n": 1},
    {"event_id": "e9", "activity": "a", "timestamp": "2024-01-02", "n": None},
    {"event_id": "e1", "activity": "a", "timestamp": "2024-01-01", "n": 3},
]
OBJECTS = {"object_id": ["y", "x"], "object_type": ["T", "T"], "price": [2.0, None]}
RELATIONS = {
    "event_id": ["e9", "e1", "e9", "e9"],
    "object_id": ["x", "y", "x", "x"],
    "qualifier": ["r", None, "r", "s"],
}


def build(**changes: object) -> ia.ocel.OCEL:
    return OCEL.from_tables(
        **{"events": EVENTS, "objects": OBJECTS, "relations": RELATIONS, **changes}
    )


def test_constructor_is_blocked() -> None:
    with pytest.raises(TypeError, match="from_event_table"):
        OCEL()


def test_canonical_order_and_views() -> None:
    ocel = build()
    assert ocel.event_ids.tolist() == ["e1", "e9", "e10"]  # time, then shorter ids first
    assert ocel.object_ids.tolist() == ["x", "y"]
    assert ocel.event_types == ("a", "b")
    assert (ocel.n_events, ocel.n_objects, ocel.n_relations, len(ocel)) == (3, 2, 3, 3)
    assert_table_equal(
        ocel.relations,
        ia.Table(
            {
                "event_id": ["e1", "e9", "e9"],
                "object_id": ["y", "x", "x"],
                "object_type": ["T", "T", "T"],
                "qualifier": ["", "r", "s"],
            }
        ),
    )
    np.testing.assert_array_equal(ocel.event_attr("n"), [3.0, np.nan, 1.0])
    np.testing.assert_array_equal(ocel.object_attr("price"), [np.nan, 2.0])
    assert ocel.objects.columns == ("object_id", "object_type", "price")
    assert ocel.time_range == (np.datetime64("2024-01-01"), np.datetime64("2024-01-02"))


def test_arrays_are_read_only_and_input_is_not_aliased() -> None:
    cost = np.array([1.0, 2.0, 3.0])
    ocel = build(events={**ia.Table.from_records(EVENTS).drop("n").to_dict(), "cost": cost})
    before = ocel.fingerprint()
    cost[0] = 99
    assert cost.flags.writeable
    assert ocel.event_attr("cost").max() == 3.0
    for arr in (
        ocel.event_ids, ocel.timestamps, ocel.relation_events, ocel.relation_objects,
        ocel.object_ids, ocel.event_attr("cost"), ocel.activities, ocel.object_type_codes,
        ocel.events["cost"],
    ):  # fmt: skip
        assert not arr.flags.writeable
    assert (
        OCEL.from_tables(
            events=ocel.events, objects=ocel.objects, relations=ocel.relations
        ).fingerprint()
        == before
    )


def test_identity_pickle_and_hash() -> None:
    a, b = build(), build(events=EVENTS[::-1])
    assert a == b
    assert hash(a) == hash(b)
    assert a.fingerprint() == b.fingerprint()
    c = pickle.loads(pickle.dumps(a))
    assert c == a
    assert c.fingerprint() == a.fingerprint()
    other = build(relations={**RELATIONS, "qualifier": ["r", None, "r", "t"]})
    assert a != other
    assert a.fingerprint() != other.fingerprint()
    assert a != "something else"
    assert not a.equals(None)


def test_equal_text_and_numbers_are_not_equal_logs() -> None:
    events = [dict(e, n="1") for e in EVENTS]
    assert build(events=events) != build(events=[dict(e, n=1) for e in EVENTS])


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"events": [*EVENTS, EVENTS[0]]}, "event id 'e10' occurs more than once"),
        (
            {"relations": None, "objects": {"object_id": ["x", "x"], "object_type": ["A", "B"]}},
            "object id 'x'",
        ),
        ({"relations": {"event_id": ["e1"], "object_id": ["zz"]}}, "unknown object.*'zz'"),
        ({"relations": {"event_id": ["nope"], "object_id": ["x"]}}, "unknown event.*'nope'"),
        ({"events": {"id": ["e1"], "when": ["2024"]}}, "no activity column"),
        ({"events": [dict(EVENTS[0], timestamp="yesterday")]}, "'timestamp'.*yesterday"),
        ({"object_relations": {"source_id": ["x"], "target_id": ["q"]}}, "unknown object"),
        ({"events": 5}, "expected a dict of columns"),
        (
            {"events": {"event_id": ["a", "b"], "activity": ["x"], "timestamp": ["2024"]}},
            "same length",
        ),
        (
            {
                "object_changes": [
                    {"object_id": "x", "attribute": "price", "timestamp": "2024-01-01", "value": v}
                    for v in (1, 2)
                ]
            },
            "'price' of 'x' has two different values",
        ),
    ],
)
def test_validation_errors(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ia.SchemaError, match=message):
        build(**changes)


def test_missing_required_values() -> None:
    with pytest.raises(ia.MissingValueError, match="no timestamp.*'e10'"):
        build(events=[dict(EVENTS[0], timestamp=None)], relations=None)
    with pytest.raises(ia.MissingValueError, match="'activity'"):
        build(events=[dict(EVENTS[0], activity=None)], relations=None)
    with pytest.raises(ia.SchemaError, match="types of the objects are unknown"):
        build(objects=None)


def test_dangling_drop() -> None:
    ocel = build(relations={"event_id": ["e1", "e1"], "object_id": ["x", "zz"]}, dangling="drop")
    assert ocel.relations["object_id"].tolist() == ["x"]


def test_objects_derived_from_relations() -> None:
    relations = {"event_id": ["e1", "e9"], "object_id": ["x", "y"], "object_type": ["A", "B"]}
    assert build(objects=None, relations=relations).object_types == ("A", "B")
    relations["object_id"] = ["x", "x"]
    with pytest.raises(ia.SchemaError, match="'x' has two types"):
        build(objects=None, relations=relations)


def test_attributes_over_time() -> None:
    changes = [
        {"object_id": "x", "attribute": "price", "timestamp": "2024-01-03", "value": 7.0},
        {"object_id": "x", "attribute": "price", "timestamp": "2024-01-02", "value": 5.0},
        {"object_id": "y", "attribute": "state", "timestamp": "2024-01-02", "value": "ok"},
    ]
    ocel = build(object_changes=changes, events=[dict(e, n=float(e["n"] or 0)) for e in EVENTS])
    np.testing.assert_array_equal(ocel.objects["price"], [np.nan, 2.0])
    np.testing.assert_array_equal(ocel.object_attr("price", at="2024-01-02"), [5.0, 2.0])
    np.testing.assert_array_equal(ocel.object_attr("price"), [7.0, 2.0])
    assert ocel.object_attr("state").tolist() == [None, "ok"]
    assert ocel.objects_at("2024-01-01")["state"].tolist() == [None, None]
    assert ocel.object_changes["value"].tolist() == [5.0, 7.0, "ok"]
    again = OCEL.from_tables(
        events=ocel.events, objects=ocel.objects, relations=ocel.relations,
        object_relations=ocel.object_relations, object_changes=ocel.object_changes,
    )  # fmt: skip
    assert again == ocel


def test_attribute_kinds_and_mixed_types() -> None:
    n = 4
    events = {
        "event_id": list("abcd"), "activity": ["x", "x", "y", "y"], "timestamp": ["2024-01-01"] * n,
        "flag": [True, False, None, True], "when": ["2024", None, None, None],
        "mixed_between": [1, 2, "p", "q"], "mixed_inside": [1, "p", 2, 3], "nothing": [None] * n,
        "due": [np.datetime64("2024-02-01"), None, None, None], "numbers": [1, 2.5, None, 3],
    }  # fmt: skip
    ocel = OCEL.from_tables(events=events)
    assert ocel.event_attr("flag").tolist() == [True, False, None, True]
    assert ocel.event_attr("mixed_between").tolist() == [1, 2, "p", "q"]
    assert ocel.event_attr("mixed_inside").tolist() == ["1", "p", 2, 3]
    assert ocel.event_attr("due").dtype.kind == "M"
    assert ocel.event_attr("numbers").dtype.kind == "f"
    assert "nothing" not in ocel.event_attributes
    only_x = ocel.filter_events(ocel.activities == "x")
    assert only_x.event_attr("mixed_between").dtype.kind == "i"  # one kind left: typed again
    with pytest.raises(ia.ColumnNotFoundError, match="no event attribute 'nothing'"):
        ocel.event_attr("nothing")


def test_reserved_names_in_views() -> None:
    changes = {
        "object_id": ["x"],
        "attribute": ["object_type"],
        "timestamp": ["2024"],
        "value": [1],
    }
    ocel = build(object_changes=changes)
    assert "object.object_type" in ocel.objects_at().columns


def test_empty_log() -> None:
    empty = OCEL.from_tables(events={"event_id": [], "activity": [], "timestamp": []})
    assert (empty.n_events, empty.n_objects, empty.object_types) == (0, 0, ())
    assert empty.time_range is None
    assert empty.events.n_rows == 0
    assert repr(empty) == "OCEL(0 events · 0 objects · 0 object types · 0 activities)"
    assert empty.summary()["value"].tolist() == [0, 0, 0, 0]
    assert pickle.loads(pickle.dumps(empty)) == empty
    assert empty._repr_html_()
    none = OCEL.from_event_table({"activity": [], "timestamp": [], "o": []}, objects=["o"])
    assert none == empty


def test_describe_is_summary_and_units_are_set(shop: ia.ocel.OCEL) -> None:
    assert shop.describe() == shop.summary()
    assert shop.describe().columns == ia.datasets.request_handling().describe().columns
    o = ia.ocel
    assert o.executions(shop).unit("duration") == "seconds"
    assert o.object_type_stats(shop).unit("share") == "share"
    assert o.event_type_stats(shop).unit("events") == "count"
    assert o.objects_per_event(shop, distribution=True).unit("share") == "share"
    assert o.object_lifecycles(shop).unit("duration") == "seconds"
    assert o.lifecycle_durations(shop).unit("p90") == "seconds"
    assert o.interaction_matrix(shop).unit("item") == "count"
    assert o.object_graph(shop).unit("events") == "count"
    assert o.flattening_effects(shop).unit("divergence") == "share"
    graph = shop.ocdfg()
    assert graph.to_table().units["mean_duration"] == "seconds"
    assert graph.activity_table().units["pairs"] == "count"
    assert "1 activity" in repr(graph.filter(activities="pick"))


def test_logs_and_graphs_can_be_piped(shop: ia.ocel.OCEL) -> None:
    assert shop | len == 11
    assert (shop | ia.ocel.discover_ocdfg | (lambda graph: graph.n_edges)) == 7


def test_repr_and_summary(shop: ia.ocel.OCEL) -> None:
    assert (
        repr(shop)
        == "OCEL(11 events · 7 objects · 3 object types · 6 activities · 2024-05-01 → 2024-05-11)"
    )
    values = dict(zip(*shop.summary().to_dict().values(), strict=True))
    assert values["events without objects"] == 1
    assert values["type item"] == "3 objects · in 82% of events · 1.33 per event (max 2)"
    page = OCEL.from_tables(
        events=[dict(EVENTS[0], activity="<b>")],
        objects={"object_id": ["1"], "object_type": ["<i>"]},
    )._repr_html_()
    assert "<i>" not in page
