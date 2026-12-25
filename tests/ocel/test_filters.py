"""Filters and process executions."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import intarsia as ia

o = ia.ocel


def test_event_types(shop: o.OCEL) -> None:
    kept = shop | o.filter_event_types(keep=["pack", "ship"])
    assert kept.event_types == ("pack", "ship")
    assert kept.object_types == ("item", "package")  # orders have no event left
    assert o.filter_event_types(shop, keep="pack", orphans="keep").n_objects == shop.n_objects
    assert o.filter_event_types(shop, drop=["pack", "ship"]).n_events == 7
    with pytest.raises(ValueError, match="either keep= or drop="):
        o.filter_event_types(shop)


def test_object_types(shop: o.OCEL) -> None:
    kept = o.filter_object_types(shop, keep="order")
    assert kept.object_types == ("order",)
    assert kept.n_events == 6
    assert o.filter_object_types(shop, drop="item", orphans="keep").n_events == 11
    with pytest.raises(ValueError, match="orphans"):
        o.filter_object_types(shop, keep="order", orphans="maybe")


def test_unknown_names_are_noticed(shop: o.OCEL) -> None:
    with pytest.warns(ia.MissingActivityWarning, match="'shp'.*Did you mean 'ship'"):
        assert o.filter_event_types(shop, keep="shp").n_events == 0
    with pytest.warns(ia.MissingActivityWarning, match="object type 'items'.*'item'"):
        assert o.filter_object_types(shop, drop="items") == shop.filter_events(
            shop.activities != "backup"
        )
    with pytest.warns(ia.MissingActivityWarning, match="'pik'"):
        shop.ocdfg().filter(activities=["pik"])
    with ia.ignore_missing_activities():
        assert o.filter_event_types(shop, drop="nothing") == shop
    # Where one name decides about the whole result, an unknown one is an error.
    for call in (
        lambda: o.flatten(shop, object_type="items"),
        lambda: o.discover_ocdfg(shop, object_types="items"),
        lambda: o.plot_ocdfg(shop, object_types="items"),
        lambda: o.executions(shop, ignore="items"),
    ):
        with pytest.raises(ia.SchemaError, match="no object type 'items'"):
            call()


def test_errors_are_intarsia_errors(shop: o.OCEL) -> None:
    for call in (
        lambda: o.filter_event_types(shop),
        lambda: o.filter_event_attribute(shop, name="cost"),
        lambda: o.filter_time(shop, start="2024", orphans="x"),
        lambda: o.select_executions(shop),
        lambda: o.sample_executions(shop, n=99),
        lambda: o.flatten(shop, object_type="item", attributes="x"),
        lambda: o.object_graph(shop, relations="x"),
        lambda: o.datasets.order_management(n_orders=-1),
    ):
        with pytest.raises(ia.OptionError):
            call()
    with pytest.raises(ia.PieceError):
        o.OCEL()


def test_time_is_half_open(shop: o.OCEL) -> None:
    kept = o.filter_time(shop, start="2024-05-03", end="2024-05-06")
    assert kept.event_ids.tolist() == ["e3", "e4", "e5"]
    assert o.filter_time(shop).n_events == 11


def test_attributes() -> None:
    ocel = o.OCEL.from_tables(
        events=[
            {"event_id": f"e{k}", "activity": "a", "timestamp": f"2024-01-0{k}", "n": n, "s": s}
            for k, n, s in ((1, 5, "x"), (2, None, "y"), (3, 9, None))
        ],
        objects={"object_id": ["p", "q", "r"], "object_type": ["T", "T", "U"], "v": [1, 5, 7]},
        relations={"event_id": ["e1", "e2", "e3", "e3"], "object_id": ["p", "q", "q", "r"]},
        object_changes=[
            {"object_id": "p", "attribute": "v", "timestamp": "2024-01-02", "value": 6}
        ],
    )

    def events(**options: object) -> list[str]:
        return o.filter_event_attribute(ocel, **options).event_ids.tolist()

    assert events(name="n", min=5) == ["e1", "e3"]
    assert events(name="n", max=5) == ["e1"]
    assert events(name="s", keep="y") == ["e2"]
    assert events(name="s", drop=["y"]) == ["e1", "e3"]

    def objects(**options: object) -> list[str]:
        return o.filter_object_attribute(ocel, name="v", **options).object_ids.tolist()

    assert objects(min=6) == ["p", "r"]
    assert objects(min=6, at="2024-01-01") == ["r"]
    assert objects(max=5, object_type="T") == ["q", "r"]
    with pytest.raises(ia.ColumnNotFoundError):
        events(name="zzz", keep=1)


def test_select_objects(shop: o.OCEL) -> None:
    one = o.select_objects(shop, ids="o2")
    assert one.object_ids.tolist() == ["i3", "o2"]
    assert one.event_ids.tolist() == ["e2", "e5"]
    alone = o.select_objects(shop, ids=["i1"], related=False)
    assert alone.object_ids.tolist() == ["i1"]
    assert alone.n_events == 4
    with pytest.raises(ia.SchemaError, match="no object with id 'zz'"):
        o.select_objects(shop, ids=["i1", "zz"])


def test_executions(shop: o.OCEL) -> None:
    whole = o.executions(shop)
    assert whole["events"].tolist() == [10, 1]
    assert whole["objects"].tolist() == [7, 0]
    # Without packages the two orders fall apart; packing and shipping still involve i1 and i3.
    assert o.executions(shop, ignore=["package"])["events"].tolist() == [10, 1]
    apart = o.executions(shop, ignore=["package", "item"])
    # o1, o2, and each event without a counted object on its own
    assert sorted(apart["events"].tolist(), reverse=True) == [4, 2, 1, 1, 1, 1, 1]


def test_select_executions(shop: o.OCEL) -> None:
    ignore = ["package", "item"]
    part = o.select_executions(shop, containing="o2", ignore=ignore)
    assert part.event_ids.tolist() == ["e2", "e5"]
    assert part.object_ids.tolist() == ["i3", "o2"]  # ignored types come along
    assert o.select_executions(shop, numbers=1).event_types == ("backup",)
    with pytest.raises(ValueError, match="ignored type"):
        o.select_executions(shop, containing="i1", ignore=ignore)
    with pytest.raises(ValueError, match="from 0 to 1"):
        o.select_executions(shop, numbers=[2])
    with pytest.raises(ValueError, match="either"):
        o.select_executions(shop)


def test_executions_follow_object_relations() -> None:
    ocel = o.OCEL.from_tables(
        events={"event_id": ["1", "2"], "activity": ["a", "b"], "timestamp": ["2024", "2025"]},
        objects={"object_id": ["x", "y"], "object_type": ["T", "T"]},
        relations={"event_id": ["1", "2"], "object_id": ["x", "y"]},
        object_relations={"source_id": ["x"], "target_id": ["y"]},
    )
    assert o.executions(ocel).n_rows == 1


def test_sampling_is_reproducible() -> None:
    ocel = o.datasets.order_management(n_orders=80)
    count = o.executions(ocel).n_rows
    a, b = (o.sample_executions(ocel, n=5, seed=3) for _ in range(2))
    assert a == b
    assert o.executions(a).n_rows == 5
    assert o.sample_executions(ocel, frac=1.0) == ocel
    assert o.sample_executions(ocel, frac=0.0).n_events == 0
    with pytest.raises(ValueError, match="number of executions"):
        o.sample_executions(ocel, n=count + 1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        o.sample_executions(ocel, frac=2)


def test_pieces_compose_and_pickle(shop: o.OCEL) -> None:
    steps = o.filter_object_types(keep=["order", "item"]) | o.flatten(object_type="order")
    assert pickle.loads(pickle.dumps(steps))(shop) == steps(shop)
    assert (shop | steps).n_cases == 2


def test_masks_are_checked(shop: o.OCEL) -> None:
    with pytest.raises(ValueError, match="mask"):
        shop.filter_events(np.ones(3, dtype=bool))
    with pytest.raises((TypeError, ValueError), match="mask"):
        shop.filter_objects(np.arange(shop.n_objects))


def test_dataset() -> None:
    a = o.datasets.order_management(n_orders=60, seed=5)
    assert a == o.datasets.order_management(n_orders=60, seed=5)
    assert a != o.datasets.order_management(n_orders=60, seed=6)
    for log in (a, o.datasets.order_management(n_orders=1)):
        for trace in o.flatten(log, object_type="item").to_traces():
            assert trace[0] == "place order"
            assert trace[-1] == "package delivered"
        for trace in o.flatten(log, object_type="order").to_traces():
            assert trace[:2] == ("place order", "confirm order")
    effects = o.flattening_effects(a)
    assert effects["duplicated_events"].max() > 0
    assert effects["divergent_events"].max() > 0
    with pytest.raises(ValueError, match="n_orders"):
        o.datasets.order_management(n_orders=-1)
