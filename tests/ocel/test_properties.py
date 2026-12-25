"""Properties that hold for every log, checked on generated ones."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.testing import assert_log_equal

o = ia.ocel
TYPES = ["order", "item", "창고"]
START = np.datetime64("2024-01-01", "ns")
# Text that all three formats can hold: no control characters and no lone surrogates.
TEXT = st.text(st.characters(exclude_categories=["Cc", "Cs", "Cn"]), min_size=1, max_size=6)
VALUES = {
    "text": TEXT,
    "whole": st.integers(-(2**62), 2**62),
    "real": st.floats(allow_nan=False, allow_infinity=False),
    "flag": st.booleans(),
    "when": st.integers(0, 10**9).map(lambda s: START + np.timedelta64(s, "s")),
}


@st.composite
def tables(draw: st.DrawFn) -> dict[str, Any]:
    """Keyword arguments of `OCEL.from_tables`."""
    n = draw(st.integers(0, 8))
    m = draw(st.integers(0, 6))
    events: list[dict[str, Any]] = []
    for k in range(n):
        # Few distinct times, so that ties are common.
        time = START + np.timedelta64(draw(st.integers(0, 4)), "h")
        row = {"event_id": f"e{k}", "activity": draw(st.sampled_from("abc다")), "timestamp": time}
        row |= {name: draw(st.none() | values) for name, values in VALUES.items()}
        began = draw(st.none() | st.integers(-3, 1))
        row["start_timestamp"] = None if began is None else time + np.timedelta64(began, "h")
        events.append(row)
    objects = [
        {
            "object_id": f"x{k}",
            "object_type": draw(st.sampled_from(TYPES)),
            "price": draw(st.none() | VALUES["real"]),
        }
        for k in range(m)
    ]
    out: dict[str, Any] = {"events": events or {"event_id": [], "activity": [], "timestamp": []}}
    if not m:
        return out
    out["objects"] = objects
    thing = st.integers(0, m - 1).map(lambda k: f"x{k}")
    qualifier = st.sampled_from(["", "r", "주"])
    if n:
        pairs = draw(st.lists(st.tuples(st.integers(0, n - 1), thing, qualifier), max_size=16))
        if pairs:
            out["relations"] = [
                {"event_id": f"e{e}", "object_id": x, "qualifier": q} for e, x, q in pairs
            ]
    links = draw(st.lists(st.tuples(thing, thing, qualifier), max_size=5))
    if links:
        out["object_relations"] = [
            {"source_id": a, "target_id": b, "qualifier": q} for a, b, q in links
        ]
    changes = draw(st.dictionaries(st.tuples(thing, st.integers(1, 9)), VALUES["text"], max_size=5))
    if changes:
        out["object_changes"] = [
            {
                "object_id": x,
                "attribute": "state",
                "timestamp": START + np.timedelta64(t, "D"),
                "value": v,
            }
            for (x, t), v in changes.items()
        ]
    return out


logs = tables().map(lambda parts: o.OCEL.from_tables(**parts))


@pytest.mark.parametrize("suffix", ["json", "xml", "sqlite"])
@given(ocel=logs)
def test_files_round_trip(suffix: str, ocel: o.OCEL) -> None:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"log.{suffix}"
        o.write(ocel, path)
        assert o.read(path) == ocel


@given(parts=tables(), seed=st.integers(0, 99))
def test_row_order_does_not_matter(parts: dict[str, Any], seed: int) -> None:
    rng = np.random.default_rng(seed)
    mixed = {
        name: [rows[i] for i in rng.permutation(len(rows))] if isinstance(rows, list) else rows
        for name, rows in parts.items()
    }
    a, b = o.OCEL.from_tables(**parts), o.OCEL.from_tables(**mixed)
    assert a == b
    assert a.fingerprint() == b.fingerprint()


@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from(["c1", "c2", "c10", "다"]),
            st.sampled_from("abc"),
            st.integers(0, 5),
            st.integers(0, 9),
        ),
        min_size=1,
        max_size=20,
    )
)
def test_single_id_column_is_an_ordinary_log(rows: list[tuple[str, str, int, int]]) -> None:
    case, activity, hour, extra = zip(*rows, strict=True)
    table = {
        "case_id": list(case),
        "activity": list(activity),
        "timestamp": START + np.array(hour).astype("timedelta64[h]"),
        "extra": np.array(extra),
    }
    ocel = o.OCEL.from_event_table(table, objects={"case": "case_id"})
    flat = o.flatten(ocel, object_type="case", event_id=None)
    assert_log_equal(flat, ia.EventLog.from_columns(table))


@given(ocel=logs)
def test_projection_is_the_dfg_of_the_flat_log(ocel: o.OCEL) -> None:
    graph = o.discover_ocdfg(ocel)
    for name in ocel.object_types:
        assert graph.project(name) == (
            flat := ia.DFG.from_log(o.flatten(ocel, object_type=name))
        ), name
        assert dict(graph.project(name).meta) == dict(flat.meta)


def check(part: o.OCEL, whole: o.OCEL) -> None:
    """``part`` is consistent in itself and contains nothing that ``whole`` does not."""
    # from_tables raises for every relation to an unknown event or object.
    again = o.OCEL.from_tables(
        events=part.events.select("event_id", "activity", "timestamp"),
        objects=part.objects.select("object_id", "object_type"),
        relations=part.relations,
        object_relations=part.object_relations,
    )
    assert (again.n_events, again.n_objects, again.n_relations) == (
        part.n_events, part.n_objects, part.n_relations,
    )  # fmt: skip

    def triples(ocel: o.OCEL) -> set[tuple[str, str, str]]:
        t = ocel.relations
        return set(
            zip(
                t["event_id"].tolist(),
                t["object_id"].tolist(),
                t["qualifier"].tolist(),
                strict=True,
            )
        )

    events, objects = set(part.event_ids.tolist()), set(part.object_ids.tolist())
    # Exactly the relations between the remaining events and objects remain.
    assert triples(part) == {t for t in triples(whole) if t[0] in events and t[1] in objects}


@given(ocel=logs, data=st.data())
def test_filters_leave_no_dangling_relations(ocel: o.OCEL, data: st.DataObject) -> None:
    orphans = data.draw(st.sampled_from(["keep", "drop"]))
    ids = data.draw(st.lists(st.sampled_from(ocel.object_ids.tolist()))) if ocel.n_objects else []
    n = data.draw(st.integers(0, o.executions(ocel).n_rows))
    with ia.ignore_missing_activities():
        by_type = (
            o.filter_event_types(ocel, keep=["a", "b"], orphans=orphans),
            o.filter_object_types(ocel, drop="order", orphans=orphans),
        )
    for part in (
        *by_type,
        o.filter_time(ocel, start="2024-01-01 01:00", end="2024-01-01 03:00", orphans=orphans),
        o.select_objects(ocel, ids=ids),
        o.select_objects(ocel, ids=ids, related=False),
        o.sample_executions(ocel, n=n, seed=1),
        o.sample_executions(ocel, frac=0.5, seed=1, ignore=ocel.object_types[:1]),
    ):
        check(part, ocel)


@given(ocel=logs)
def test_executions_partition_the_events(ocel: o.OCEL) -> None:
    table = o.executions(ocel)
    assert table["events"].sum() == ocel.n_events
    assert table["objects"].sum() <= ocel.n_objects
    parts = [o.select_executions(ocel, numbers=k) for k in range(table.n_rows)]
    assert [p.n_events for p in parts] == table["events"].tolist()
    assert [p.n_objects for p in parts] == table["objects"].tolist()


@given(ocel=logs)
def test_effects_agree_with_the_flat_logs(ocel: o.OCEL) -> None:
    effects = o.flattening_effects(ocel)
    for k, name in enumerate(effects["object_type"].tolist()):
        flat = o.flatten(ocel, object_type=name)
        distinct = len(set(flat["event_id"].tolist())) if flat.n_events else 0
        assert effects["flat_events"][k] == flat.n_events
        assert effects["events"][k] == distinct
        assert effects["lost_events"][k] == ocel.n_events - distinct
