"""DFG: the directly-follows graph."""

from __future__ import annotations

import itertools
import json
import pickle

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.models import END, START
from intarsia.testing import strategies as ist


@pytest.fixture
def dfg() -> ia.DFG:
    return ia.DFG.from_log(ia.datasets.simple("L1"))


def test_from_log_counts(dfg: ia.DFG) -> None:
    assert dfg.activities == ("a", "b", "c", "d", "e")
    assert dict(dfg.edges) == {
        ("a", "b"): 3, ("a", "c"): 2, ("a", "e"): 1, ("b", "c"): 3,
        ("b", "d"): 2, ("c", "b"): 2, ("c", "d"): 3, ("e", "d"): 1,
    }  # fmt: skip
    assert dict(dfg.start_activities) == {"a": 6}
    assert dict(dfg.end_activities) == {"d": 6}
    assert dict(dfg.activity_counts) == {"a": 6, "b": 5, "c": 5, "d": 6, "e": 1}
    assert (dfg.n_cases, dfg.n_edges) == (6, 8)
    assert dfg.edge_metrics == {}
    assert dfg.node_metrics == {}
    assert repr(dfg) == "DFG(5 activities · 8 edges · 6 cases)"
    assert repr(ia.DFG({("a", "a"): 1}, n_cases=1)) == "DFG(1 activity · 1 edge · 1 case)"


def test_from_log_durations() -> None:
    log = ia.EventLog.from_records(
        [
            (1, "a", "2024-01-01 00:00:00"), (1, "b", "2024-01-01 00:00:10"),
            (2, "a", "2024-01-01 00:00:00"), (2, "b", "2024-01-01 00:00:20"),
            (3, "a", "2024-01-01 00:00:00"), (3, "b", "2024-01-01 00:01:30"),
            (4, "a", "2024-01-01 00:00:00"), (4, "b", "2024-01-01 00:00:40"), (4, "c", "2024-01-01 00:00:40"),
        ],
        columns=["case_id", "activity", "timestamp"],
    )  # fmt: skip
    dfg = ia.DFG.from_log(log)
    assert sorted(dfg.edge_metrics) == [
        "max_duration",
        "mean_duration",
        "median_duration",
        "min_duration",
    ]
    ab = {name: layer["a", "b"] for name, layer in dfg.edge_metrics.items()}
    assert ab == {
        "mean_duration": 40.0,
        "median_duration": 30.0,
        "min_duration": 10.0,
        "max_duration": 90.0,
    }
    assert {name: layer["b", "c"] for name, layer in dfg.edge_metrics.items()} == dict.fromkeys(
        ab, 0.0
    )
    assert all(set(layer) == set(dfg.edges) for layer in dfg.edge_metrics.values())
    odd = ia.DFG.from_log(log.filter_cases(log.case_ids <= 3))
    assert odd.edge_metrics["median_duration"]["a", "b"] == 20.0
    assert ia.DFG.from_log(log.drop_columns("timestamp")).edge_metrics == {}


def test_from_log_edge_cases() -> None:
    empty = ia.DFG.from_log(ia.EventLog.from_traces([]))
    assert (empty.activities, dict(empty.edges), empty.n_cases) == ((), {}, 0)
    assert empty.probabilities() == {}
    assert empty.to_table().n_rows == 0
    assert empty.matrix().shape == (0, 0)
    singles = ia.DFG.from_log(ia.EventLog.from_traces(["a", "b", "a"], start="2024-01-01"))
    assert dict(singles.edges) == {}
    assert singles.edge_metrics == {}
    assert dict(singles.start_activities) == dict(singles.end_activities) == {"a": 2, "b": 1}
    loop = ia.DFG.from_log(ia.EventLog.from_text("aaa"))
    assert dict(loop.edges) == {("a", "a"): 2}
    # the last event of one case and the first of the next are not connected
    assert ("b", "a") not in ia.DFG.from_log(ia.EventLog.from_text("ab, ab")).edges


def test_from_log_with_a_large_vocabulary_uses_the_sparse_path() -> None:
    rng = np.random.default_rng(0)
    traces = [[f"act{i}" for i in rng.integers(0, 2500, size=5)] for _ in range(200)]
    dfg = ia.DFG.from_log(ia.EventLog.from_traces(traces))
    expected: dict[tuple[str, str], int] = {}
    for trace in traces:
        for pair in itertools.pairwise(trace):
            expected[pair] = expected.get(pair, 0) + 1
    assert dict(dfg.edges) == expected


def test_manual_construction_and_defaults() -> None:
    dfg = ia.DFG(
        {("a", "b"): 2, ("b", "c"): 1, ("x", "y"): 0},
        start_activities={"a": 2},
        end_activities={"b": 1, "c": 1},
        activities=["z"],
    )
    assert dfg.activities == ("a", "b", "c", "z")  # zero edges dropped, extra activity kept
    assert dfg.n_cases == 2  # defaults to the number of starts
    assert dict(dfg.activity_counts) == {"a": 2, "b": 2, "c": 1, "z": 0}
    assert dfg.successors("a") == ("b",)
    assert dfg.predecessors("c") == ("b",)
    assert dfg.successors("z") == ()
    assert ia.DFG() == ia.DFG({})
    with pytest.raises(KeyError, match="no activity 'q'"):
        dfg.successors("q")
    for bad in (
        {("a",): 1},
        {"ab": 1},
        {("a", 1): 1},
        {("a", "b"): -1},
        {("a", "b"): 1.5},
        {("a", "b"): True},
    ):
        with pytest.raises(ia.ModelError):
            ia.DFG(bad)  # type: ignore[arg-type]
    with pytest.raises(ia.ModelError, match="start_activities"):
        ia.DFG({}, start_activities={"a": -1})
    with pytest.raises(ia.ModelError, match="n_cases"):
        ia.DFG({}, n_cases=-1)


def test_views_are_read_only(dfg: ia.DFG) -> None:
    for view in (
        dfg.edges,
        dfg.start_activities,
        dfg.end_activities,
        dfg.activity_counts,
        dfg.edge_metrics,
        dfg.node_metrics,
    ):
        with pytest.raises(TypeError):
            view["x"] = 1  # type: ignore[index]
    with pytest.raises(AttributeError):
        dfg.n_cases = 3  # type: ignore[misc]


def test_metric_layers(dfg: ia.DFG) -> None:
    delta = dfg.with_edge_metric("delta", {("a", "b"): 0.5, ("d", "a"): -1.0})
    load = delta.with_node_metric("load", {"a": 0.9})
    assert dfg.edge_metrics == {}  # the original is unchanged
    assert delta.edge_metrics["delta"]["a", "b"] == 0.5
    assert load.node_metrics["load"] == {"a": 0.9}
    assert dict(load.edges) == dict(dfg.edges)
    assert load.with_edge_metric("delta", {}).edge_metrics["delta"] == {}
    with pytest.raises(ia.ModelError, match="not a pair of known activities"):
        dfg.with_edge_metric("x", {("a", "nope"): 1.0})
    with pytest.raises(ia.ModelError, match="unknown activities"):
        dfg.with_node_metric("x", {"nope": 1.0})
    with pytest.raises(TypeError):
        delta.edge_metrics["delta"]["a", "b"] = 1.0  # type: ignore[index]


def test_matrix(dfg: ia.DFG) -> None:
    m = dfg.matrix()
    assert m.shape == (5, 5)
    assert m.dtype.kind == "i"
    assert m[0, 1] == 3
    assert m[1, 0] == 0
    assert m.sum() == sum(dfg.edges.values())
    layered = dfg.with_edge_metric("w", {("a", "b"): 2.5})
    w = layered.matrix("w")
    assert w[0, 1] == 2.5
    assert np.isnan(w[0, 2])
    assert layered.matrix("w", fill=0.0)[0, 2] == 0.0
    with pytest.raises(KeyError, match="no edge metric 'nope'"):
        dfg.matrix("nope")


def test_probabilities(dfg: ia.DFG) -> None:
    p = dfg.probabilities()
    assert p[START, "a"] == 1.0
    assert p["d", END] == 1.0
    assert p["a", "b"] == pytest.approx(0.5)
    assert p["b", "c"] == pytest.approx(0.6)
    assert (START, "b") not in p
    for node in (START, *dfg.activities):
        assert sum(v for (a, _), v in p.items() if a == node) == pytest.approx(1.0)
    mixed = ia.DFG.from_log(ia.EventLog.from_text("ab*3, a, b")).probabilities()
    assert mixed[START, "a"] == pytest.approx(0.8)
    assert mixed["a", END] == pytest.approx(0.25)
    assert (ia.DFG.START, ia.DFG.END) == (START, END)


def test_tables(dfg: ia.DFG) -> None:
    table = dfg.to_table()
    assert table.columns == ("source", "target", "frequency")
    assert table.n_rows == 8
    assert table["frequency"].sum() == 17
    assert table.sort("frequency", descending=True).row(0)["frequency"] == 3
    layered = dfg.with_edge_metric("delta", {("a", "b"): 1.0, ("d", "a"): -2.0}).to_table()
    assert layered.n_rows == 9  # a pair that only exists in a layer gets a row
    row = next(r for r in layered.rows() if (r["source"], r["target"]) == ("d", "a"))
    assert (row["frequency"], row["delta"]) == (0, -2.0)
    assert np.isnan(layered["delta"]).sum() == 7
    nodes = dfg.with_node_metric("load", {"a": 1.5}).node_table()
    assert nodes.columns == ("activity", "events", "starts", "ends", "load")
    assert nodes["events"].tolist() == [6, 5, 5, 6, 1]
    assert nodes["starts"].tolist() == [6, 0, 0, 0, 0]
    assert nodes["ends"].tolist() == [0, 0, 0, 6, 0]


def test_serialization_and_equality() -> None:
    dfg = ia.DFG.from_log(
        ia.EventLog.from_text("ab*2, 가나", sep="", start="2024-01-01")
    ).with_node_metric("n", {"a": 1.0})
    data = dfg.to_dict()
    assert data["type"] == "DFG"
    restored = ia.DFG.from_dict(json.loads(json.dumps(data, ensure_ascii=False)))
    assert restored == dfg
    assert restored.to_dict() == data
    assert pickle.loads(pickle.dumps(dfg)) == dfg
    assert dfg != dfg.with_node_metric("n", {"a": 2.0})
    assert dfg != ia.DFG.from_log(ia.EventLog.from_text("ab*2"))
    assert (dfg == "dfg") is False
    with pytest.raises(TypeError):
        hash(dfg)


def test_plot_is_declared_but_not_available_yet(dfg: ia.DFG) -> None:
    import importlib.util

    if importlib.util.find_spec("intarsia.plot") is not None:
        pytest.skip("intarsia.plot exists; its own tests cover drawing")
    with pytest.raises(
        ia.FeatureNotAvailableError, match=r"DFG.plot\(\) needs intarsia.plot.process_map\(\)"
    ):
        dfg.plot()
    assert dfg._repr_svg_() is None


def test_plot_delegation_contract(dfg: ia.DFG, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    calls: list[tuple[object, dict[str, object]]] = []

    class Figure:
        def _repr_svg_(self) -> str:
            return "<svg/>"

    def process_map(model: object, **kwargs: object) -> Figure:
        calls.append((model, kwargs))
        return Figure()

    fake = types.ModuleType("intarsia.plot")
    fake.process_map = process_map  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "intarsia.plot", fake)
    assert isinstance(dfg.plot(metric="frequency"), Figure)
    assert calls == [(dfg, {"metric": "frequency"})]
    assert dfg._repr_svg_() == "<svg/>"
    fake.process_map = lambda model, **kw: "<svg>text</svg>"  # type: ignore[attr-defined]
    assert dfg._repr_svg_() == "<svg>text</svg>"
    fake.process_map = lambda model, **kw: 1 / 0  # type: ignore[attr-defined]
    assert dfg._repr_svg_() is None  # a broken renderer never breaks the notebook repr
    del fake.process_map
    with pytest.raises(ia.FeatureNotAvailableError, match="process_map"):
        dfg.plot()


# ---------------------------------------------------------------------- meta


def test_meta_defaults_to_empty_and_is_immutable() -> None:
    dfg = ia.DFG({("a", "b"): 3})
    assert dict(dfg.meta) == {}
    assert "meta" not in repr(dfg)
    noted = ia.DFG(
        {("a", "b"): 3}, meta={"simplified": {"activities": 0.8, "paths": 0.5}, "tags": ["x", "y"]}
    )
    assert noted.meta["simplified"]["paths"] == 0.5
    assert noted.meta["tags"] == ("x", "y")  # sequences are stored as tuples
    with pytest.raises(TypeError):
        noted.meta["new"] = 1  # type: ignore[index]
    with pytest.raises(TypeError):
        noted.meta["simplified"]["paths"] = 1.0
    with pytest.raises(AttributeError):
        noted.meta = {}  # type: ignore[misc]
    source = {"inner": {"n": 1}, "items": [1, 2]}
    kept = ia.DFG({}, meta=source)
    source["inner"]["n"] = 99  # type: ignore[index]
    source["items"].append(3)  # type: ignore[union-attr]
    assert kept.meta["inner"]["n"] == 1  # a deep copy: later changes do not leak in
    assert kept.meta["items"] == (1, 2)


def test_meta_is_not_part_of_equality() -> None:
    plain = ia.DFG({("a", "b"): 3})
    noted = plain.with_meta(source="orders")
    assert noted == plain
    assert (noted != plain) is False
    assert noted.meta != plain.meta
    with pytest.raises(TypeError):
        hash(noted)  # DFGs stay unhashable, as before


def test_with_meta_and_without_meta() -> None:
    dfg = ia.DFG({("a", "b"): 3}, n_cases=7)
    one = dfg.with_meta(source="orders", share=0.25)
    assert dict(dfg.meta) == {}  # the original is untouched
    assert dict(one.meta) == {"source": "orders", "share": 0.25}
    two = one.with_meta({"share": 0.5, "not an identifier": None}, flag=True)
    assert dict(two.meta) == {
        "source": "orders",
        "share": 0.5,
        "not an identifier": None,
        "flag": True,
    }
    assert dict(one.with_meta().meta) == dict(one.meta)
    assert dict(two.without_meta("share", "flag", "unknown").meta) == {
        "source": "orders",
        "not an identifier": None,
    }
    assert dict(two.without_meta().meta) == {}
    assert two == dfg
    assert two.n_cases == 7
    with pytest.raises(ia.ModelError, match="mapping or keywords"):
        one.with_meta("source")  # type: ignore[arg-type]


def test_meta_survives_metrics_dict_and_pickle() -> None:
    dfg = ia.DFG.from_log(ia.EventLog.from_text("abc*2, ac", start="2024-01-01", step="1h"))
    noted = dfg.with_meta(
        simplified={"activities": 1.0, "paths": 0.75}, steps=["a", ["b", 2]], n=3, off=None
    )
    expected = {
        "simplified": {"activities": 1.0, "paths": 0.75},
        "steps": ["a", ["b", 2]],
        "n": 3,
        "off": None,
    }
    layered = noted.with_edge_metric("delta", {("a", "b"): 1.5}).with_node_metric(
        "load", {"a": 2.0}
    )
    assert layered.meta == noted.meta
    assert "delta" in layered.edge_metrics
    data = layered.to_dict()
    assert data["meta"] == expected
    assert type(data["meta"]["simplified"]) is dict
    assert type(data["meta"]["steps"]) is list
    restored = ia.DFG.from_dict(json.loads(json.dumps(data)))
    assert restored == layered
    assert restored.meta == layered.meta
    assert restored.to_dict() == data
    clone = pickle.loads(pickle.dumps(layered))
    assert clone == layered
    assert clone.meta == layered.meta
    assert (
        dict(ia.DFG.from_dict({k: v for k, v in data.items() if k != "meta"}).meta) == {}
    )  # older dicts


def test_pickles_written_before_meta_still_load() -> None:
    dfg = ia.DFG({("a", "b"): 3})
    old = object.__new__(ia.DFG)
    old.__setstate__(dfg._parts())
    assert old == dfg
    assert dict(old.meta) == {}


def test_meta_must_be_json_serializable() -> None:
    assert ia.DFG(
        {}, meta={"n": np.int64(3), "x": np.float64(0.5), "ok": np.bool_(True)}
    ).to_dict()["meta"] == {
        "n": 3,
        "x": 0.5,
        "ok": True,
    }
    for bad, message in [
        ({"when": np.datetime64("2024-01-01")}, r"meta\['when'\]: date.* is not JSON-serializable"),
        ({"s": {1, 2}}, r"meta\['s'\]: set value"),
        ({"deep": {"list": [1, object()]}}, r"meta\['deep'\]\['list'\]\[1\]: object value"),
        ({1: "x"}, "meta: keys must be str, got 1"),
        ({"a": {2: "x"}}, r"meta\['a'\]: keys must be str"),
        ({"x": float("nan")}, r"meta\['x'\]: nan is not JSON-serializable; use None"),
        ({"x": float("inf")}, "is not JSON-serializable"),
        ({"arr": np.arange(3)}, r"meta\['arr'\]: ndarray value"),
    ]:
        with pytest.raises(ia.ModelError, match=message):
            ia.DFG({}, meta=bad)  # type: ignore[arg-type]
    with pytest.raises(ia.ModelError, match="meta must be a mapping"):
        ia.DFG({}, meta=[("a", 1)])  # type: ignore[arg-type]
    with pytest.raises(ia.ModelError, match=r"meta\['bad'\]"):
        ia.DFG({}).with_meta(bad={1})


# ---------------------------------------------------------------------- durations of arrows


def _timed_log(rows: list[tuple[int, str, str | None, str]]) -> ia.EventLog:
    """Rows of (case, activity, start, end); a start of None is unknown."""
    return ia.EventLog.from_records(
        [{"case_id": c, "activity": a, "start": s, "timestamp": e} for c, a, s, e in rows],
        timestamp="timestamp",
        start_timestamp="start",
    )


def test_duration_of_an_arrow_is_the_time_between_the_activities() -> None:
    log = _timed_log(
        [
            (1, "a", "2024-01-01T09:00", "2024-01-01T09:10"),
            (1, "b", "2024-01-01T09:30", "2024-01-01T10:00"),  # waited 20 min, worked 30
            (1, "c", "2024-01-01T10:00", "2024-01-01T10:05"),  # waited 0, worked 5
            (2, "a", "2024-01-02T09:00", "2024-01-02T09:20"),
            (2, "b", "2024-01-02T10:00", "2024-01-02T10:10"),  # waited 40 min, worked 10
        ]
    )
    dfg = ia.DFG.from_log(log)
    assert dict(dfg.edges) == {("a", "b"): 2, ("b", "c"): 1}
    assert dfg.edge_metrics["mean_duration"]["a", "b"] == 30 * 60  # not 50 and 60 minutes
    assert dfg.edge_metrics["median_duration"]["a", "b"] == 30 * 60
    assert dfg.edge_metrics["min_duration"]["a", "b"] == 20 * 60
    assert dfg.edge_metrics["max_duration"]["a", "b"] == 40 * 60
    assert dfg.edge_metrics["mean_duration"]["b", "c"] == 0
    assert set(dfg.node_metrics) == {
        "mean_service_time",
        "median_service_time",
        "min_service_time",
        "max_service_time",
    }
    assert dict(dfg.node_metrics["mean_service_time"]) == {"a": 15 * 60, "b": 20 * 60, "c": 5 * 60}
    assert dict(dfg.node_metrics["min_service_time"]) == {"a": 10 * 60, "b": 10 * 60, "c": 5 * 60}
    assert dict(dfg.node_metrics["max_service_time"]) == {"a": 20 * 60, "b": 30 * 60, "c": 5 * 60}
    assert dict(dfg.node_metrics["median_service_time"]) == {
        "a": 15 * 60,
        "b": 20 * 60,
        "c": 5 * 60,
    }
    assert dict(dfg.meta) == {}
    assert dfg.node_table().columns[-4:] == tuple(dfg.node_metrics)
    assert "between" in (ia.DFG.from_log.__doc__ or "")


def test_durations_without_start_timestamps_run_from_completion_to_completion() -> None:
    log = ia.EventLog.from_text("abc*2, ac", start="2024-01-01", step="30min")
    dfg = ia.DFG.from_log(log)
    assert set(dfg.edge_metrics) == {
        "mean_duration",
        "median_duration",
        "min_duration",
        "max_duration",
    }
    assert all(seconds == 1800 for seconds in dfg.edge_metrics["mean_duration"].values())
    assert dict(dfg.node_metrics) == {}  # nothing is known about the time inside activities
    assert dict(dfg.meta) == {}
    with_role = log.with_column("began", log.timestamps).with_roles(start_timestamp="began")
    same = ia.DFG.from_log(with_role)
    assert same == ia.DFG.from_log(with_role)
    assert dict(same.edge_metrics["mean_duration"]) == dict(dfg.edge_metrics["mean_duration"])
    assert set(same.node_metrics["mean_service_time"].values()) == {0.0}  # instantaneous events


def test_overlapping_activities_count_as_zero_and_are_reported() -> None:
    log = _timed_log(
        [
            (1, "a", "2024-01-01T09:00", "2024-01-01T10:00"),
            (1, "b", "2024-01-01T09:30", "2024-01-01T10:30"),  # started before a completed
            (2, "a", "2024-01-01T09:00", "2024-01-01T10:00"),
            (2, "b", "2024-01-01T10:10", "2024-01-01T10:30"),
        ]
    )
    dfg = ia.DFG.from_log(log)
    assert dfg.edge_metrics["min_duration"]["a", "b"] == 0  # clamped, not -30 minutes
    assert dfg.edge_metrics["max_duration"]["a", "b"] == 600
    assert dfg.edge_metrics["mean_duration"]["a", "b"] == 300
    assert dict(dfg.meta) == {"overlapping_pairs": 1}
    assert dfg.node_metrics["mean_service_time"]["b"] == (3600 + 1200) / 2


def test_unknown_starts_fall_back_to_the_completion_time() -> None:
    log = _timed_log(
        [
            (1, "a", "2024-01-01T09:00", "2024-01-01T09:10"),
            (1, "b", None, "2024-01-01T10:00"),  # start unknown: completion to completion
            (2, "a", None, "2024-01-01T09:00"),
            (2, "b", "2024-01-01T09:40", "2024-01-01T10:00"),
            (3, "c", None, "2024-01-01T09:00"),
        ]
    )
    dfg = ia.DFG.from_log(log)
    assert dfg.edge_metrics["max_duration"]["a", "b"] == 50 * 60
    assert dfg.edge_metrics["min_duration"]["a", "b"] == 40 * 60
    assert dict(dfg.node_metrics["mean_service_time"]) == {
        "a": 600.0,
        "b": 1200.0,
    }  # known starts only
    assert "c" not in dfg.node_metrics["mean_service_time"]
    assert dfg.node_table()["mean_service_time"].tolist()[:2] == [600.0, 1200.0]
    assert np.isnan(dfg.node_table()["mean_service_time"][2])
    all_unknown = log.with_column("start", np.full(log.n_events, np.datetime64("NaT", "ns")))
    assert dict(ia.DFG.from_log(all_unknown).node_metrics) == {}


def test_a_start_after_the_completion_is_treated_as_the_completion() -> None:
    log = _timed_log(
        [
            (1, "a", "2024-01-01T09:00", "2024-01-01T09:10"),
            (1, "b", "2024-01-01T11:00", "2024-01-01T10:00"),
        ]
    )
    dfg = ia.DFG.from_log(log)
    assert dfg.edge_metrics["mean_duration"]["a", "b"] == 50 * 60  # never later than the timestamp
    assert dfg.node_metrics["mean_service_time"]["b"] == 0


@given(st.data())
def test_durations_match_a_plain_python_reference(data: st.DataObject) -> None:
    log = data.draw(ist.event_logs(timestamps=True, min_cases=1, max_cases=5, max_length=5))
    offsets = data.draw(
        st.lists(st.integers(-600, 3600) | st.none(), min_size=log.n_events, max_size=log.n_events)
    )
    ts = log.timestamps
    began = np.array(
        [
            np.datetime64("NaT", "ns") if o is None else t - np.timedelta64(o, "s")
            for t, o in zip(ts, offsets, strict=True)
        ],
        dtype="datetime64[ns]",
    )
    timed = log.with_column("began", began).with_roles(start_timestamp="began")
    dfg = ia.DFG.from_log(timed)
    waits: dict[tuple[str, str], list[float]] = {}
    service: dict[str, list[float]] = {}
    overlapping = 0
    for trace in timed:
        labels, ends, starts = trace.activities, trace.timestamps, trace["began"]
        for i, label in enumerate(labels):
            begin = ends[i] if np.isnat(starts[i]) else min(ends[i], starts[i])
            if not np.isnat(starts[i]):
                service.setdefault(label, []).append((ends[i] - begin) / np.timedelta64(1, "s"))
            if i:
                gap = (begin - ends[i - 1]) / np.timedelta64(1, "s")
                overlapping += gap < 0
                waits.setdefault((labels[i - 1], label), []).append(max(gap, 0.0))
    assert dfg.meta.get("overlapping_pairs", 0) == overlapping
    if not waits:
        assert dict(dfg.edge_metrics) == {}
    for edge, values in waits.items():
        assert dfg.edges[edge] == len(values)
        assert dfg.edge_metrics["mean_duration"][edge] == pytest.approx(np.mean(values))
        assert dfg.edge_metrics["median_duration"][edge] == pytest.approx(np.median(values))
        assert dfg.edge_metrics["min_duration"][edge] == pytest.approx(min(values))
        assert dfg.edge_metrics["max_duration"][edge] == pytest.approx(max(values))
    assert set(dfg.node_metrics.get("mean_service_time", {})) == set(service)
    for label, values in service.items():
        assert dfg.node_metrics["mean_service_time"][label] == pytest.approx(np.mean(values))
        assert dfg.node_metrics["median_service_time"][label] == pytest.approx(np.median(values))
        assert dfg.node_metrics["max_service_time"][label] == pytest.approx(max(values))
    assert ia.DFG.from_dict(dfg.to_dict()) == dfg


# ---------------------------------------------------------------------- units of the tables


def test_tables_of_core_and_models_carry_units() -> None:
    from intarsia.models import metric_unit

    log = ia.datasets.request_handling()
    variants = log.variants()
    assert dict(variants.units) == {"cases": "count", "share": "share"}
    assert variants["share"].dtype == np.float64  # values stay fractions
    assert str(variants).splitlines()[1].endswith("%")
    dfg = ia.DFG.from_log(log)
    edges = dfg.to_table()
    assert edges.unit("frequency") == "count"
    for layer in ("mean_duration", "median_duration", "min_duration", "max_duration"):
        assert edges.unit(layer) == "seconds"
    assert edges.unit("source") is None
    nodes = dfg.node_table()
    assert {nodes.unit(c) for c in ("events", "starts", "ends")} == {"count"}
    pair = next(iter(dfg.edges))
    extra = dfg.with_edge_metric("case_share", {pair: 0.5}).with_edge_metric(
        "stability", {pair: 0.5}
    )
    assert extra.to_table().unit("case_share") == "share"
    assert extra.to_table().unit("stability") is None  # an unknown name gets no unit
    timed = log.with_column("began", log.timestamps).with_roles(start_timestamp="began")
    assert ia.DFG.from_log(timed).node_table().unit("mean_service_time") == "seconds"
    assert [metric_unit(n) for n in ("duration", "x_time", "probability", "share", "a_count", "cases", "events", "weight")] == [
        "seconds", "seconds", "share", "share", "count", "count", "count", None,
    ]  # fmt: skip
    assert dict(log.describe().units) == {"value": "count"}  # counts get separators
