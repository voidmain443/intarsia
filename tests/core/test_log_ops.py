"""EventLog transformations, views, exports and identity."""

from __future__ import annotations

import copy
import datetime as dt
import pickle

import numpy as np
import pytest

import intarsia as ia
from intarsia.testing import assert_log_equal


@pytest.fixture
def log() -> ia.EventLog:
    return ia.datasets.request_handling()


@pytest.fixture
def toy() -> ia.EventLog:
    return ia.EventLog.from_text("abcd*3, acbd*2, aed")


# ---------------------------------------------------------------------- filtering


def test_filter_events_recompacts_and_drops_emptied_cases() -> None:
    log = ia.EventLog.from_traces(["abc", "bb", "ca"], case_attributes={"w": [1, 2, 3]})
    out = log.filter_events(log.labels != "b")
    assert out.to_traces() == [("a", "c"), ("c", "a")]
    assert out.case_ids.tolist() == [0, 2]
    assert out.activities == ("a", "c")
    assert out.activity_codes.max() == 1
    assert out.case_attr("w").tolist() == [1, 3]
    assert out.offsets.tolist() == [0, 2, 4]
    assert log.to_traces() == [("a", "b", "c"), ("b", "b"), ("c", "a")]  # the original is untouched
    assert log.filter_events(np.ones(log.n_events, bool)) == log
    assert log.filter_events(np.zeros(log.n_events, bool)).n_cases == 0


def test_filter_cases_and_masks_are_validated(log: ia.EventLog) -> None:
    out = log.filter_cases(log.case_attr("tier") == "gold")
    assert out.case_ids.tolist() == [3, 5]
    assert out.n_events == 22
    assert out.case_attr("channel").tolist() == ["web", "phone"]
    assert "pay compensation" in out.activities
    assert log.filter_cases(log.case_lengths == 13).activities == tuple(
        sorted(set(log.trace(case_id=5).activities))
    )
    for bad in (
        np.ones(3, bool),
        np.ones(log.n_cases),
        [1, 0, 1, 0, 1, 0],
        np.ones((log.n_cases, 1), bool),
    ):
        with pytest.raises(ia.SchemaError, match="boolean mask with one entry per case"):
            log.filter_cases(bad)
    with pytest.raises(ia.SchemaError, match="one entry per event"):
        log.filter_events(np.ones(log.n_cases, bool))


def test_take_cases_head_and_reindex(toy: ia.EventLog) -> None:
    assert toy.take_cases([5, 0]).case_ids.tolist() == [0, 5]
    assert toy.take_cases([-1]).to_traces() == [("a", "e", "d")]
    assert toy.take_cases([]).n_cases == 0
    assert toy.take_cases(np.arange(6)) == toy
    assert toy.head(2).case_ids.tolist() == [0, 1]
    assert toy.head().n_cases == 5
    assert toy.head(0).n_cases == 0
    assert toy.head(100) == toy
    boot = toy.take_cases([5, 5, 0], reindex=True)
    assert boot.case_ids.tolist() == [0, 1, 2]
    assert boot.to_traces() == [("a", "e", "d"), ("a", "e", "d"), ("a", "b", "c", "d")]
    with pytest.raises(ia.SchemaError, match="reindex=True"):
        toy.take_cases([1, 1])
    with pytest.raises(IndexError):
        toy.take_cases([6])
    with pytest.raises(IndexError):
        toy.take_cases([-7])
    with pytest.raises(ia.SchemaError, match="filter_cases"):
        toy.take_cases(np.ones(6, bool))


def test_sample_is_seeded_and_case_level(toy: ia.EventLog) -> None:
    a, b = toy.sample(3, seed=42), toy.sample(3, seed=42)
    assert a == b
    assert a.n_cases == 3
    assert set(a.case_ids.tolist()) <= set(toy.case_ids.tolist())
    assert toy.sample(frac=0.5, seed=0).n_cases == 3
    assert toy.sample(frac=1.0, seed=0) == toy
    assert toy.sample(0, seed=0).n_cases == 0
    assert len({tuple(toy.sample(3, seed=s).case_ids.tolist()) for s in range(20)}) > 1
    rng = np.random.default_rng(5)
    first, second = toy.sample(3, seed=rng), toy.sample(3, seed=rng)  # a generator advances
    assert first.n_cases == second.n_cases == 3
    boot = toy.sample(50, seed=1, replace=True)
    assert boot.n_cases == 50
    assert boot.case_ids.tolist() == list(range(50))
    assert set(boot.to_traces()) <= set(toy.to_traces())
    assert toy.sample(frac=2.0, seed=1, replace=True).n_cases == 12
    for kwargs in ({}, {"n": 2, "frac": 0.5}):
        with pytest.raises(ValueError, match="exactly one"):
            toy.sample(kwargs.get("n"), frac=kwargs.get("frac"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="replace=True"):
        toy.sample(7)
    with pytest.raises(ValueError, match="between 0 and 1"):
        toy.sample(frac=1.5)


def test_split_by(log: ia.EventLog) -> None:
    by_tier = log.split_by("tier")
    assert list(by_tier) == ["gold", "standard"]
    assert {k: v.n_cases for k, v in by_tier.items()} == {"gold": 2, "standard": 4}
    assert sum(v.n_events for v in by_tier.values()) == log.n_events
    by_resource = log.split_by("resource")
    assert sum(v.n_events for v in by_resource.values()) == log.n_events
    assert by_resource["Hana"].activities == ("decide", "reinitiate request")
    by_activity = log.split_by("activity")
    assert by_activity["decide"].n_events == 9
    by_case = log.split_by("case_id")
    assert list(by_case) == [1, 2, 3, 4, 5, 6]
    assert all(v.n_cases == 1 for v in by_case.values())
    assert ia.concat(by_tier.values()) == log  # splitting and concatenating is lossless
    with_missing = ia.EventLog.from_traces(["a", "b", "c"], case_attributes={"g": ["x", None, "x"]})
    parts = with_missing.split_by("g")
    assert list(parts) == ["x", None]
    assert parts[None].to_traces() == [("b",)]
    with pytest.raises(ia.ColumnNotFoundError):
        log.split_by("nope")


# ---------------------------------------------------------------------- column edits


def test_with_column_and_drop_columns(log: ia.EventLog) -> None:
    out = log.with_column("double", log["cost"] * 2)
    assert out.columns == (*log.columns, "double")
    assert "double" not in log
    assert out["double"].sum() == 2 * log["cost"].sum()
    assert out.with_column("double", np.zeros(log.n_events))["double"].sum() == 0
    values = np.arange(log.n_events)
    kept = log.with_column("i", values)
    values[0] = 999
    assert kept["i"][0] == 0  # detached from the caller's array
    with pytest.raises(ia.SchemaError, match="42 events"):
        log.with_column("x", [1, 2])
    with pytest.raises(ia.SchemaError, match="already a case attribute"):
        log.with_column("tier", values)
    dropped = out.drop_columns("double", "cost", "tier")
    assert dropped.columns == ("case_id", "activity", "timestamp", "resource")
    assert dropped.case_columns == ("channel",)
    no_resource = log.drop_columns("resource")
    assert no_resource.roles.resource is None
    assert not no_resource.has_resources
    order_only = log.drop_columns("timestamp")
    assert not order_only.has_timestamps
    assert order_only.to_traces() == log.to_traces()
    for name in ("case_id", "activity"):
        with pytest.raises(ia.SchemaError, match="cannot drop"):
            log.drop_columns(name)
    with pytest.raises(ia.ColumnNotFoundError, match="cannot drop 'zz'"):
        log.drop_columns("zz")


def test_with_column_on_role_columns_rebuilds(toy: ia.EventLog) -> None:
    relabeled = toy.with_column("activity", np.char.upper(toy.labels))
    assert relabeled.activities == ("A", "B", "C", "D", "E")
    assert relabeled.to_traces()[0] == ("A", "B", "C", "D")
    timed = ia.EventLog.from_traces(["abc"], start="2024-01-01")
    reversed_time = timed.with_column("timestamp", timed.timestamps[::-1])
    assert reversed_time.to_traces() == [("c", "b", "a")]  # re-sorted by the new timestamps
    regrouped = toy.with_column("case_id", toy.case_index // 2)
    assert regrouped.n_cases == 3
    assert regrouped.n_events == toy.n_events
    rich = ia.datasets.request_handling()
    later = rich.with_column("timestamp", rich.timestamps + np.timedelta64(1, "h"))
    assert later.case_columns == rich.case_columns  # case attributes survive a rebuild
    assert later.case_durations().tolist() == rich.case_durations().tolist()
    merged = rich.with_column("case_id", rich.case_index % 2)
    assert merged.n_cases == 2
    assert merged.case_columns == ()
    assert "tier" in merged.columns


def test_with_roles(log: ia.EventLog) -> None:
    by_resource = log.with_roles(activity="resource", resource=None)
    assert by_resource.activities == tuple(sorted(set(log.resources.tolist())))
    assert by_resource.roles.resource is None
    assert "activity" in by_resource.columns  # the old activity column stays as data
    assert by_resource["activity"].tolist() == log.labels.tolist()
    assert by_resource.case_columns == log.case_columns
    assert log.with_roles() is log
    assert log.with_roles(timestamp=None).to_traces() == log.to_traces()
    per_resource = log.with_roles(case="resource", resource=None)
    assert per_resource.n_cases == len(set(log.resources.tolist()))
    assert per_resource.n_events == log.n_events
    assert per_resource.case_columns == ()
    assert "tier" in per_resource.columns  # case attributes became event columns
    assert (
        per_resource.with_roles(case="case_id", resource="resource").lift_to_case("channel", "tier")
        == log
    )
    epoch = ia.EventLog.from_columns(
        {"case_id": [1, 1], "activity": ["a", "b"], "sec": [20, 10]}, timestamp=None
    )
    assert epoch.with_roles(timestamp="sec", unit="s").to_traces() == [("b", "a")]
    with pytest.raises(ia.ColumnNotFoundError, match="activity='zz' is not a column"):
        log.with_roles(activity="zz")
    with pytest.raises(ia.SchemaError, match="broadcast_to_events"):
        log.with_roles(activity="tier")
    with pytest.raises(ia.SchemaError, match="two roles"):
        log.with_roles(activity="resource")


def test_map_activities(toy: ia.EventLog) -> None:
    merged = toy.map_activities({"b": "x", "c": "x"})
    assert merged.activities == ("a", "d", "e", "x")
    assert merged.to_variants() == {("a", "x", "x", "d"): 5, ("a", "e", "d"): 1}
    assert toy.map_activities(str.upper).activities == ("A", "B", "C", "D", "E")
    assert toy.map_activities({}) == toy
    assert toy.map_activities({"a": 1}).activities == ("1", "b", "c", "d", "e")
    assert toy.map_activities({"zz": "y"}) == toy  # unknown keys are ignored
    assert toy.map_activities(lambda a: "same").to_variants() == {
        ("same",) * 4: 5,
        ("same",) * 3: 1,
    }
    assert toy.activities == ("a", "b", "c", "d", "e")
    with pytest.raises(ia.SchemaError, match="missing value"):
        toy.map_activities({"a": None})
    with pytest.raises(TypeError):
        toy.map_activities("abc")  # type: ignore[arg-type]


def test_lift_and_broadcast_are_inverse(log: ia.EventLog) -> None:
    flat = log.broadcast_to_events()
    assert flat.case_columns == ()
    assert flat.columns == (*log.columns, "channel", "tier")
    assert flat["tier"].tolist() == log.case_attr("tier")[log.case_index].tolist()
    assert flat.lift_to_case("channel", "tier") == log
    assert log.broadcast_to_events("tier").case_columns == ("channel",)
    with pytest.raises(
        ia.SchemaError, match=r"'cost' is not constant inside each case \(for example in case 1\)"
    ):
        log.lift_to_case("cost")
    with pytest.raises(ia.SchemaError, match="plays the 'resource' role"):
        log.lift_to_case("resource")
    with pytest.raises(ia.SchemaError, match="plays the 'timestamp' role"):
        log.lift_to_case("timestamp")
    with pytest.raises(ia.ColumnNotFoundError):
        log.lift_to_case("zz")
    with pytest.raises(ia.ColumnNotFoundError):
        log.broadcast_to_events("zz")
    objects = ia.EventLog.from_columns(
        {"case_id": [1, 1, 2], "activity": list("abc"), "o": [("x",), ("x",), None]}
    )
    assert objects.lift_to_case("o").case_attr("o").tolist() == [("x",), None]


def test_with_case_attr(toy: ia.EventLog) -> None:
    out = toy.with_case_attr("long", toy.case_lengths > 3)
    assert out.case_attr("long").tolist() == [True] * 5 + [False]
    assert toy.case_columns == ()
    mapped = toy.with_case_attr("arm", {0: "A", 5: "B"})
    assert mapped.case_attr("arm").tolist() == ["A", None, None, None, None, "B"]
    assert out.with_case_attr("long", [0] * 6).case_attr("long").tolist() == [0] * 6
    with pytest.raises(ia.SchemaError, match="6 cases"):
        toy.with_case_attr("x", [1])
    with pytest.raises(ia.SchemaError, match="already an event column"):
        toy.with_case_attr("activity", [1] * 6)


# ---------------------------------------------------------------------- concat


def test_concat_without_keys_needs_distinct_ids(toy: ia.EventLog) -> None:
    first, rest = toy.head(2), toy.filter_cases(toy.case_ids >= 2)
    assert ia.concat([rest, first]) == toy
    assert ia.EventLog.concat([first, rest]) == toy
    assert ia.concat([toy]) == toy
    assert ia.concat([toy, ia.EventLog.from_traces([])]) == toy
    with pytest.raises(ia.SchemaError, match=r"case id 0 occurs in more than one log.*keys="):
        ia.concat([toy, toy])
    with pytest.raises(ValueError, match="at least one log"):
        ia.concat([])
    with pytest.raises(TypeError, match="EventLog objects"):
        ia.concat([toy, "x"])  # type: ignore[list-item]


def test_concat_with_keys_resolves_collisions(toy: ia.EventLog) -> None:
    both = ia.concat([toy, toy.head(2)], keys=["A", "B"])
    assert both.n_cases == 8
    assert both.case_ids.tolist() == ["A/0", "A/1", "A/2", "A/3", "A/4", "A/5", "B/0", "B/1"]
    assert both.case_attr("source").tolist() == ["A"] * 6 + ["B"] * 2
    assert both.split_by("source")["B"].to_traces() == toy.head(2).to_traces()
    named = ia.concat([toy, toy], keys=[1, 2], key_name="arm")
    assert named.case_attr("arm").tolist() == [1] * 6 + [2] * 6
    for keys in (["A"], ["A", "A"]):
        with pytest.raises(ia.SchemaError, match="one distinct label per log"):
            ia.concat([toy, toy], keys=keys)
    with pytest.raises(ia.SchemaError, match="clashes"):
        ia.concat([toy, toy], keys=["A", "B"], key_name="activity")


def test_concat_unites_vocabularies_columns_and_attributes() -> None:
    a = ia.EventLog.from_columns(
        {
            "case_id": [1, 1],
            "activity": ["x", "z"],
            "n": [1, 2],
            "only_a": ["p", "q"],
            "g": ["u", "u"],
        },
        case_attributes=["g"],
    )
    b = ia.EventLog.from_columns(
        {
            "case_id": [2],
            "activity": ["y"],
            "n": [0.5],
            "when": np.array(["2024-01-01"], dtype="datetime64[ns]"),
        }
    )
    out = ia.concat([a, b])
    assert out.activities == ("x", "y", "z")
    assert out.to_traces() == [("x", "z"), ("y",)]
    assert out["n"].tolist() == [1.0, 2.0, 0.5]
    assert out["only_a"].tolist() == ["p", "q", None]
    assert np.isnat(out["when"][:2]).all()
    assert out.case_attr("g").tolist() == ["u", None]
    ints = ia.concat(
        [
            a.drop_columns("only_a", "g"),
            ia.EventLog.from_columns({"case_id": [3], "activity": ["x"]}),
        ]
    )
    assert np.isnan(ints["n"][2])
    mixed = ia.concat(
        [
            ia.EventLog.from_traces(["a"], case_ids=["s"]),
            ia.EventLog.from_traces(["b"], case_ids=[7]),
        ]
    )
    assert mixed.case_ids.tolist() == ["7", "s"]
    with pytest.raises(ia.SchemaError, match="different roles"):
        ia.concat([a, ia.EventLog.from_traces(["a"], case="other")])
    with pytest.raises(
        ia.SchemaError, match="event columns in some logs and case attributes in others"
    ):
        ia.concat([a, b.with_column("g", ["v"])])


def test_concat_keeps_timestamps_sorted_per_case() -> None:
    a = ia.EventLog.from_traces(["ab"], case_ids=["k2"], start="2024-01-05")
    b = ia.EventLog.from_traces(["cd"], case_ids=["k1"], start="2024-01-01")
    out = ia.concat([a, b])
    assert out.case_ids.tolist() == ["k1", "k2"]
    assert out.to_traces() == [("c", "d"), ("a", "b")]
    assert out == ia.EventLog.from_columns(out.to_columns())


def test_pipe(toy: ia.EventLog) -> None:
    assert toy.pipe(lambda lg, k, *, scale=1: lg.n_cases * k * scale, 2, scale=10) == 120
    assert toy.pipe(ia.DFG.from_log).n_edges == 8


# ---------------------------------------------------------------------- views


def test_trace_views(log: ia.EventLog) -> None:
    trace = log.trace(0)
    assert (trace.index, trace.case_id, len(trace)) == (0, 1, 5)
    assert isinstance(trace.case_id, int)
    assert trace.activities[0] == trace[0] == "register request"
    assert trace[-1] == "pay compensation"
    assert list(trace) == list(trace.activities)
    assert trace.activity_codes.tolist() == [log.code_of(a) for a in trace.activities]
    assert trace.timestamps[0] == np.datetime64("2024-03-04T09:02")
    assert trace.duration == (
        np.datetime64("2024-03-05T14:05") - np.datetime64("2024-03-04T09:02")
    ) / np.timedelta64(1, "s")
    assert trace["cost"].tolist() == [50, 200, 100, 200, 150]
    assert trace["resource"][1] == "Jun"
    assert trace.attrs == {"channel": "web", "tier": "standard"}
    assert trace.attr("tier") == "standard"
    events = list(trace.events())
    assert len(events) == 5
    assert events[0] == {
        "case_id": 1,
        "activity": "register request",
        "timestamp": dt.datetime(2024, 3, 4, 9, 2),
        "resource": "Mina",
        "cost": 50,
    }
    assert repr(trace).startswith("Trace(case_id=1, ⟨register request, examine casually")
    assert "+1⟩" in repr(log.trace(case_id=5))
    assert trace == log.trace(case_id=1)
    assert trace != log.trace(1)
    assert [t.case_id for t in log] == [1, 2, 3, 4, 5, 6]
    assert log.trace(-1).case_id == 6


def test_trace_lookup(log: ia.EventLog) -> None:
    by_name = ia.EventLog.from_traces(["a", "b"], case_ids=["x", "y"])
    assert by_name.trace(case_id="y").activities == ("b",)
    numeric = ia.EventLog.from_traces(["a", "b"], case_ids=[10, 20])
    assert numeric.trace(1).case_id == 20  # a positional int is always a position
    assert numeric.trace(case_id=10).index == 0
    assert ia.EventLog.from_traces(["a"], case_ids=["7"]).trace(case_id=7).case_id == "7"
    for bad in (lambda: log.trace(99), lambda: log.trace(-7)):
        with pytest.raises(IndexError):
            bad()
    for missing in (99, "x"):
        with pytest.raises(KeyError, match="no case with id"):
            log.trace(case_id=missing)
    with pytest.raises(TypeError, match=r"log.trace\(case_id='x'\)"):
        by_name.trace("x")  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        log.trace()  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        log.trace(0, case_id=1)  # type: ignore[call-overload]


def test_variants(toy: ia.EventLog) -> None:
    table = toy.variants()
    assert isinstance(table, ia.Table)
    assert table.columns == ("variant", "cases", "share")
    assert table["variant"].tolist() == [
        ("a", "b", "c", "d"),
        ("a", "c", "b", "d"),
        ("a", "e", "d"),
    ]
    assert table["cases"].tolist() == [3, 2, 1]
    assert table["share"].tolist() == pytest.approx([0.5, 1 / 3, 1 / 6])
    assert toy.variant_index.tolist() == [0, 0, 0, 1, 1, 2]
    assert toy.to_variants() == dict(zip(table["variant"].tolist(), [3, 2, 1], strict=True))
    ties = ia.EventLog.from_text("cb, ab, b, abc, a")  # equal counts: lexicographic order
    assert list(ties.to_variants()) == [("a",), ("a", "b"), ("a", "b", "c"), ("b",), ("c", "b")]
    prefix = ia.EventLog.from_text("ab*2, a*2, abb*2, ba")
    assert list(prefix.to_variants()) == [("a",), ("a", "b"), ("a", "b", "b"), ("b", "a")]


def test_variant_grouping_matches_a_python_reference() -> None:
    rng = np.random.default_rng(11)
    traces = [tuple(rng.choice(list("abc"), size=rng.integers(1, 6)).tolist()) for _ in range(3000)]
    log = ia.EventLog.from_traces(traces)
    counts: dict[tuple[str, ...], int] = {}
    for trace in traces:
        counts[trace] = counts.get(trace, 0) + 1
    expected = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    assert log.to_variants() == expected
    assert list(log.to_variants()) == list(expected)
    variants = log.variants()["variant"].tolist()
    assert [variants[i] for i in log.variant_index.tolist()] == traces


def test_variant_grouping_survives_hash_collisions(monkeypatch: pytest.MonkeyPatch) -> None:
    import intarsia.core.log as log_module

    text = "abc*3, acb*2, bca, ab*2, ba, c"
    expected = ia.EventLog.from_text(text).to_variants()

    def colliding(codes, positions, starts, n_codes):  # type: ignore[no-untyped-def]
        zeros = np.zeros(starts.shape[0], dtype=np.uint64)
        return zeros, zeros  # every trace of the same length collides

    monkeypatch.setattr(log_module, "_sequence_hashes", colliding)
    collided = ia.EventLog.from_text(text)
    assert collided.to_variants() == expected
    assert list(collided.to_variants()) == list(expected)
    variants = collided.variants()["variant"].tolist()
    assert [variants[i] for i in collided.variant_index.tolist()] == collided.to_traces()


def test_exports_roundtrip(log: ia.EventLog) -> None:
    columns = log.to_columns()
    assert list(columns) == list(log.columns)
    assert columns["case_id"].shape == (log.n_events,)
    full = log.to_columns(case_attributes=True)
    assert list(full) == [*log.columns, "channel", "tier"]
    roles = log.roles.as_dict()
    assert ia.EventLog.from_columns(full, **roles, case_attributes=log.case_columns) == log  # type: ignore[arg-type]
    assert ia.EventLog.from_columns(columns, **roles) == log.drop_columns("channel", "tier")  # type: ignore[arg-type]
    records = log.to_records(case_attributes=True)
    assert len(records) == 42
    assert records[0]["tier"] == "standard"
    assert isinstance(records[0]["cost"], int)
    assert ia.EventLog.from_records(records, case_attributes=["channel", "tier"]) == log
    assert log.to_records() == records  # case attributes are in, as in to_pandas()
    assert "tier" not in log.to_records(case_attributes=False)[0]
    assert (
        ia.EventLog.from_traces(log.to_traces(), case_ids=log.case_ids).to_traces()
        == log.to_traces()
    )


def test_dataframe_exports_delegate_to_interop(toy: ia.EventLog) -> None:
    import importlib.util

    if importlib.util.find_spec("intarsia.interop") is not None:
        pytest.skip("intarsia.interop exists; its own tests cover the conversions")
    for method in (toy.to_pandas, toy.to_polars, toy.to_arrow):
        with pytest.raises(
            ia.FeatureNotAvailableError,
            match=rf"EventLog.{method.__name__}\(\) needs intarsia.interop",
        ):
            method()


# ---------------------------------------------------------------------- identity


def test_equals_is_value_based(log: ia.EventLog, toy: ia.EventLog) -> None:
    again = ia.datasets.request_handling()
    assert log == again
    assert log.equals(again)
    assert hash(log) == hash(again)
    assert log is not again
    assert len({log, again}) == 1
    assert log != toy
    assert not log.equals("log")
    assert (log == "log") is False
    assert log != log.head(5)
    assert log != log.with_column("cost", log["cost"] + 1)
    assert log != log.with_column("cost", log["cost"].astype(float))  # dtype kind matters
    assert log != log.with_case_attr("tier", ["x"] * 6)
    assert log != log.drop_columns("tier")
    assert log != log.with_roles(resource=None)
    assert log != log.map_activities({"decide": "Decide"})
    assert toy != ia.EventLog.from_traces(toy.to_traces(), case_ids=[str(i) for i in range(6)])
    assert ia.EventLog.from_text("ab") != ia.EventLog.from_text("ab", start="2024-01-01")
    nan_a = ia.EventLog.from_columns({"case_id": [1], "activity": ["a"], "x": [np.nan]})
    nan_b = ia.EventLog.from_columns({"case_id": [1], "activity": ["a"], "x": [np.nan]})
    assert nan_a == nan_b
    assert nan_a.fingerprint() == nan_b.fingerprint()


def test_fingerprint_is_stable_and_sensitive(log: ia.EventLog, toy: ia.EventLog) -> None:
    assert len(toy.fingerprint()) == 32
    assert toy.fingerprint() == ia.EventLog.from_text("abcd*3, acbd*2, aed").fingerprint()
    assert int(toy.fingerprint(), 16) >= 0
    variations = [
        log,
        log.head(5),
        log.with_column("cost", log["cost"] + 1),
        log.with_column("cost", log["cost"].astype(float)),
        log.with_case_attr("tier", ["x"] * 6),
        log.drop_columns("tier"),
        log.with_roles(resource=None),
        log.map_activities({"decide": "Decide"}),
        log.with_column("extra", log["cost"]),
        toy,
    ]
    assert len({v.fingerprint() for v in variations}) == len(variations)
    wide = ia.EventLog.from_columns(
        {"case_id": np.array(["a"], dtype="<U50"), "activity": np.array(["x"], dtype="<U9")}
    )
    narrow = ia.EventLog.from_columns({"case_id": ["a"], "activity": ["x"]})
    assert wide == narrow  # string storage width is irrelevant
    assert wide.fingerprint() == narrow.fingerprint()
    zero = ia.EventLog.from_columns({"case_id": [1], "activity": ["a"], "x": [0.0]})
    assert zero.fingerprint() == zero.with_column("x", [-0.0]).fingerprint()


def test_fingerprint_is_stable_across_processes(toy: ia.EventLog) -> None:
    import subprocess
    import sys

    code = (
        "import intarsia as ia; print(ia.EventLog.from_text('abcd*3, acbd*2, aed').fingerprint())"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, encoding="locale", check=True
    )
    assert out.stdout.strip() == toy.fingerprint()


def test_pickle_and_copy(log: ia.EventLog) -> None:
    log.variants()  # fill the cache: it must not travel
    clone = pickle.loads(pickle.dumps(log))
    assert_log_equal(clone, log)
    assert clone.fingerprint() == log.fingerprint()
    assert clone._cache.keys() <= {"fingerprint"}
    for arr in (
        clone.case_ids,
        clone.offsets,
        clone.activity_codes,
        clone["cost"],
        clone.case_attr("tier"),
    ):
        assert not arr.flags.writeable
    assert copy.deepcopy(log) == log
    assert copy.copy(log) == log


# ---------------------------------------------------------------------- display


def test_repr(log: ia.EventLog) -> None:
    assert repr(log) == "EventLog(6 cases · 42 events · 8 activities · 2024-03-04 → 2024-03-14)"
    assert repr(ia.EventLog.from_text("a")) == "EventLog(1 case · 1 event · 1 activity)"
    assert (
        repr(ia.EventLog.from_text("a", start="2024-05-05"))
        == "EventLog(1 case · 1 event · 1 activity · 2024-05-05)"
    )
    big = ia.EventLog.from_columns(
        {"case_id": np.arange(15203) % 1234, "activity": np.arange(15203) % 12}
    )
    assert repr(big) == "EventLog(1,234 cases · 15,203 events · 12 activities)"


def test_describe_and_html(log: ia.EventLog) -> None:
    summary = dict(
        zip(log.describe()["metric"].tolist(), log.describe()["value"].tolist(), strict=True)
    )
    assert summary["cases"] == 6
    assert summary["events"] == 42
    assert summary["activities"] == 8
    assert summary["variants"] == 5
    assert summary["events per case"] == "min 5 · median 5 · mean 7 · max 13"
    assert summary["first event"] == "2024-03-04 09:02:00"
    assert summary["resources"] == 7
    assert summary["median case duration"].endswith(("h", "m", "d"))
    assert "median case duration" not in ia.EventLog.from_text("ab").describe()["metric"].tolist()
    html = log._repr_html_()
    assert "6 cases" in html
    assert "<code>case_id</code>" in html
    assert "top variants" in html
    assert "<code>cost</code>" in html
    assert "<code>tier</code>" in html
    risky = ia.EventLog.from_traces([["<script>"]], case="<c>")
    assert "<script>" not in risky._repr_html_()
    assert "&lt;script&gt;" in risky._repr_html_()


def test_hangul_labels_render_aligned() -> None:
    from intarsia.core import display_width

    log = ia.EventLog.from_text("주문접수 결제 배송완료*3, 주문접수 취소, a b")
    assert log.activities == ("a", "b", "결제", "배송완료", "주문접수", "취소")
    assert repr(log.trace(0)) == "Trace(case_id=0, ⟨주문접수, 결제, 배송완료⟩)"

    def widths(table: ia.Table) -> set[int]:
        """Terminal widths of the lines; one value when the last column is right-aligned."""
        return {display_width(line) for line in repr(table).splitlines()[:-1]}

    dfg = ia.DFG.from_log(log)
    for table in (log.variants(), dfg.to_table(), dfg.node_table()):
        assert table[table.columns[-1]].dtype.kind in "iuf"
        assert len(widths(table)) == 1, repr(table)
    # and the second column starts at the same cell on every line
    lines = repr(dfg.to_table()).splitlines()[1:-1]
    targets = dfg.to_table()["target"].tolist()
    assert (
        len(
            {
                display_width(line[: line.index("  " + t) + 2])
                for line, t in zip(lines, targets, strict=True)
            }
        )
        == 1
    )


# ---------------------------------------------------------------------- batch 2 additions


def test_records_hold_plain_datetimes_unless_raw() -> None:
    import datetime as dt

    log = ia.EventLog.from_records(
        [
            {
                "case_id": "c1",
                "activity": "a",
                "timestamp": "2024-03-04T09:02:00.123456789",
                "began": "2024-03-04T09:00",
            },
            {"case_id": "c1", "activity": "b", "timestamp": "2024-03-04T10:00", "began": None},
        ],
        start_timestamp="began",
    )
    first, second = log.to_records()
    assert first["timestamp"] == dt.datetime(2024, 3, 4, 9, 2, 0, 123456)  # microseconds
    assert type(first["timestamp"]) is dt.datetime
    assert first["timestamp"].tzinfo is None
    assert first["began"] == dt.datetime(2024, 3, 4, 9, 0)
    assert second["began"] is None  # a missing timestamp
    raw = log.to_records(raw=True)
    assert raw[0]["timestamp"] == np.datetime64("2024-03-04T09:02:00.123456789")
    assert isinstance(raw[0]["timestamp"], np.datetime64)
    assert np.isnat(raw[1]["began"])
    assert ia.EventLog.from_records(raw, start_timestamp="began") == log
    rebuilt = ia.EventLog.from_records(log.to_records(), start_timestamp="began")
    assert rebuilt.to_traces() == log.to_traces()
    assert rebuilt.timestamps[1] == log.timestamps[1]
    assert ia.EventLog.from_traces([]).to_records() == []
    assert "datetime" in (ia.EventLog.to_records.__doc__ or "")


def test_records_and_pandas_agree_on_the_columns() -> None:
    pytest.importorskip("pandas")
    log = ia.datasets.request_handling()
    frame = log.to_pandas()
    records = log.to_records()
    assert list(records[0]) == list(frame.columns)
    assert len(records) == len(frame)
    assert records[5]["timestamp"] == frame["timestamp"].iloc[5].to_pydatetime()
    without = log.to_records(case_attributes=False)
    assert list(without[0]) == list(log.to_pandas(case_attributes=False).columns)


@pytest.mark.parametrize(
    ("traces", "text"),
    [
        (
            [["a", "b", "c", "d"]] * 3 + [["a", "c", "b", "d"]] * 2 + [["a", "e", "d"]],
            "abcd*3, acbd*2, aed",
        ),
        ([["접수", "심사", "지급"]] * 2 + [["접수", "반려"]], "접수 심사 지급 *2, 접수 반려"),
        ([["reg"], ["reg", "check"], ["reg"]], "reg *2, reg check"),
        ([["a"]], "a"),
        ([["가", "나"]], "가나"),
        ([["a", "*"], ["a", "^", "3"]], "a**1, a^3*1"),
        ([["x", "*2"]], "x *2 *1"),
        ([["1", "2"], ["1", "2"]], "12*2"),
        ([], ""),
    ],
)
def test_to_text_is_the_inverse_of_from_text(traces: list[list[str]], text: str) -> None:
    log = ia.EventLog.from_traces(traces)
    assert log.to_text() == text
    back = ia.EventLog.from_text(text)
    assert back.to_variants() == log.to_variants()
    assert sorted(back.to_traces()) == sorted(log.to_traces())
    assert back.to_text() == text


def test_to_text_with_forced_words() -> None:
    log = ia.EventLog.from_traces([["reg"], ["pay"], ["reg"]])
    # words would be read back as one activity per character: the arrow form is chosen
    assert log.to_text() == "reg > *2, pay >"
    assert ia.EventLog.from_text(log.to_text()).to_variants() == log.to_variants()
    text = log.to_text(sep=" ")
    assert text == "reg *2, pay"
    assert ia.EventLog.from_text(text, sep=" ").to_variants() == log.to_variants()
    assert ia.EventLog.from_text("ab*2, c").to_text(sep=" ") == "a b *2, c"
    assert ia.EventLog.from_text("ab*2, c").to_text(sep=">") == "a > b *2, c >"
    with pytest.raises(ia.SchemaError, match="sep=None, sep=' ' or sep='>'"):
        log.to_text(sep="-")
    with pytest.raises(ia.SchemaError, match="With sep=' ' a label must not"):
        ia.EventLog.from_traces([["a b", "c"]]).to_text(sep=" ")


@pytest.mark.parametrize(
    ("traces", "text"),
    [
        (
            [["register request", "decide"]] * 2 + [["register request"]],
            "register request > decide *2, register request >",
        ),
        ([["check ticket"]], "check ticket >"),
        ([["a  b", "c"], ["x"]], "a  b > c, x >"),
        ([["tab\there", "x"]], "tab\there > x"),
        ([["a>b", "c d"]], "a>b > c d"),
        ([["a ->", "c d"]], "a -> > c d"),
        ([["a*2", "b c"]], "a*2 > b c *1"),
        ([["a ^3", "b"]], "a ^3 > b *1"),
        ([["접수 완료", "심사"], ["접수 완료", "심사"]], "접수 완료 > 심사 *2"),
    ],
)
def test_to_text_writes_ordinary_labels_with_arrows(traces: list[list[str]], text: str) -> None:
    log = ia.EventLog.from_traces(traces)
    assert log.to_text() == text
    back = ia.EventLog.from_text(text)
    assert back.to_variants() == log.to_variants()
    assert back.to_text() == text
    assert ia.EventLog.from_text(log.to_text(sep=">")).to_variants() == log.to_variants()


def test_the_built_in_examples_round_trip_through_text() -> None:
    for name in ("simple", "request_handling", "order_to_cash"):
        log = getattr(ia.datasets, name)()
        text = log.to_text()
        assert ia.EventLog.from_text(text).to_variants() == log.to_variants(), name
    assert " > " in ia.datasets.request_handling().to_text()
    assert " > " not in ia.datasets.simple().to_text()


def test_from_text_reads_the_arrow_form() -> None:
    read = ia.EventLog.from_text
    assert read("register request > decide *3; decide >").to_variants() == {
        ("register request", "decide"): 3,
        ("decide",): 1,
    }
    assert read("a > b\nc >").to_variants() == {("a", "b"): 1, ("c",): 1}
    assert read("a > b, c d").to_variants() == {("a", "b"): 1, ("c d",): 1}  # one form for all
    assert read("a>b c").to_variants() == {("a>b", "c"): 1}  # no arrow standing alone: words
    assert read("a > b", sep=" ").to_variants() == {("a", ">", "b"): 1}  # forced words
    assert read("a>b>c d", sep=">").to_variants() == {("a", "b", "c d"): 1}
    assert read("> a > > b >").to_variants() == {("a", "b"): 1}  # empty parts are ignored


@pytest.mark.parametrize(
    "label", ["a,b", "a;b", "line\nbreak", " ", " lead", "trail ", "a > b", ">", "", "x >"]
)
def test_to_text_refuses_labels_the_notation_cannot_hold(label: str) -> None:
    log = ia.EventLog.from_traces([["a b", label]])
    with pytest.raises(
        ia.SchemaError, match=r"to_text\(\) cannot write 1 activity in the notation"
    ) as caught:
        log.to_text()
    assert repr(label) in str(caught.value)
    assert "to_variants()" in str(caught.value)


def test_to_text_lists_a_few_bad_labels() -> None:
    log = ia.EventLog.from_traces([[f"step, {i}" for i in range(8)]])
    with pytest.raises(ia.SchemaError, match=r"8 activities .*'step, 4' \.\.\."):
        log.to_text()


def test_variant_codes_follow_the_variants_table() -> None:
    log = ia.datasets.request_handling()
    codes = log.variant_codes
    assert len(codes) == log.variants().n_rows
    for row, variant in zip(codes, log.variants()["variant"], strict=True):
        assert row.dtype == np.int32
        assert not row.flags.writeable
        assert tuple(log.activities[c] for c in row) == variant
    assert log.variant_codes is codes  # cached
    assert ia.EventLog.from_traces([]).variant_codes == ()
    first_case_of = {int(v): i for i, v in reversed(list(enumerate(log.variant_index)))}
    for k, row in enumerate(codes):
        assert row.tolist() == log.trace(first_case_of[k]).activity_codes.tolist()


def test_log_plot_is_a_shortcut_for_the_process_map(monkeypatch: pytest.MonkeyPatch) -> None:
    import intarsia.core.log as log_module

    seen: list[tuple[str, str, str]] = []

    def fake(module: str, name: str, *, purpose: str) -> object:
        seen.append((module, name, purpose))
        return lambda log, **options: ("drawn", log, options)

    monkeypatch.setattr(log_module, "resolve_feature", fake)
    log = ia.EventLog.from_text("ab")
    assert log.plot(metric="frequency") == ("drawn", log, {"metric": "frequency"})
    assert seen == [("intarsia.plot", "process_map", "EventLog.plot()")]


def test_trace_events_and_records_give_the_same_values() -> None:
    log = ia.EventLog.from_columns(
        {
            "case_id": [1, 1, 2],
            "activity": ["a", "b", "a"],
            "timestamp": ["2024-01-01T00:00:00.123456789", "2024-01-01T01:00:00", "2024-01-02"],
        }
    )
    records = log.to_records(case_attributes=False)
    by_trace = [event for trace in log for event in trace.events()]
    assert by_trace == records
    assert records[0]["timestamp"] == dt.datetime(2024, 1, 1, 0, 0, 0, 123456)  # microseconds
    assert records[2]["timestamp"] == dt.datetime(2024, 1, 2)

    raw = [event for trace in log for event in trace.events(raw=True)]
    exact = log.to_records(case_attributes=False, raw=True)
    assert [str(e["timestamp"]) for e in raw] == [str(e["timestamp"]) for e in exact]
    assert str(raw[0]["timestamp"]) == "2024-01-01T00:00:00.123456789"  # the exact form
    assert isinstance(raw[0]["timestamp"], np.datetime64)
    for method in (ia.EventLog.to_records, ia.Trace.events):
        assert "microseconds" in (method.__doc__ or "")
        assert "raw" in (method.__doc__ or "")


def test_traces_that_differ_below_a_microsecond_are_not_equal() -> None:
    def one(stamp: str) -> ia.Trace:
        return ia.EventLog.from_columns(
            {"case_id": [1], "activity": ["a"], "timestamp": [stamp]}
        ).trace(0)

    assert one("2024-01-01T00:00:00.123456789") == one("2024-01-01T00:00:00.123456789")
    assert one("2024-01-01T00:00:00.123456789") != one("2024-01-01T00:00:00.123456788")


def test_variants_names_the_column_for_what_is_counted() -> None:
    log = ia.EventLog.from_text("abc *2, ac")
    assert log.variants().columns == ("variant", "cases", "share")
    assert "count" not in ia.models.DFG.from_log(log).node_table().columns
    assert ia.models.DFG.from_log(log).node_table()["events"].tolist() == [3, 2, 3]


def test_docstrings_say_what_reviewers_missed() -> None:
    describe = ia.EventLog.describe.__doc__ or ""
    assert "intarsia.stats.summary" in describe
    assert "reading" in describe
    activities = ia.EventLog.activities.__doc__ or ""
    assert "alphabetical" in activities
    assert "first occur" in activities
    assert "activity_position" in activities
