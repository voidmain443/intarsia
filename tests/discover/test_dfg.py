"""dfg and process_map."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.discover import dfg, process_map
from intarsia.models import DFG
from intarsia.testing import strategies as ist

DURATIONS = {"mean_duration", "median_duration", "min_duration", "max_duration"}


# ---------------------------------------------------------------------- dfg


def test_dfg_is_from_log_as_a_piece() -> None:
    log = ia.datasets.simple("L1")
    assert dfg(log) == DFG.from_log(log)
    assert (log | dfg()) == DFG.from_log(log)
    assert repr(dfg(case_frequency=True)) == "dfg(case_frequency=True)"
    timed = ia.datasets.request_handling()
    assert dfg(timed) == DFG.from_log(timed)
    assert set(dfg(timed).edge_metrics) == DURATIONS
    assert set(dfg(timed, durations=False).edge_metrics) == set()
    assert dfg(timed, durations=False).edges == dfg(timed).edges
    assert set(dfg(log, durations=True).edge_metrics) == set()  # no timestamps, no durations


def test_case_frequency_counts_cases_not_occurrences() -> None:
    log = ia.EventLog.from_text("abab, ab, ac")
    graph = dfg(log, case_frequency=True)
    assert dict(graph.edges) == {("a", "b"): 3, ("a", "c"): 1, ("b", "a"): 1}
    assert dict(graph.edge_metrics["case_frequency"]) == {
        ("a", "b"): 2.0,
        ("a", "c"): 1.0,
        ("b", "a"): 1.0,
    }
    assert dict(graph.node_metrics["case_frequency"]) == {"a": 3.0, "b": 2.0, "c": 1.0}
    assert "case_frequency" in graph.to_table().columns
    assert "case_frequency" in graph.node_table().columns


@given(ist.event_logs())
def test_case_frequency_matches_a_naive_count(log: ia.EventLog) -> None:
    graph = dfg(log, case_frequency=True)
    traces = log.to_traces()
    edges = {(t[i], t[i + 1]) for t in traces for i in range(len(t) - 1)}
    expected = {e: sum(e in set(pairwise(t)) for t in traces) for e in edges}
    assert dict(graph.edge_metrics["case_frequency"]) == expected
    assert dict(graph.node_metrics["case_frequency"]) == {
        a: sum(a in t for t in traces) for a in log.activities
    }
    assert graph.edges == DFG.from_log(log).edges
    for edge, count in expected.items():
        assert count <= graph.edges[edge]


def test_time_on_an_arrow_is_the_wait_when_starts_are_known() -> None:
    records = [
        {"case": 1, "activity": "a", "start": "2024-01-01 09:00", "end": "2024-01-01 09:30"},
        {"case": 1, "activity": "b", "start": "2024-01-01 10:00", "end": "2024-01-01 12:00"},
        {"case": 1, "activity": "c", "start": "2024-01-01 11:00", "end": "2024-01-01 13:00"},
    ]
    roles = {"case": "case", "activity": "activity", "timestamp": "end"}
    timed = ia.EventLog.from_records(records, start_timestamp="start", **roles)
    graph = dfg(timed)
    assert graph.edge_metrics["mean_duration"]["a", "b"] == 1800.0  # 09:30 to 10:00
    assert graph.edge_metrics["mean_duration"]["b", "c"] == 0.0  # c began while b ran
    assert graph.node_metrics["mean_service_time"] == {"a": 1800.0, "b": 7200.0, "c": 7200.0}
    assert graph.meta["overlapping_pairs"] == 1
    bare = dfg(timed, durations=False)
    assert (set(bare.edge_metrics), set(bare.node_metrics)) == (set(), set())
    assert bare.edges == graph.edges
    with_cases = dfg(timed, durations=False, case_frequency=True)
    assert (set(with_cases.edge_metrics), set(with_cases.node_metrics)) == (
        {"case_frequency"},
        {"case_frequency"},
    )
    without_starts = [{k: v for k, v in record.items() if k != "start"} for record in records]
    ends_only = dfg(ia.EventLog.from_records(without_starts, **roles))
    assert ends_only.edge_metrics["mean_duration"]["a", "b"] == 9000.0  # 09:30 to 12:00
    assert "mean_service_time" not in ends_only.node_metrics


def test_empty_log_gives_an_empty_graph() -> None:
    empty = ia.EventLog.from_traces([])
    graph = dfg(empty, case_frequency=True)
    assert (graph.activities, dict(graph.edges), graph.n_cases) == ((), {}, 0)
    assert dict(graph.edge_metrics["case_frequency"]) == {}
    with pytest.raises(ia.PieceError, match="dfg"):
        dfg(DFG())  # type: ignore[call-overload]


def test_single_activity_and_hangul() -> None:
    assert dict(dfg(ia.EventLog.from_text("a")).edges) == {}
    assert dict(dfg(ia.EventLog.from_text("aaa")).edges) == {("a", "a"): 2}
    log = ia.EventLog.from_traces([["접수", "심사", "승인"], ["접수", "심사", "반려"]])
    graph = dfg(log, case_frequency=True)
    assert graph.edges["접수", "심사"] == 2
    assert graph.node_metrics["case_frequency"]["반려"] == 1.0


# ---------------------------------------------------------------------- process_map


def reachable(starts: set[str], edges: set[tuple[str, str]]) -> set[str]:
    seen = set(starts)
    stack = list(starts)
    while stack:
        here = stack.pop()
        for a, b in edges:
            if a == here and b not in seen:
                seen.add(b)
                stack.append(b)
    return seen


def assert_nothing_dangles(graph: DFG) -> None:
    edges = set(graph.edges)
    forward = reachable(set(graph.start_activities), edges)
    backward = reachable(set(graph.end_activities), {(b, a) for a, b in edges})
    assert forward == set(graph.activities), "an activity cannot be reached from a start"
    assert backward == set(graph.activities), "an activity cannot reach an end"


def test_full_map_is_the_dfg() -> None:
    log = ia.datasets.request_handling()
    full = process_map(log)
    plain = DFG.from_log(log)
    assert full.edges == plain.edges
    assert full.activity_counts == plain.activity_counts
    assert set(full.edge_metrics) == DURATIONS | {"path_share"}
    assert sum(full.edge_metrics["path_share"].values()) == pytest.approx(1.0)
    assert sum(full.node_metrics["event_share"].values()) == pytest.approx(1.0)
    assert full.edge_metrics["mean_duration"] == plain.edge_metrics["mean_duration"]


def test_activity_slider_removes_rare_activities_and_bridges_the_gap() -> None:
    log = ia.EventLog.from_text("abcd*60, acbd*30, abxcd*8, ad*2")
    less = process_map(log, activities=0.8)
    assert less.activities == ("a", "b", "c", "d")
    assert less.edges["b", "c"] == 68  # 60 direct, 8 that went through x
    assert less.n_cases == 100
    assert 1 - sum(less.node_metrics["event_share"].values()) == pytest.approx(8 / log.n_events)
    only = process_map(log, activities=0.0)  # at least one activity survives
    assert only.activities == ("a",)
    assert dict(only.start_activities) == dict(only.end_activities) == {"a": 100}
    ties = process_map(ia.EventLog.from_text("abcd"), activities=0.5)
    assert ties.activities == ("a", "b")  # equally frequent: alphabetical


def test_path_slider_keeps_the_strongest_edges_and_the_backbone() -> None:
    # arrows: start->a 100, d->end 100, ab 68, cd 68, bc 60, ac 30, bd 30, cb 30, bx 8, xc 8, ad 2
    log = ia.EventLog.from_text("abcd*60, acbd*30, abxcd*8, ad*2")
    backbone = process_map(log, paths=0.0)
    assert sorted(backbone.edges) == [("a", "b"), ("b", "c"), ("b", "x"), ("c", "d"), ("x", "c")]
    assert_nothing_dangles(backbone)
    half = process_map(log, paths=0.5)  # the 6 most frequent of 11 arrows, and x stays tied in
    assert sorted(set(half.edges) - set(backbone.edges)) == [("a", "c")]
    most = process_map(log, paths=0.75)
    assert sorted(set(most.edges) - set(backbone.edges)) == [("a", "c"), ("b", "d"), ("c", "b")]
    assert all(most.edges[e] == DFG.from_log(log).edges[e] for e in most.edges)
    hidden = 1 - sum(most.edge_metrics["path_share"].values())
    assert hidden == pytest.approx(2 / (log.n_events - log.n_cases))  # a->d


def arrows_of(graph: DFG) -> dict[tuple[str, str], int]:
    """Edges, start arrows and end arrows of a graph with their frequencies."""
    found = dict(graph.edges)
    found.update({("(start)", a): f for a, f in graph.start_activities.items()})
    found.update({(a, "(end)"): f for a, f in graph.end_activities.items()})
    return found


def assert_most_frequent_first(
    log: ia.EventLog, simple: DFG, activities: float, paths: float
) -> None:
    """The rule of ``paths=``: see the docstring of ``process_map``."""
    everything = arrows_of(process_map(log, activities=activities))
    shown = arrows_of(simple)
    assert shown.items() <= everything.items()
    quota = int(np.ceil(paths * len(everything) - 1e-9))
    ranked = sorted(everything.values(), reverse=True)
    hidden = [f for arrow, f in everything.items() if arrow not in shown]
    # 1. the most frequent arrows come first: nothing hidden beats the quota's weakest
    if quota and hidden:
        assert max(hidden) <= ranked[quota - 1]
        assert sum(f > max(hidden) for f in shown.values()) <= len(shown)
    assert all(arrow in shown for arrow, f in everything.items() if quota and f > ranked[quota - 1])
    # 2. what is shown beyond the quota is there to keep an activity connected: without
    #    those arrows something dangles, and there are at most two of them per activity
    extra = len(shown) - min(quota, len(everything))
    assert 0 <= extra <= 2 * len(simple.activities)
    if extra:
        top = sorted(everything, key=lambda arrow: (-everything[arrow], arrow))[:quota]
        starts = {b for a, b in top if a == "(start)"}
        ends = {a for a, b in top if b == "(end)"}
        edges = {(a, b) for a, b in top if a != "(start)" and b != "(end)"}
        forward = reachable(starts, edges)
        backward = reachable(ends, {(b, a) for a, b in edges})
        assert forward != set(simple.activities) or backward != set(simple.activities)
    assert_nothing_dangles(simple)


def test_rare_start_and_end_arrows_go_like_any_rare_arrow() -> None:
    # The raw-table tutorial: 2% of the events of 1,000 purchase cases are mislabelled, so
    # a handful of cases seem to start or end anywhere.
    clean = ia.datasets.purchase_to_pay()
    log = ia.simulate.relabel_events(clean, rate=0.02, seed=1)
    full = DFG.from_log(log)
    assert len(full.start_activities) > 5
    assert min(full.start_activities.values()) <= 5
    simple = process_map(log, paths=0.2)
    assert dict(simple.start_activities) == {"create requisition": 980}
    assert dict(simple.end_activities) == {"pay invoice": 854, "reject requisition": 127}
    assert simple.n_cases == 1000
    assert_most_frequent_first(log, simple, 1.0, 0.2)
    everything = process_map(log)
    assert everything.start_activities == full.start_activities
    assert everything.end_activities == full.end_activities


def test_a_frequent_arrow_is_not_displaced_by_the_backbone() -> None:
    # Orders of the object-centric log: "pick item" repeats 114 times, the second most
    # frequent arrow. The arrows that keep the map connected must not use up its place.
    ia_ocel = pytest.importorskip("intarsia.ocel")
    log = ia_ocel.flatten(ia_ocel.datasets.order_management(), object_type="order")
    full = DFG.from_log(log)
    assert full.edges["pick item", "pick item"] == 114
    simple = process_map(log, paths=0.5)
    assert simple.edges["pick item", "pick item"] == 114
    assert_most_frequent_first(log, simple, 1.0, 0.5)
    hidden = {edge: f for edge, f in full.edges.items() if edge not in simple.edges}
    assert max(hidden.values()) == 15
    assert min(simple.edges.values()) == 16
    assert dict(simple.end_activities) == {"pay order": 93}


def test_both_sliders_and_metric_layers_follow_the_kept_edges() -> None:
    log = ia.datasets.request_handling()
    simple = log | process_map(activities=0.6, paths=0.3)
    assert len(simple.activities) == 5
    assert_nothing_dangles(simple)
    for layer in simple.edge_metrics.values():
        assert set(layer) == set(simple.edges)
    assert set(simple.to_table().columns) >= {"frequency", "mean_duration", "path_share"}
    assert not np.isnan(simple.to_table()["mean_duration"]).any()


def test_process_map_validation() -> None:
    log = ia.datasets.simple("L1")
    with pytest.raises(ia.OptionError, match="activities must be a share"):
        process_map(log, activities=1.5)
    with pytest.raises(ia.IntarsiaError, match="paths must be a share"):
        process_map(log, paths=-0.1)
    with pytest.raises(ValueError, match="paths must be a share"):  # as before
        process_map(log, paths=2)
    step = process_map(activities=0.5, paths=0.2)
    assert dict(step.params) == {"activities": 0.5, "paths": 0.2}


def test_an_empty_log_gives_an_empty_map() -> None:
    nothing = ia.EventLog.from_traces([])
    for options in ({}, {"activities": 0.5, "paths": 0.2}):
        empty = process_map(nothing, **options)
        assert (empty.n_edges, empty.activities, empty.n_cases) == (0, (), 0)
        assert dict(empty.start_activities) == dict(empty.end_activities) == {}
        note = empty.meta["simplified"]
        assert (note["n_activities"], note["n_paths"], note["n_paths_shown"]) == (0, 0, 0)
        assert (note["activities_shown"], note["paths_shown"]) == (1.0, 1.0)
        assert (note["events_shown"], note["steps_shown"]) == (1.0, 1.0)
    assert process_map(nothing).edges == dfg(nothing).edges


def test_single_activity_and_hangul_map() -> None:
    assert_nothing_dangles(process_map(ia.EventLog.from_text("a*3")))
    assert_nothing_dangles(process_map(ia.EventLog.from_text("aaa, a"), paths=0.0))
    log = ia.EventLog.from_traces(
        [["접수", "심사", "승인"]] * 5 + [["접수", "보완", "심사", "반려"]]
    )
    simple = process_map(log, activities=0.5)
    assert simple.activities == ("승인", "심사", "접수")  # 3 of 5; 보완 and 반려 are rarest
    assert_nothing_dangles(simple)


shares = st.sampled_from([0.0, 0.2, 0.5, 0.8, 1.0])


@given(ist.event_logs(min_cases=1, max_cases=10, activities="abcdefg"), shares, shares)
def test_no_activity_is_left_dangling(log: ia.EventLog, activities: float, paths: float) -> None:
    simple = process_map(log, activities=activities, paths=paths)
    assert_nothing_dangles(simple)
    assert set(simple.activities) <= set(log.activities)
    assert len(simple.activities) == max(1, int(np.ceil(activities * log.n_activities - 1e-9)))
    # kept activities are the most frequent ones
    counts = DFG.from_log(log).activity_counts
    weakest_kept = min(counts[a] for a in simple.activities)
    assert all(counts[a] <= weakest_kept for a in log.activities if a not in simple.activities)
    assert 0 <= sum(simple.edge_metrics["path_share"].values()) <= 1 + 1e-9
    assert 0 < sum(simple.node_metrics["event_share"].values()) <= 1 + 1e-9


@given(ist.event_logs(min_cases=1, max_cases=10, activities="abcdef"), shares)
def test_path_slider_is_exact_and_ends_at_the_full_graph(log: ia.EventLog, paths: float) -> None:
    full = DFG.from_log(log)
    simple = process_map(log, paths=paths)
    assert set(simple.edges) <= set(full.edges)
    assert all(simple.edges[e] == full.edges[e] for e in simple.edges)
    assert simple.start_activities.items() <= full.start_activities.items()
    assert simple.end_activities.items() <= full.end_activities.items()
    everything = process_map(log, paths=1.0)
    assert everything.edges == full.edges
    assert everything.start_activities == full.start_activities
    assert everything.end_activities == full.end_activities


@given(ist.event_logs(min_cases=1, max_cases=12, activities="abcdefg"), shares, shares)
def test_the_most_frequent_arrows_come_first(
    log: ia.EventLog, activities: float, paths: float
) -> None:
    assert_most_frequent_first(
        log, process_map(log, activities=activities, paths=paths), activities, paths
    )


def test_service_time_layers_of_activities_are_kept() -> None:
    log = ia.EventLog.from_records(
        [
            {
                "case": c,
                "activity": a,
                "start": f"2024-01-01T0{h}:00",
                "time": f"2024-01-01T0{h}:30",
            }
            for c in (1, 2, 3)
            for h, a in enumerate("abc" if c < 3 else "axc")
        ],
        case="case",
        activity="activity",
        timestamp="time",
        start_timestamp="start",
    )
    full = DFG.from_log(log)
    simple = process_map(log, activities=0.75, paths=0.5)
    assert simple.activities == ("a", "b", "c")
    assert simple.node_metrics["mean_service_time"]["b"] == 1800.0
    assert simple.node_metrics["mean_service_time"] == {
        a: v for a, v in full.node_metrics["mean_service_time"].items() if a != "x"
    }
    # the time on an arrow is the wait between the two activities, not completion to completion
    assert simple.edge_metrics["mean_duration"]["a", "b"] == 1800.0


# ---------------------------------------------------------------------- meta


def test_process_map_records_what_it_removed() -> None:
    log = ia.EventLog.from_text("abcd*60, acbd*30, abxcd*8, ad*2")
    simple = process_map(log, activities=0.8, paths=0.5)
    note = simple.meta["simplified"]
    assert (note["activities"], note["paths"]) == (0.8, 0.5)
    assert (note["n_activities"], note["n_activities_shown"]) == (5, 4)
    assert (note["n_paths"], note["n_paths_shown"]) == (9, 5)  # 7 edges, a start, an end
    assert note["activities_shown"] == pytest.approx(0.8)
    assert note["paths_shown"] == pytest.approx(5 / 9)
    assert note["events_shown"] == pytest.approx(1 - 8 / log.n_events)
    assert note["events_shown"] == pytest.approx(sum(simple.node_metrics["event_share"].values()))
    assert note["steps_shown"] == pytest.approx(sum(simple.edge_metrics["path_share"].values()))
    full = process_map(log).meta["simplified"]
    assert (full["activities_shown"], full["paths_shown"]) == (1.0, 1.0)
    assert (full["events_shown"], full["steps_shown"]) == (1.0, 1.0)
    one = process_map(ia.EventLog.from_text("a*3")).meta["simplified"]  # no edge at all
    assert (one["n_paths"], one["paths_shown"], one["steps_shown"]) == (2, 1.0, 1.0)


def test_meta_survives_saving_and_is_not_part_of_equality() -> None:
    log = ia.EventLog.from_text("abcd*60, acbd*30, abxcd*8, ad*2")
    simple = process_map(log, activities=0.8, paths=0.5)
    again = DFG.from_dict(simple.to_dict())
    assert again == simple
    assert again.meta == simple.meta
    assert simple.without_meta() == simple
    assert simple.with_node_metric("x", dict.fromkeys(simple.activities, 1.0)).meta == simple.meta
    assert dict(dfg(log).meta) == {}
    assert dict(dfg(log, case_frequency=True).meta) == {}
    assert ia.convert.to_dfg(simple) is simple  # an identity conversion keeps the notes


@given(ist.event_logs(min_cases=1, max_cases=10, activities="abcdefg"), shares, shares)
def test_meta_agrees_with_the_graph(log: ia.EventLog, activities: float, paths: float) -> None:
    simple = process_map(log, activities=activities, paths=paths)
    note = simple.meta["simplified"]
    assert note["n_activities_shown"] == len(simple.activities)
    assert note["n_paths_shown"] == len(arrows_of(simple))
    assert note["n_activities"] == log.n_activities
    assert 0 < note["activities_shown"] <= 1
    assert 0 <= note["paths_shown"] <= 1
    assert note["events_shown"] == pytest.approx(sum(simple.node_metrics["event_share"].values()))
    assert note["paths_shown"] == pytest.approx(len(arrows_of(simple)) / note["n_paths"])
    if process_map(log, activities=activities).edges:
        shown_steps = sum(simple.edge_metrics["path_share"].values())
        assert note["steps_shown"] == pytest.approx(shown_steps)
    else:
        assert note["steps_shown"] == 1.0
