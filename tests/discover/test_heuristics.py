"""The heuristics miner: dependency measures, loops, noise and bindings."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.convert import reachability_graph, to_petri
from intarsia.discover import heuristics
from intarsia.models import DFG, HeuristicsNet
from intarsia.testing import strategies as ist


def edges(net: HeuristicsNet) -> set[str]:
    return {a + b for a, b in net.edges}


def bindings(table) -> dict[str, dict[str, int]]:
    return {a: {"".join(sorted(k)): n for k, n in rows.items()} for a, rows in table.items()}


# ---------------------------------------------------------------------- dependency measure


def test_dependency_values_by_hand() -> None:
    # |a>b| = 3, |a>c| = 2, |b>c| = 3, |c>b| = 2, |b>d| = 2, |c>d| = 3, |a>e| = |e>d| = 1
    net = heuristics(ia.datasets.simple("L1"))
    assert net.edges["a", "b"] == (3, pytest.approx(3 / 4))  # (3 - 0) / (3 + 0 + 1)
    assert net.edges["a", "c"] == (2, pytest.approx(2 / 3))
    assert net.edges["c", "d"] == (3, pytest.approx(3 / 4))
    assert net.edges["b", "d"] == (2, pytest.approx(2 / 3))
    assert net.edges["a", "e"] == (1, pytest.approx(1 / 2))
    assert net.edges["e", "d"] == (1, pytest.approx(1 / 2))
    # b and c follow each other: (3 - 2) / (3 + 2 + 1) = 1/6, far below the threshold
    assert edges(net) == {"ab", "ac", "ae", "bd", "cd", "ed"}
    everything = heuristics(ia.datasets.simple("L1"), dependency_threshold=-1.0)
    assert everything.edges["b", "c"] == (3, pytest.approx(1 / 6))
    assert everything.edges["c", "b"] == (2, pytest.approx(-1 / 6))
    assert dict(net.activity_counts) == {"a": 6, "b": 5, "c": 5, "d": 6, "e": 1}
    assert (dict(net.start_activities), dict(net.end_activities)) == ({"a": 6}, {"d": 6})
    assert net.n_cases == 6


def test_more_evidence_means_more_certainty() -> None:
    few = heuristics(ia.EventLog.from_text("ab*2"))
    many = heuristics(ia.EventLog.from_text("ab*99"))
    assert few.edges["a", "b"].dependency == pytest.approx(2 / 3)
    assert many.edges["a", "b"].dependency == pytest.approx(99 / 100)
    mixed = heuristics(ia.EventLog.from_text("abc*40, acb*10"), dependency_threshold=-1.0)
    assert mixed.edges["b", "c"].dependency == pytest.approx((40 - 10) / (40 + 10 + 1))
    assert mixed.edges["c", "b"].dependency == pytest.approx(-(40 - 10) / (40 + 10 + 1))


def test_threshold_is_exclusive_so_one_observation_is_not_enough() -> None:
    log = ia.EventLog.from_text("abc*10, ac")  # a -> c once: dependency exactly 0.5
    assert edges(heuristics(log)) == {"ab", "bc"}
    assert edges(heuristics(log, dependency_threshold=0.49)) == {"ab", "bc", "ac"}
    assert edges(heuristics(log, dependency_threshold=0.95)) == {"ab", "bc"}  # all-connected


def test_noise_disappears_at_the_default_threshold() -> None:
    clean = heuristics(ia.EventLog.from_text("abcd*50"))
    # one case swaps b and c, one repeats c after d, one skips straight to d
    noisy = heuristics(ia.EventLog.from_text("abcd*50, acbd, abcdc, ad"))
    assert edges(noisy) == edges(clean) == {"ab", "bc", "cd"}
    raw = DFG.from_log(ia.EventLog.from_text("abcd*50, acbd, abcdc, ad"))
    assert {a + b for a, b in raw.edges} - edges(noisy) == {"ac", "cb", "bd", "dc", "ad"}
    assert edges(heuristics(ia.EventLog.from_text("abcd*50, acbd*30"))) == {"ab", "ac", "bd", "cd"}


def test_min_edge_count_and_relative_to_best() -> None:
    log = ia.EventLog.from_text("abd*20, acd*3")
    assert edges(heuristics(log)) == {"ab", "ac", "bd", "cd"}
    assert edges(heuristics(log, min_edge_count=5, all_connected=False)) == {"ab", "bd"}
    # c would be left alone: the all-activities-connected heuristic reattaches it
    assert edges(heuristics(log, min_edge_count=5)) == {"ab", "ac", "bd", "cd"}
    strict = heuristics(log, relative_to_best=0.05, all_connected=False)
    assert edges(strict) == {"ab", "bd", "cd"}  # a->c (0.75) is too far below a->b (0.95)


# ---------------------------------------------------------------------- loops


def test_loops_of_length_one() -> None:
    net = heuristics(ia.EventLog.from_text("abc*5, abbc*5, abbbc*5"))
    assert edges(net) == {"ab", "bb", "bc"}
    assert net.edges["b", "b"] == (15, pytest.approx(15 / 16))
    assert "bb" not in edges(heuristics(ia.EventLog.from_text("abc*50, abbc")))  # 1/2, noise
    assert "bb" in edges(heuristics(ia.EventLog.from_text("abc*50, abbc"), loop_one_threshold=0.4))


def test_loops_of_length_two() -> None:
    log = ia.EventLog.from_text("abd*5, abcbd*5, abcbcbd*5")
    net = heuristics(log)
    assert edges(net) == {"ab", "bc", "cb", "bd"}
    # |b c b| = 5 + 10 = 15, |c b c| = 5: (15 + 5) / (15 + 5 + 1)
    assert net.edges["b", "c"].dependency == pytest.approx(20 / 21)
    assert net.edges["c", "b"].dependency == pytest.approx(20 / 21)
    assert net.edges["b", "c"].frequency == net.edges["c", "b"].frequency == 15
    assert edges(heuristics(log, loop_two_threshold=0.99, all_connected=False)) == {"ab", "bd"}
    # concurrency is not a loop: b c and c b occur, but never b c b
    assert edges(heuristics(ia.EventLog.from_text("abcd*5, acbd*5"))) == {"ab", "ac", "bd", "cd"}


# ---------------------------------------------------------------------- connectedness


def test_all_activities_connected() -> None:
    log = ia.EventLog.from_text("abc*10, acb*10")  # b and c: no clear direction
    assert edges(heuristics(log, all_connected=False)) == {"ab", "ac"}
    connected = heuristics(log)
    assert edges(connected) == {"ab", "ac"}  # b and c end cases: they need no follower
    middle = ia.EventLog.from_text("abcd*10, acbd*10, axd")
    assert edges(heuristics(middle, all_connected=False)) == {"ab", "ac", "bd", "cd"}
    assert edges(heuristics(middle)) == {"ab", "ac", "bd", "cd", "ax", "xd"}


@given(ist.event_logs(min_cases=1, max_cases=10))
def test_no_activity_hangs_loose(log: ia.EventLog) -> None:
    net = heuristics(log, dependency_threshold=0.9, loop_two_threshold=0.9, bindings=False)
    raw = DFG.from_log(log)
    for activity in log.activities:
        others_in = [a for a in raw.predecessors(activity) if a != activity]
        others_out = [b for b in raw.successors(activity) if b != activity]
        incoming = sum(raw.edges[a, activity] for a in others_in)
        outgoing = sum(raw.edges[activity, b] for b in others_out)
        if raw.start_activities.get(activity, 0) < incoming:  # mostly not a start
            assert any(a != activity for a in net.predecessors(activity))
        if raw.end_activities.get(activity, 0) < outgoing:  # mostly not an end
            assert any(b != activity for b in net.successors(activity))
    assert set(net.edges) <= set(raw.edges)
    assert all(net.edges[e].frequency == raw.edges[e] for e in net.edges)
    assert all(-1 <= net.edges[e].dependency <= 1 for e in net.edges)


# ---------------------------------------------------------------------- bindings


def test_bindings_of_l1() -> None:
    net = heuristics(ia.datasets.simple("L1"))
    assert net.has_bindings
    assert bindings(net.output_bindings) == {
        "a": {"bc": 5, "e": 1},  # AND-split to b and c, or e alone
        "b": {"d": 5},
        "c": {"d": 5},
        "e": {"d": 1},
    }
    assert bindings(net.input_bindings) == {
        "b": {"a": 5},
        "c": {"a": 5},
        "d": {"bc": 5, "e": 1},  # AND-join of b and c
        "e": {"a": 1},
    }
    plain = heuristics(ia.datasets.simple("L1"), bindings=False)
    assert not plain.has_bindings
    assert plain.edges == net.edges


def test_bindings_tell_choice_from_concurrency() -> None:
    choice = heuristics(ia.EventLog.from_text("abd*10, acd*10"))
    assert bindings(choice.output_bindings)["a"] == {"b": 10, "c": 10}
    assert bindings(choice.input_bindings)["d"] == {"b": 10, "c": 10}
    both = heuristics(ia.EventLog.from_text("abcd*10, acbd*10"))
    assert bindings(both.output_bindings)["a"] == {"bc": 20}
    assert bindings(both.input_bindings)["d"] == {"bc": 20}


def test_and_threshold_decides_what_counts_as_concurrent() -> None:
    # c after b in 15 of 20 cases: (|b>c| + |c>b|) / (|a>b| + |a>c| + 1) = 15 / 26 = 0.58
    log = ia.EventLog.from_text("abcd*15, abd*5, acd*5")
    assert edges(heuristics(log)) == {"ab", "ac", "bc", "bd", "cd"}
    strict = heuristics(log, and_threshold=0.65)
    loose = heuristics(log, and_threshold=0.1)
    assert bindings(strict.output_bindings)["a"] == {"b": 20, "c": 5}
    assert bindings(strict.input_bindings)["c"] == {"a": 5, "b": 15}
    assert bindings(loose.output_bindings)["a"] == {"b": 5, "bc": 15, "c": 5}
    par = ia.EventLog.from_text("abcd*10, acbd*10, abd*30")
    assert bindings(heuristics(par, and_threshold=0.3).output_bindings)["a"] == {"bc": 20, "b": 30}
    assert bindings(heuristics(par, and_threshold=0.9).output_bindings)["a"] == {"b": 40, "c": 10}


def test_bindings_in_loops_use_the_latest_occurrence() -> None:
    net = heuristics(ia.datasets.simple("L2"))  # loop back from f to the b/c block
    out = bindings(net.output_bindings)
    assert out["a"] == {"bc": 13}
    assert out["f"] == {"bc": 7}
    assert out["e"] == {"f": 7}
    assert sum(out["b"].values()) == net.activity_counts["b"]
    assert bindings(net.input_bindings)["e"] == {"bc": 7}
    loop = heuristics(ia.EventLog.from_text("abc*5, abbc*5, abbbc*5"))
    assert bindings(loop.output_bindings)["b"] == {"b": 15, "c": 15}
    assert bindings(loop.input_bindings)["b"] == {"a": 15, "b": 15}


@given(ist.event_logs(min_cases=1, max_cases=10))
def test_bindings_are_consistent_with_the_graph(log: ia.EventLog) -> None:
    net = heuristics(log)
    for activity, rows in net.output_bindings.items():
        assert sum(rows.values()) <= net.activity_counts[activity]
        for members in rows:
            assert members
            assert members <= set(net.successors(activity))
    for activity, rows in net.input_bindings.items():
        assert sum(rows.values()) <= net.activity_counts[activity]
        for members in rows:
            assert members
            assert members <= set(net.predecessors(activity))
    # every link is counted once on each side
    out_links = sum(len(k) * n for rows in net.output_bindings.values() for k, n in rows.items())
    in_links = sum(len(k) * n for rows in net.input_bindings.values() for k, n in rows.items())
    assert out_links == in_links


# ---------------------------------------------------------------------- conversions, edges


def test_mined_net_converts_to_a_petri_net_that_replays_the_log() -> None:
    for name, length in (("L1", 4), ("L2", 8), ("L4", 3)):
        log = ia.datasets.simple(name)
        net = to_petri(heuristics(log))
        accepted = reachability_graph(net).traces(max_length=length, limit=None)
        short = {t for t in log.to_variants() if len(t) <= length}
        assert short <= accepted
    l1 = to_petri(heuristics(ia.datasets.simple("L1")))
    assert reachability_graph(l1).traces(max_length=5) == set(
        ia.datasets.simple("L1").to_variants()
    )


def test_request_handling() -> None:
    net = heuristics(ia.datasets.request_handling())
    assert ("decide", "reinitiate request") in net.edges
    assert ("reinitiate request", "check ticket") in net.edges
    assert set(net.successors("decide")) == {
        "pay compensation",
        "reinitiate request",
        "reject request",
    }
    assert net.to_table().n_rows == len(net.edges)


def test_edge_cases() -> None:
    with pytest.raises(ia.EmptyLogError, match="empty log"):
        heuristics(ia.EventLog.from_traces([]))
    one = heuristics(ia.EventLog.from_text("a*4"))
    assert (one.activities, dict(one.edges), one.n_cases) == (("a",), {}, 4)
    single = heuristics(ia.EventLog.from_text("abc"))
    assert edges(single) == {"ab", "bc"}  # one observation each, kept by connectedness
    assert edges(heuristics(ia.EventLog.from_text("abc"), all_connected=False)) == set()
    repeat = heuristics(ia.EventLog.from_text("aaaa"))
    assert repeat.edges["a", "a"] == (3, pytest.approx(3 / 4))
    log = ia.EventLog.from_traces([["접수", "심사", "승인"]] * 3 + [["접수", "심사", "반려"]] * 2)
    net = heuristics(log)
    assert net.edges["접수", "심사"] == (5, pytest.approx(5 / 6))
    assert bindings(net.output_bindings)["심사"] == {"승인": 3, "반려": 2}


def test_validation_and_piece_usage() -> None:
    log = ia.datasets.simple("L1")
    with pytest.raises(ValueError, match="dependency_threshold must lie"):
        heuristics(log, dependency_threshold=1.5)
    with pytest.raises(ValueError, match="and_threshold must lie"):
        heuristics(log, and_threshold=-0.5)
    with pytest.raises(ValueError, match="min_edge_count"):
        heuristics(log, min_edge_count=0)
    step = heuristics(dependency_threshold=0.9)
    assert dict(step.params) == {"dependency_threshold": 0.9}
    assert (log | step) == heuristics(log, dependency_threshold=0.9)
    assert step.get_params(defaults=True)["heuristics.and_threshold"] == 0.65


@given(ist.event_logs(min_cases=1), st.sampled_from([-1.0, 0.0, 0.5, 0.9]))
def test_deterministic_and_monotone_in_the_threshold(log: ia.EventLog, threshold: float) -> None:
    net = heuristics(log, dependency_threshold=threshold, all_connected=False, bindings=False)
    again = heuristics(
        ia.EventLog.from_traces(log.to_traces()),
        dependency_threshold=threshold,
        all_connected=False,
        bindings=False,
    )
    assert net == again
    stricter = heuristics(log, dependency_threshold=0.95, all_connected=False, bindings=False)
    assert set(stricter.edges) <= set(net.edges)
