"""to_dfg: the directly-follows abstraction of a model."""

from __future__ import annotations

import pytest
from hypothesis import given

import intarsia as ia
from intarsia.convert import to_dfg, to_petri
from intarsia.models import DFG, HeuristicsNet, PetriNet, ProcessTree, loop, par, seq, tau, xor
from intarsia.testing import strategies as ist


def test_tree_examples() -> None:
    dfg = to_dfg(seq("a", xor(par("b", "c"), "e"), "d"))
    assert dfg == to_dfg(to_petri(seq("a", xor(par("b", "c"), "e"), "d")))
    assert set(dfg.edges) == set(DFG.from_log(ia.datasets.simple("L1")).edges)
    assert (dict(dfg.start_activities), dict(dfg.end_activities)) == ({"a": 1}, {"d": 1})
    assert set(dfg.edges.values()) == {1}
    assert dfg.n_cases == 0
    assert set(to_dfg(loop("a", tau())).edges) == {("a", "a")}
    assert set(to_dfg(loop(tau(), "a", "b")).edges) == {(x, y) for x in "ab" for y in "ab"}
    skip = to_dfg(seq("a", xor("b", tau()), xor("c", tau()), "d"))
    assert set(skip.edges) == {
        ("a", "b"), ("a", "c"), ("a", "d"), ("b", "c"), ("b", "d"), ("c", "d"),
    }  # fmt: skip
    assert to_dfg(tau()).activities == ()


@given(ist.process_trees(max_leaves=5))
def test_tree_dfg_matches_the_language(oracle, tree: ProcessTree) -> None:
    pairs, start, end = oracle.directly_follows(oracle.bounded_language(tree, 7))
    dfg = to_dfg(tree)
    assert set(dfg.edges) == pairs
    assert set(dfg.start_activities) == start
    assert set(dfg.end_activities) == end
    assert set(dfg.activities) == set(tree.activities)


@given(ist.process_trees(max_leaves=5))
def test_net_dfg_matches_tree_dfg(tree: ProcessTree) -> None:
    from_tree = to_dfg(tree)
    for reduce in (False, True):
        assert to_dfg(to_petri(tree, reduce=reduce), max_states=50_000) == from_tree


def test_net_runs_that_cannot_finish_do_not_count() -> None:
    net = PetriNet(
        ["i", "p", "q", "o"],
        ["a", "b", "c", "x"],
        [
            ("i", "a"),
            ("a", "p"),
            ("i", "b"),
            ("b", "q"),
            ("q", "x"),
            ("x", "q"),
            ("p", "c"),
            ("c", "o"),
        ],
        initial_marking=["i"],
        final_marking=["o"],
    )
    dfg = to_dfg(net)
    assert (set(dfg.edges), dfg.activities) == ({("a", "c")}, ("a", "c"))
    net.final_marking = ["i", "o"]
    with pytest.raises(ia.ModelError, match="not reachable"):
        to_dfg(net)
    with pytest.raises(ia.ModelError, match="reachable markings"):
        to_dfg(PetriNet(["p"], ["a"], [("a", "p")]), max_states=10)


def test_other_subjects() -> None:
    dfg = DFG.from_log(ia.datasets.simple("L1"))
    assert to_dfg(dfg) is dfg
    net = HeuristicsNet(
        {("a", "b"): (9, 0.9)}, start_activities={"a": 10}, end_activities={"b": 9, "a": 1}
    )
    converted = net | to_dfg()
    assert dict(converted.edges) == {("a", "b"): 9}
    assert (converted.n_cases, dict(converted.end_activities)) == (10, {"a": 1, "b": 9})
    with pytest.raises(ia.PieceError, match="to_dfg"):
        to_dfg(ia.datasets.simple("L1"))  # type: ignore[call-overload]
