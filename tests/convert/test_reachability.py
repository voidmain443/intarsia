"""reachability_graph and TransitionSystem."""

from __future__ import annotations

import pickle

import pytest
from hypothesis import given

import intarsia as ia
from intarsia.convert import TransitionSystem, reachability_graph, to_petri
from intarsia.models import Marking, PetriNet, ProcessTree, loop, par, seq, tau, xor
from intarsia.testing import strategies as ist


def test_states_and_steps_of_a_small_net() -> None:
    net = to_petri(seq("a", par("b", "c"), "d"))
    system = reachability_graph(net)
    assert repr(system) == "TransitionSystem(6 states · 6 steps · 1 final)"
    assert (system.n_states, system.n_edges, len(system)) == (6, 6, 6)
    assert system.initial == 0
    assert system.states[0] == net.initial_marking
    assert [system.states[i] for i in system.final_states] == [net.final_marking]
    assert system.index(net.final_marking) == 5
    assert [(t.name, target) for t, target in system.successors(0)] == [("a", 1)]
    assert [(t.name, source) for t, source in system.predecessors(1)] == [("a", 0)]
    assert sorted(t.name for t, _ in system.successors(1)) == ["b", "c"]
    assert system.deadlocks == ()
    assert system.can_finish() == frozenset(range(6))
    assert system.traces(max_length=4) == {("a", "b", "c", "d"), ("a", "c", "b", "d")}
    assert system.traces(max_length=3) == frozenset()
    assert next(iter(system)) == system.states[0]
    with pytest.raises(KeyError, match="not a state"):
        system.index(Marking(["nowhere"]))


def test_every_step_is_a_real_firing() -> None:
    net = to_petri(seq("a", loop(par("b", "c"), "e"), "d"), reduce=False)
    system = reachability_graph(net)
    for source, transition, target in system.edges:
        assert net.fire(system.states[source], transition) == system.states[target]
    for number, state in enumerate(system.states):
        assert {t for t, _ in system.successors(number)} == set(net.enabled(state))
    assert len(set(system.states)) == system.n_states


def test_table_view() -> None:
    system = reachability_graph(to_petri(seq("a", xor("b", tau()))))
    table = system.to_table()
    assert table.columns == ("source", "transition", "label", "target")
    assert table["source"].tolist() == [0, 1, 1]
    assert table["label"].tolist() == ["a", "b", None]
    assert table["target"].tolist() == [1, 2, 2]


def test_bound_and_unbounded_nets() -> None:
    grow = PetriNet(["p"], ["a"], [("a", "p")])
    with pytest.raises(ia.ModelError, match="more than 100 reachable markings.*max_states"):
        reachability_graph(grow, max_states=100)
    wide = to_petri(par(*"abcdefgh"))
    with pytest.raises(ia.ModelError, match="more than 200 reachable"):
        wide | reachability_graph(max_states=200)
    assert reachability_graph(wide).n_states == 2**8 + 2
    with pytest.raises(ValueError, match="max_states"):
        reachability_graph(wide, max_states=0)
    with pytest.raises(ia.PieceError, match="PetriNet"):
        reachability_graph(seq("a"))  # type: ignore[call-overload]


def test_deadlocks_and_unreachable_final_marking() -> None:
    net = PetriNet(
        ["i", "p", "q", "o"],
        ["a", "b", "c"],
        [("i", "a"), ("a", "p"), ("i", "b"), ("b", "q"), ("p", "c"), ("c", "o")],
        initial_marking=["i"],
        final_marking=["o"],
    )
    system = reachability_graph(net)
    assert [system.states[i] for i in system.deadlocks] == [Marking(["q"])]
    assert system.traces(max_length=5) == {("a", "c")}
    assert system.index(Marking(["q"])) not in system.can_finish()
    net.final_marking = ["p", "q"]
    system = reachability_graph(net)
    assert system.final_states == frozenset()
    assert system.traces(max_length=5) == frozenset()
    assert len(system.deadlocks) == 2


def test_traces_bounds() -> None:
    system = reachability_graph(to_petri(loop("a", "b")))
    assert system.traces(max_length=0) == frozenset()
    assert system.traces(max_length=5) == {("a",), ("a", "b", "a"), ("a", "b", "a", "b", "a")}
    with pytest.raises(ia.ModelError, match="lower max_length"):
        reachability_graph(to_petri(loop(par(*"abcd"), tau()))).traces(max_length=12, limit=50)
    with pytest.raises(ValueError, match="max_length"):
        system.traces(max_length=-1)
    silent_cycle = reachability_graph(to_petri(loop(tau(), tau()), reduce=False))
    assert silent_cycle.traces(max_length=3) == {()}


def test_value_semantics_and_pickling() -> None:
    net = to_petri(seq("a", xor("b", "c")))
    one, two = reachability_graph(net), reachability_graph(net.copy())
    assert one == two
    assert one != reachability_graph(to_petri(seq("a", "b")))
    clone = pickle.loads(pickle.dumps(one))
    assert clone == one
    assert clone.successors(1) == one.successors(1)
    assert TransitionSystem((), ()).traces(max_length=3) == frozenset()
    with pytest.raises(ia.ModelError, match="leaves the state set"):
        TransitionSystem((Marking(["p"]),), ((0, ia.Transition("a"), 3),))


@given(ist.process_trees(max_leaves=5))
def test_graph_of_a_tree_net_is_sound(tree: ProcessTree) -> None:
    system = reachability_graph(to_petri(tree, reduce=False), max_states=50_000)
    assert len(system.final_states) == 1
    assert system.deadlocks == ()
    assert system.can_finish() == frozenset(range(system.n_states))
    reached = {0}
    for source, _, target in system.edges:  # breadth-first numbering: sources come first
        assert source in reached
        reached.add(target)
    assert reached == set(range(system.n_states))
