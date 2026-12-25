"""to_petri and reduce_petri: the nets accept exactly the language of their source."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.convert import reachability_graph, reduce_petri, to_petri
from intarsia.models import DFG, HeuristicsNet, PetriNet, ProcessTree, loop, par, seq, tau, xor
from intarsia.testing import strategies as ist

trees = ist.process_trees(max_leaves=5)


def language(net: PetriNet, max_length: int) -> frozenset[tuple[str, ...]]:
    return reachability_graph(net, max_states=20_000).traces(max_length=max_length, limit=None)


def paths(dfg: DFG, max_length: int) -> set[tuple[str, ...]]:
    """All walks of the graph from a start to an end activity, up to a length."""
    found: set[tuple[str, ...]] = set()
    frontier = {(a,) for a in dfg.start_activities}
    for _ in range(max_length):
        found |= {walk for walk in frontier if walk[-1] in dfg.end_activities}
        frontier = {(*walk, b) for walk in frontier for b in dfg.successors(walk[-1])}
    return found


# ---------------------------------------------------------------------- process trees


def test_tree_translation_examples() -> None:
    net = to_petri(seq("a", xor("b", "c"), "d"))
    assert repr(net) == "PetriNet(4 places · 4 transitions · 8 arcs)"
    assert net.initial_marking == ia.Marking(["source"])
    assert net.final_marking == ia.Marking(["sink"])
    assert net.is_workflow_net()
    assert language(net, 5) == {("a", "b", "d"), ("a", "c", "d")}
    assert [t.name for t in net.transitions] == ["a", "b", "c", "d"]

    single = to_petri(ProcessTree.leaf("a"))
    assert (len(single.places), [t.name for t in single.transitions]) == (2, ["a"])
    silent = to_petri(tau())
    assert language(silent, 3) == {()}
    assert len(silent.silent_transitions) == 1


def test_unreduced_translation_has_one_fragment_per_node() -> None:
    raw = to_petri(par("a", "b"), reduce=False)
    assert repr(raw) == "PetriNet(6 places · 4 transitions (2 silent) · 10 arcs)"
    raw = to_petri(loop("a", "b"), reduce=False)
    assert repr(raw) == "PetriNet(4 places · 4 transitions (2 silent) · 8 arcs)"
    assert to_petri(loop("a", "b")).is_workflow_net()


def test_duplicate_labels_and_clashing_names() -> None:
    net = to_petri(seq("a", "a", xor("a", "source", "p1", "tau1", "sink", "a#2")))
    names = [t.name for t in net.transitions] + [p.name for p in net.places]
    assert len(set(names)) == len(names)
    assert sorted(t.label for t in net.visible_transitions) == [
        "a", "a", "a", "a#2", "p1", "sink", "source", "tau1",
    ]  # fmt: skip
    assert net.initial_marking.total == net.final_marking.total == 1
    assert language(net, 4) == {("a", "a", x) for x in ("a", "source", "p1", "tau1", "sink", "a#2")}


def test_hangul_labels() -> None:
    tree = seq("주문 접수", par("결제", "포장"), "배송")
    assert language(to_petri(tree), 4) == tree.language()


@given(trees)
def test_tree_net_accepts_exactly_the_tree_language(oracle, tree: ProcessTree) -> None:
    expected = oracle.bounded_language(tree, 5)
    for reduce in (False, True):
        net = to_petri(tree, reduce=reduce)
        assert language(net, 5) == expected
        assert net.is_workflow_net()
        assert net.initial_marking == ia.Marking(["source"])
        assert net.final_marking == ia.Marking(["sink"])


@given(ist.process_trees(max_leaves=5, allow_loops=False))
def test_tree_net_matches_tree_language_method(tree: ProcessTree) -> None:
    net = to_petri(tree)
    system = reachability_graph(net)
    assert system.traces(max_length=10, limit=None) == tree.language()
    # sound: no deadlock, and the final marking is reachable from everywhere
    assert system.deadlocks == ()
    assert system.can_finish() == frozenset(range(system.n_states))


@given(trees)
def test_reduce_petri_only_removes(tree: ProcessTree) -> None:
    raw = to_petri(tree, reduce=False)
    before = raw.to_dict()
    reduced = reduce_petri(raw)
    assert raw.to_dict() == before  # the input is not modified
    assert len(reduced.transitions) <= len(raw.transitions)
    assert len(reduced.places) <= len(raw.places)
    assert [t.label for t in reduced.visible_transitions] == [
        t.label for t in raw.visible_transitions
    ]
    assert reduce_petri(reduced) == reduced


def test_deep_tree_needs_no_recursion() -> None:
    tree = ProcessTree.leaf("x")
    for i in range(1500):
        tree = seq(f"a{i}", xor(tree, f"b{i}"))
    net = to_petri(tree)
    assert len(net.visible_transitions) == 3001
    assert net.is_workflow_net()


# ---------------------------------------------------------------------- reduce_petri rules


def test_forward_and_backward_fusion() -> None:
    net = PetriNet(
        ["i", "p", "q", "o"],
        ["a", ("t", None), "b"],
        [("i", "a"), ("a", "p"), ("p", "t"), ("t", "q"), ("q", "b"), ("b", "o")],
        initial_marking=["i"],
        final_marking=["o"],
    )
    reduced = reduce_petri(net)
    assert repr(reduced) == "PetriNet(3 places · 2 transitions · 4 arcs)"
    assert language(reduced, 3) == {("a", "b")}


def test_silent_transitions_that_matter_are_kept() -> None:
    skip = to_petri(seq("a", xor("b", tau()), "c"), reduce=False)
    assert len(reduce_petri(skip).silent_transitions) == 1
    # a silent choice in front of the sink cannot be fused away
    net = PetriNet(
        ["i", "p", "o"],
        ["a", ("t", None), "b"],
        [("i", "a"), ("a", "p"), ("p", "t"), ("t", "o"), ("p", "b"), ("b", "o")],
        initial_marking=["i"],
        final_marking=["o"],
    )
    assert reduce_petri(net) == net
    # initial and final places survive, so a workflow net stays one
    start = PetriNet(
        ["i", "p", "o"],
        [("t", None), "a"],
        [("i", "t"), ("t", "p"), ("p", "a"), ("a", "o"), ("a", "p")],
        initial_marking=["i"],
        final_marking=["o"],
    )
    assert reduce_petri(start) == start


def test_duplicates_and_self_loops_are_removed() -> None:
    net = PetriNet(
        ["i", "p", "p2", "o"],
        ["a", "b", ("t1", None), ("t2", None), ("idle", None)],
        [
            ("i", "a"), ("a", "p"), ("a", "p2"), ("p", "b"), ("p2", "b"), ("b", "o"),
            ("p", "t1"), ("t1", "o"), ("p", "t2"), ("t2", "o"), ("p", "idle"), ("idle", "p"),
        ],
        initial_marking=["i"],
        final_marking=["o"],
    )  # fmt: skip
    reduced = reduce_petri(net)
    assert [t.name for t in reduced.silent_transitions] == ["t1"]
    assert language(reduced, 3) == language(net, 3)


def test_reduce_petri_is_a_piece() -> None:
    raw = to_petri(seq("a", par("b", "c")), reduce=False)
    assert (raw | reduce_petri()) == to_petri(seq("a", par("b", "c")))
    with pytest.raises(ia.PieceError, match="PetriNet"):
        reduce_petri(seq("a"))  # type: ignore[call-overload]


# ---------------------------------------------------------------------- DFG


def test_dfg_net_example() -> None:
    dfg = DFG.from_log(ia.datasets.simple("L1"))
    net = to_petri(dfg)
    assert net.is_workflow_net()
    # a DFG forgets that b and c both have to happen: it also allows a-b-d and b-c-b-c
    assert language(net, 4) == {
        ("a", "b", "c", "d"), ("a", "c", "b", "d"), ("a", "e", "d"), ("a", "b", "d"), ("a", "c", "d"),
    }  # fmt: skip
    assert language(net, 6) == paths(dfg, 6)
    assert sorted(t.label for t in net.visible_transitions) == list("abcde")


@given(ist.event_logs(min_cases=1, max_cases=5, max_length=5, timestamps=False))
def test_dfg_net_accepts_exactly_the_paths_of_the_graph(log: ia.EventLog) -> None:
    dfg = DFG.from_log(log)
    expected = paths(dfg, 5)
    for reduce in (False, True):
        net = to_petri(dfg, reduce=reduce)
        assert language(net, 5) == expected
        assert net.is_workflow_net()
    assert set(log.to_variants()) <= expected


def test_graphs_that_cannot_be_converted() -> None:
    with pytest.raises(ia.ModelError, match="empty DFG"):
        to_petri(DFG())
    with pytest.raises(ia.ModelError, match="start and one"):
        to_petri(DFG({("a", "b"): 1}))
    with pytest.raises(ia.PieceError, match="to_petri"):
        to_petri("abc")  # type: ignore[call-overload]


# ---------------------------------------------------------------------- heuristics nets


def test_heuristics_net_without_bindings_behaves_like_a_dfg() -> None:
    net = HeuristicsNet(
        {("a", "b"): (5, 0.8), ("a", "c"): (5, 0.8), ("b", "d"): (5, 0.8), ("c", "d"): (5, 0.8)},
        start_activities={"a": 10},
        end_activities={"d": 10},
    )
    assert language(to_petri(net), 4) == {("a", "b", "d"), ("a", "c", "d")}


def test_heuristics_net_bindings_become_and_splits() -> None:
    both = frozenset({"b", "c"})
    net = HeuristicsNet(
        {
            ("a", "b"): (5, 0.8), ("a", "c"): (5, 0.8), ("a", "e"): (1, 0.5),
            ("b", "d"): (5, 0.8), ("c", "d"): (5, 0.8), ("e", "d"): (1, 0.5),
        },
        start_activities={"a": 6},
        end_activities={"d": 6},
        output_bindings={"a": {both: 5, frozenset({"e"}): 1}},
        input_bindings={"d": {both: 5, frozenset({"e"}): 1}},
    )  # fmt: skip
    petri = to_petri(net)
    assert language(petri, 5) == {
        ("a", "b", "c", "d"), ("a", "c", "b", "d"), ("a", "e", "d"),
    }  # fmt: skip
    assert petri.is_workflow_net()
    assert language(to_petri(net, reduce=False), 5) == language(petri, 5)


def test_petri_net_subject_is_copied() -> None:
    net = to_petri(seq("a", "b"), reduce=False)
    copy = to_petri(net, reduce=False)
    assert copy == net
    assert copy is not net
    assert to_petri(net) == reduce_petri(net)


@given(st.data())
def test_pipeline_from_log_to_net(data) -> None:
    log = data.draw(ist.event_logs(min_cases=1, max_cases=4, max_length=4, timestamps=False))
    net = log | ia.discover.dfg() | to_petri() | reduce_petri()
    system = net | reachability_graph()
    assert set(log.to_variants()) <= system.traces(max_length=4, limit=None)
