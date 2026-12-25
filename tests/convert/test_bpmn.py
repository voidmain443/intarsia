"""to_bpmn, to_petri and to_tree: trees, nets and BPMN diagrams accept the same language."""

from __future__ import annotations

from types import ModuleType

import pytest
from hypothesis import given, settings

import intarsia as ia
from intarsia.convert import reachability_graph, reduce_tree, to_bpmn, to_dfg, to_petri, to_tree
from intarsia.models import PetriNet, ProcessTree, loop, par, seq, tau, xor
from intarsia.models.bpmn import BPMN, BPMNNode
from intarsia.testing import strategies as ist

trees = ist.process_trees(max_leaves=6)
L1 = "abcd*3, acbd*2, aed"
L2 = "abcd*3, acbd*4, abcefbcd*2, abcefcbd, acbefbcd*2, acbefbcefcbd"
L5 = "abef*2, abecdbf*3, abcedbf*2, abcdebf*4, aebcdbf*3"


def language(model: PetriNet | BPMN, max_length: int = 5) -> frozenset[tuple[str, ...]]:
    net = to_petri(model) if isinstance(model, BPMN) else model
    return reachability_graph(net, max_states=50_000).traces(max_length=max_length, limit=None)


def kinds(model: BPMN) -> list[str]:
    return sorted(node.kind for node in model.gateways)


# ---------------------------------------------------------------- tree -> BPMN


@settings(deadline=None)
@given(trees)
def test_tree_to_bpmn_keeps_the_language(oracle: ModuleType, tree: ProcessTree) -> None:
    want = oracle.bounded_language(tree, 5)
    for reduce in (True, False):
        model = to_bpmn(tree, reduce=reduce)
        assert model.problems() == ()
        assert language(model) == want
        assert language(to_petri(model, reduce=False)) == want


@settings(deadline=None)
@given(trees)
def test_bpmn_of_a_tree_folds_back_into_a_tree(oracle: ModuleType, tree: ProcessTree) -> None:
    want = oracle.bounded_language(tree, 5)
    back = to_tree(to_bpmn(tree))
    assert oracle.bounded_language(back, 5) == want
    assert oracle.bounded_language(to_tree(to_bpmn(tree, reduce=False), reduce=False), 5) == want


@settings(deadline=None)
@given(trees)
def test_net_to_bpmn_keeps_the_language(oracle: ModuleType, tree: ProcessTree) -> None:
    # The unreduced net of a tree is free-choice, so it always has a diagram.
    want = oracle.bounded_language(tree, 5)
    net = to_petri(tree, reduce=False)
    model = to_bpmn(net)
    assert model.problems() == ()
    assert language(model) == want == language(net)
    assert oracle.bounded_language(to_tree(model), 5) == want


@settings(deadline=None)
@given(trees)
def test_net_to_bpmn_is_right_or_refuses(oracle: ModuleType, tree: ProcessTree) -> None:
    # Reduction can merge a choice into a synchronization: such a net is converted only
    # when the diagram provably never gets stuck, and refused otherwise.
    net = to_petri(tree)
    try:
        model = to_bpmn(net)
    except ia.ModelError as error:
        refusal = str(error)
        model = None
    if model is None:
        assert "free-choice" in refusal
        return
    assert model.problems() == ()
    assert language(model) == oracle.bounded_language(tree, 5)


def test_a_reduced_net_can_lose_its_diagram() -> None:
    tree = ProcessTree.parse("+('a', *(+('a', tau), tau))")
    assert to_bpmn(to_petri(tree, reduce=False)).problems() == ()
    with pytest.raises(ia.ModelError, match="free-choice"):
        to_bpmn(to_petri(tree))


def test_blocks_become_the_gateways_a_modeler_would_draw() -> None:
    model = to_bpmn(seq("a", xor(par("b", "c"), "e"), "d"))
    assert repr(model) == "BPMN(5 tasks · 4 gateways · 12 flows)"
    assert kinds(model) == ["exclusive", "exclusive", "parallel", "parallel"]
    assert [node.id for node in model.nodes][:2] == ["start", "task1"]
    assert to_bpmn(seq("a", "b")).gateways == ()
    assert to_bpmn(seq("a", "b")).n_flows == 3


def test_silent_steps_become_plain_flows() -> None:
    skip = to_bpmn(seq("a", xor("b", tau()), "c"))
    assert all(node.name for node in skip.tasks)
    assert kinds(skip) == ["exclusive", "exclusive"]
    assert language(skip) == {("a", "b", "c"), ("a", "c")}
    redo = to_bpmn(loop("a", tau()))
    assert all(node.name for node in redo.tasks)
    assert language(redo, 3) == {("a",), ("a", "a"), ("a", "a", "a")}
    nothing = to_bpmn(tau())
    assert (nothing.n_nodes, nothing.n_flows) == (2, 1)
    assert language(nothing) == {()}


def test_nested_blocks_of_one_kind_share_their_gateways() -> None:
    flat = to_bpmn(xor("a", xor("b", xor("c", "d"))))
    assert kinds(flat) == ["exclusive", "exclusive"]
    together = to_bpmn(par("a", par("b", "c")))
    assert kinds(together) == ["parallel", "parallel"]


def test_labels_survive_whatever_they_contain() -> None:
    names = ["주문 접수", 'a "quoted" <tag> & more', " padded ", "τ", "tau"]
    model = to_bpmn(seq(*names[:2], xor(*names[2:])))
    assert set(model.activities) == set(names)
    assert set(to_tree(model).activities) == set(names)


def test_deep_trees_need_no_recursion() -> None:
    tree: ProcessTree = ProcessTree.leaf("x")
    for depth in range(3000):
        tree = (seq, xor, par)[depth % 3](f"a{depth}", tree)
    model = to_bpmn(tree)
    assert len(model.tasks) == 3001
    assert model.problems() == ()
    assert len(to_petri(model, reduce=False).transitions) >= 3001
    assert len(to_tree(model).activities) == 3001


def test_piece_forms_compose() -> None:
    log = ia.EventLog.from_text(L1)
    eager = to_bpmn(ia.discover.inductive(log))
    piped = log | ia.discover.inductive() | to_bpmn()
    assert eager == piped
    assert to_bpmn(eager) is eager
    assert (piped | to_tree()) == to_tree(eager)
    assert to_tree(eager).activities == reduce_tree(ia.discover.inductive(log)).activities


# ---------------------------------------------------------------- DFG -> BPMN


@pytest.mark.parametrize("text", [L1, L2, L5, "a", "ab, b", "aab, ab"])
def test_dfg_to_bpmn_accepts_the_walks_of_the_graph(text: str) -> None:
    dfg = ia.discover.dfg(ia.EventLog.from_text(text))
    model = to_bpmn(dfg)
    assert model.problems() == ()
    assert set(model.activities) == set(dfg.activities)
    assert all(node.kind == "exclusive" for node in model.gateways)
    assert language(model, 6) == language(to_petri(dfg), 6)
    assert to_dfg(model).edges.keys() == dfg.edges.keys()


def test_dfg_gateways_only_where_paths_split_or_meet() -> None:
    line = to_bpmn(ia.discover.dfg(ia.EventLog.from_text("abc*4")))
    assert line.gateways == ()
    model = to_bpmn(ia.discover.dfg(ia.EventLog.from_text(L1)))
    for node in model.gateways:
        assert len(model.incoming(node)) > 1 or len(model.outgoing(node)) > 1
    for node in model.tasks:
        assert (len(model.incoming(node)), len(model.outgoing(node))) == (1, 1)


def test_a_dfg_model_is_usually_not_block_structured() -> None:
    model = to_bpmn(ia.discover.dfg(ia.EventLog.from_text(L2)))
    with pytest.raises(ia.ModelError, match="block-structured"):
        to_tree(model)


def test_an_empty_dfg_is_refused() -> None:
    with pytest.raises(ia.ModelError):
        to_bpmn(ia.DFG())


# ---------------------------------------------------------------- net -> BPMN


@pytest.mark.parametrize("text", [L1, L2, L5])
def test_heuristics_nets_convert(text: str) -> None:
    log = ia.EventLog.from_text(text)
    mined = ia.discover.heuristics(log)
    model = to_bpmn(mined)
    assert model.problems() == ()
    assert language(model, 6) == language(to_petri(mined), 6)


@pytest.mark.parametrize("text", [L2, L5])
def test_free_choice_alpha_nets_convert(text: str) -> None:
    net = ia.discover.alpha(ia.EventLog.from_text(text))
    model = to_bpmn(net)
    assert model.problems() == ()
    assert language(model, 7) == language(net, 7)


def test_a_net_whose_choice_depends_on_another_place_is_refused() -> None:
    net = ia.discover.alpha(ia.EventLog.from_text(L1))
    with pytest.raises(ia.ModelError, match="free-choice") as caught:
        to_bpmn(net)
    assert "can no longer finish" in str(caught.value)
    assert "'p1'" in str(caught.value)


def test_nets_outside_the_workflow_shape_are_refused() -> None:
    weighted = PetriNet()
    weighted.add_place("p")
    weighted.add_place("q")
    weighted.add_transition("t", label="a")
    weighted.add_arc("p", "t", 2)
    weighted.add_arc("t", "q")
    weighted.initial_marking = {"p": 1}
    weighted.final_marking = {"q": 1}
    with pytest.raises(ia.ModelError, match="weight"):
        to_bpmn(weighted)
    unmarked = PetriNet()
    unmarked.add_place("p")
    unmarked.add_place("q")
    unmarked.add_transition("t", label="a")
    unmarked.add_arc("p", "t")
    unmarked.add_arc("t", "q")
    with pytest.raises(ia.ModelError, match="marking"):
        to_bpmn(unmarked)


def test_other_objects_are_refused() -> None:
    with pytest.raises(TypeError, match="to_bpmn"):
        to_bpmn("a model")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="to_tree"):
        to_tree(PetriNet())  # type: ignore[arg-type]


# ---------------------------------------------------------------- BPMN -> net, tree


def test_the_net_of_a_diagram_is_named_after_it() -> None:
    model = to_bpmn(seq("a", xor("b", "c")))
    net = to_petri(model, reduce=False)
    names = {place.name for place in net.places}
    assert {"source", "sink"} <= names
    assert {flow.id for flow in model.flows} <= names
    assert {t.label for t in net.transitions if t.label is not None} == {"a", "b", "c"}
    assert net.initial_marking == ia.Marking(["source"])
    assert net.final_marking == ia.Marking(["sink"])


def test_tasks_merge_and_fork_without_gateways() -> None:
    # Two flows into a task: either starts it. Two flows out of a task: both are taken.
    model = BPMN(
        [
            ("s", "start"),
            ("a", "task", "a"),
            ("b", "task", "b"),
            ("c", "task", "c"),
            ("j", "parallel"),
            ("e", "end"),
        ],
        [("s", "a"), ("a", "b"), ("a", "c"), ("b", "j"), ("c", "j"), ("j", "e")],
    )
    assert language(model) == {("a", "b", "c"), ("a", "c", "b")}
    merge = BPMN(
        [("s", "start"), ("x", "exclusive"), ("a", "task", "a"), ("b", "task", "b"), ("e", "end")],
        [("s", "x"), ("x", "a"), ("x", "b"), ("a", "b"), ("b", "e")],
    )
    assert language(merge) == {("a", "b"), ("b",)}


def test_several_start_and_end_events_are_alternatives() -> None:
    model = BPMN(
        [
            ("s1", "start"),
            ("s2", "start"),
            ("a", "task", "a"),
            ("b", "task", "b"),
            ("e1", "end"),
            ("e2", "end"),
        ],
        [("s1", "a"), ("s2", "b"), ("a", "e1"), ("b", "e2")],
    )
    assert language(model) == {("a",), ("b",)}
    assert to_tree(model) in (xor("a", "b"), xor("b", "a"))


def test_intermediate_events_and_unnamed_tasks_are_silent() -> None:
    model = BPMN(
        [
            ("s", "start"),
            ("a", "task", "a"),
            BPMNNode("wait", "intermediate", "two days", "catch:timer"),
            ("auto", "task"),
            ("b", "task", "b"),
            ("e", "end"),
        ],
        [("s", "a"), ("a", "wait"), ("wait", "auto"), ("auto", "b"), ("b", "e")],
    )
    assert language(model) == {("a", "b")}
    assert to_tree(model) == seq("a", "b")


def test_diagrams_that_cannot_run_are_refused() -> None:
    inclusive = BPMN(
        [("s", "start"), ("g", "inclusive"), ("a", "task", "a"), ("e", "end")],
        [("s", "g"), ("g", "a"), ("g", "e"), ("a", "e")],
    )
    with pytest.raises(ia.ModelError, match="inclusive"):
        to_petri(inclusive)
    with pytest.raises(ia.ModelError, match="start event"):
        to_petri(BPMN([("a", "task", "a"), ("e", "end")], [("a", "e")]))
    with pytest.raises(ia.ModelError, match="outgoing"):
        to_petri(BPMN([("s", "start"), ("a", "task", "a"), ("e", "end")], [("s", "a"), ("s", "e")]))


def test_to_tree_reads_blocks_drawn_by_hand(oracle: ModuleType) -> None:
    model = BPMN(
        [
            ("s", "start"),
            ("a", "task", "a"),
            ("fork", "parallel"),
            ("b", "task", "b"),
            ("c", "task", "c"),
            ("sync", "parallel"),
            ("again", "exclusive"),
            ("redo", "exclusive"),
            ("d", "task", "d"),
            ("f", "task", "f"),
            ("e", "end"),
        ],
        [
            ("s", "a"),
            ("a", "fork"),
            ("fork", "b"),
            ("fork", "c"),
            ("b", "sync"),
            ("c", "sync"),
            ("sync", "again"),
            ("again", "d"),
            ("d", "redo"),
            ("redo", "f"),
            ("f", "again"),
            ("redo", "e"),
        ],
    )
    tree = to_tree(model)
    assert str(tree) in ("->('a', +('b', 'c'), *('d', 'f'))", "->('a', +('c', 'b'), *('d', 'f'))")
    want = oracle.bounded_language(seq("a", par("b", "c"), loop("d", "f")), 7)
    assert oracle.bounded_language(tree, 7) == want == language(model, 7)


def test_to_tree_names_what_is_not_a_block() -> None:
    crossed = BPMN(
        [
            ("s", "start"),
            ("fork", "parallel"),
            ("a", "task", "a"),
            ("b", "task", "b"),
            ("join", "exclusive"),
            ("e", "end"),
        ],
        [("s", "fork"), ("fork", "a"), ("fork", "b"), ("a", "join"), ("b", "join"), ("join", "e")],
    )
    with pytest.raises(ia.ModelError, match="block-structured"):
        to_tree(crossed)
