"""PetriNet, Place, Transition and Marking."""

from __future__ import annotations

import json
import pickle

import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.models import Marking, PetriNet, Place, Transition


def sequence_with_choice() -> PetriNet:
    """start -a-> p -(b | skip)-> end"""
    return PetriNet(
        places=["start", "p", "end"],
        transitions=["a", "b", ("skip", None)],
        arcs=[("start", "a"), ("a", "p"), ("p", "b"), ("p", "skip"), ("b", "end"), ("skip", "end")],
        initial_marking=["start"],
        final_marking=["end"],
    )


def parallel() -> PetriNet:
    """i -split-> (p1 -a-> q1 | p2 -b-> q2) -join-> o, split and join silent."""
    net = PetriNet(name="and")
    for place in ("i", "p1", "p2", "q1", "q2", "o"):
        net.add_place(place)
    net.add_transition("split", label=None)
    net.add_transition("join", label=None)
    net.add_transition("a")
    net.add_transition("t_b", label="b")
    for src, dst in [("i", "split"), ("split", "p1"), ("split", "p2"), ("p1", "a"), ("p2", "t_b"),
                     ("a", "q1"), ("t_b", "q2"), ("q1", "join"), ("q2", "join"), ("join", "o")]:  # fmt: skip
        net.add_arc(src, dst)
    net.initial_marking = Marking(["i"])
    net.final_marking = ["o"]  # type: ignore[assignment]
    return net


# ---------------------------------------------------------------------- nodes and markings


def test_nodes() -> None:
    assert Place("p") == Place("p")
    assert hash(Place("p")) == hash(Place("p"))
    assert Place("p") != Transition("p")
    t = Transition("t1", "pay")
    assert (t.name, t.label, t.is_silent) == ("t1", "pay", False)
    assert Transition("tau").is_silent
    assert Transition("t", "a") != Transition("t", "b")
    assert repr(Transition("a", "a")) == "Transition('a')"
    assert repr(t) == "Transition('t1', label='pay')"
    assert repr(Transition("s")) == "Transition('s', label=None)"
    with pytest.raises(AttributeError):
        t.label = "x"  # type: ignore[misc]


def test_marking_is_an_immutable_multiset() -> None:
    m = Marking(["p1", "p1", Place("p2")])
    assert dict(m) == {Place("p1"): 2, Place("p2"): 1}
    assert (m["p1"], m[Place("p2")], m["elsewhere"], m.total, len(m)) == (2, 1, 0, 3, 2)
    assert "p1" in m
    assert Place("p1") in m
    assert "zz" not in m
    assert 3 not in m
    assert m == Marking({"p2": 1, "p1": 2}) == Marking({Place("p1"): 2, "p2": 1, "p3": 0})
    assert hash(m) == hash(Marking({"p2": 1, "p1": 2}))
    assert len({m, Marking({"p2": 1, "p1": 2})}) == 1
    assert m != Marking(["p1"])
    assert (m == {"p1": 2}) is False
    assert Marking() == Marking({}) == Marking([])
    assert not Marking()
    assert repr(m) == "Marking({p1: 2, p2: 1})"
    assert m.to_dict() == {"p1": 2, "p2": 1}
    assert pickle.loads(pickle.dumps(m)) == m
    with pytest.raises(TypeError):
        m["p1"] = 5  # type: ignore[index]
    for bad in ({"p": -1}, {"p": 1.5}, {"p": True}, "p", Place("p"), [1]):
        with pytest.raises(ia.ModelError):
            Marking(bad)  # type: ignore[arg-type]


def test_marking_arithmetic() -> None:
    m = Marking({"p1": 2, "p2": 1})
    assert m + Marking(["p3", "p1"]) == Marking({"p1": 3, "p2": 1, "p3": 1})
    assert m - Marking(["p1"]) == Marking({"p1": 1, "p2": 1})
    assert m - m == Marking()
    assert Marking(["p1"]) <= m
    assert m >= Marking(["p1"])
    assert not Marking(["p3"]) <= m
    assert not m <= Marking(["p1"])
    assert Marking() <= m
    with pytest.raises(ia.ModelError, match="not enough tokens"):
        m - Marking({"p2": 2})
    assert m == Marking({"p1": 2, "p2": 1})  # operands are untouched


markings = st.dictionaries(st.sampled_from(["p", "q", "r"]), st.integers(0, 3)).map(Marking)


@given(markings, markings, markings)
def test_marking_laws(a: Marking, b: Marking, c: Marking) -> None:
    assert a + b == b + a
    assert (a + b) + c == a + (b + c)
    assert a + Marking() == a
    assert (a + b) - b == a
    assert a <= a + b
    assert (a + b).total == a.total + b.total
    assert (a <= b) == all(a[p] <= b[p] for p in a)
    assert (a == b) == (a <= b and b <= a)
    assert hash(a + b) == hash(b + a)


# ---------------------------------------------------------------------- structure


def test_construction_and_structure() -> None:
    net = sequence_with_choice()
    assert [p.name for p in net.places] == ["end", "p", "start"]
    assert [t.name for t in net.transitions] == ["a", "b", "skip"]
    assert net.visible_transitions == (Transition("a", "a"), Transition("b", "b"))
    assert net.silent_transitions == (Transition("skip"),)
    assert net.labels == ("a", "b")
    assert len(net.arcs) == 6
    assert net.arcs[Place("start"), Transition("a", "a")] == 1
    assert net.place("p") == Place("p")
    assert net.transition("skip") == Transition("skip")
    assert net.preset("a") == {Place("start"): 1}
    assert net.postset("a") == {Place("p"): 1}
    assert net.preset("p") == {Transition("a", "a"): 1}
    assert net.postset(Place("p")) == {Transition("b", "b"): 1, Transition("skip"): 1}
    assert net.preset("start") == {}
    assert net.initial_marking == Marking(["start"])
    assert net.final_marking == Marking(["end"])
    assert repr(net) == "PetriNet(3 places · 3 transitions (1 silent) · 6 arcs)"
    assert repr(parallel()).startswith("PetriNet('and': 6 places")
    assert repr(PetriNet()) == "PetriNet(0 places · 0 transitions · 0 arcs)"
    assert (
        repr(PetriNet(places=["p"], transitions=["t"], arcs=[("p", "t")]))
        == "PetriNet(1 place · 1 transition · 1 arc)"
    )


def test_building_errors() -> None:
    net = sequence_with_choice()
    with pytest.raises(ia.ModelError, match="already has a node named 'a'"):
        net.add_place("a")
    with pytest.raises(ia.ModelError, match="already has a node named 'p'"):
        net.add_transition("p")
    with pytest.raises(ia.ModelError, match="must connect a place and a transition"):
        net.add_arc("start", "p")
    with pytest.raises(ia.ModelError, match="must connect a place and a transition"):
        net.add_arc("a", "b")
    with pytest.raises(ia.ModelError, match="no node 'zz'"):
        net.add_arc("zz", "a")
    with pytest.raises(ia.ModelError, match="not part of this net"):
        net.add_arc(Transition("a", "other label"), "p")
    for weight in (0, -1, 1.5, True):
        with pytest.raises(ia.ModelError, match="positive int"):
            net.add_arc("start", "a", weight)  # type: ignore[arg-type]
    with pytest.raises(ia.ModelError, match="non-empty str"):
        net.add_place("")
    with pytest.raises(ia.ModelError, match="is a transition, not a place"):
        net.place("a")
    with pytest.raises(ia.ModelError, match="is a place, not a transition"):
        net.transition("p")
    with pytest.raises(ia.ModelError, match="not in the net"):
        net.initial_marking = ["nowhere"]  # type: ignore[assignment]
    with pytest.raises(ia.ModelError, match="no arc"):
        net.remove_arc("a", "start")
    with pytest.raises(TypeError):
        net.arcs[Place("x"), Transition("y")] = 1  # type: ignore[index]


def test_mutation_and_copy() -> None:
    net = sequence_with_choice()
    clone = net.copy()
    assert clone == net
    assert clone is not net
    clone.add_place("extra")
    assert clone != net
    assert "extra" not in [p.name for p in net.places]  # the copy is independent
    clone.remove_place("extra")
    assert clone == net
    clone.remove_transition("skip")
    assert [t.name for t in clone.transitions] == ["a", "b"]
    assert len(clone.arcs) == 4
    assert clone.postset("p") == {Transition("b", "b"): 1}
    clone.remove_arc("p", "b")
    assert clone.postset("p") == {}
    clone.remove_place("start")
    assert clone.initial_marking == Marking()  # tokens of a removed place vanish
    assert clone.preset("a") == {}
    net.add_arc("start", "a", 3)  # re-adding replaces the weight
    assert net.arcs[Place("start"), Transition("a", "a")] == 3
    assert len(net.arcs) == 6
    added = net.add_transition(Transition("t9", "z"))
    assert added == net.transition("t9") == Transition("t9", "z")
    assert net.add_place(Place("p9")) == Place("p9")


# ---------------------------------------------------------------------- semantics


def test_firing_rules() -> None:
    net = sequence_with_choice()
    m0 = net.initial_marking
    assert net.enabled() == net.enabled(m0) == (Transition("a", "a"),)
    assert net.is_enabled("a")
    assert not net.is_enabled("b")
    m1 = net.fire(m0, "a")
    assert m1 == Marking(["p"])
    assert m0 == Marking(["start"])  # firing never mutates a marking
    assert [t.name for t in net.enabled(m1)] == ["b", "skip"]
    assert net.is_enabled("skip", m1)
    m2 = net.fire(m1, Transition("skip"))
    assert m2 == net.fire(m1, "b") == net.final_marking
    assert net.is_final(m2)
    assert not net.is_final(m1)
    assert net.enabled(m2) == ()
    with pytest.raises(
        ia.ModelError,
        match=r"transition 'b' is not enabled in Marking\(\{start: 1\}\).*place 'p' holds 0 of the 1",
    ):
        net.fire(m0, "b")
    with pytest.raises(ia.ModelError, match="no node 'zz'"):
        net.fire(m0, "zz")
    with pytest.raises(ia.ModelError, match="is a place"):
        net.fire(m0, "p")
    assert net.fire(["start"], "a") == m1  # anything Marking() accepts
    assert net.enabled({"p": 1}) == net.enabled(m1)


def test_concurrency_and_synchronization() -> None:
    net = parallel()
    m = net.fire(net.initial_marking, "split")
    assert m == Marking(["p1", "p2"])
    assert [t.name for t in net.enabled(m)] == ["a", "t_b"]
    after_a = net.fire(m, "a")
    assert after_a == Marking(["q1", "p2"])
    assert not net.is_enabled("join", after_a)  # a join needs both tokens
    both = net.fire(after_a, "t_b")
    assert both == net.fire(net.fire(m, "t_b"), "a")  # interleavings commute
    assert net.is_final(net.fire(both, "join"))


def test_arc_weights() -> None:
    net = PetriNet(places=["in", "out"], transitions=["t"], arcs=[("in", "t", 2), ("t", "out", 3)])
    assert not net.is_enabled("t", ["in"])
    assert net.enabled({"in": 1}) == ()
    with pytest.raises(ia.ModelError, match="holds 1 of the 2 tokens"):
        net.fire({"in": 1}, "t")
    assert net.fire({"in": 2}, "t") == Marking({"out": 3})
    assert net.fire({"in": 5, "out": 1}, "t") == Marking({"in": 3, "out": 4})
    assert net.preset("t") == {Place("in"): 2}
    assert net.postset("t") == {Place("out"): 3}


def test_source_transitions_and_self_loops() -> None:
    net = PetriNet(
        places=["p"], transitions=["gen", "loop"], arcs=[("gen", "p"), ("p", "loop"), ("loop", "p")]
    )
    assert [t.name for t in net.enabled(Marking())] == ["gen"]  # no input places: always enabled
    one = net.fire(Marking(), "gen")
    assert one == Marking(["p"])
    assert net.fire(one, "loop") == one
    assert net.fire(one, "gen") == Marking({"p": 2})


def random_walks(net: PetriNet, steps: int = 30) -> None:
    """Firing an enabled transition changes tokens exactly by postset minus preset."""
    marking = net.initial_marking
    for i in range(steps):
        enabled = net.enabled(marking)
        for t in net.transitions:
            assert (t in enabled) == net.is_enabled(t, marking)
            if t not in enabled:
                with pytest.raises(ia.ModelError):
                    net.fire(marking, t)
        if not enabled:
            break
        t = enabled[i % len(enabled)]
        after = net.fire(marking, t)
        pre, post = Marking(net.preset(t)), Marking(net.postset(t))
        assert after == marking - pre + post
        assert after.total == marking.total - pre.total + post.total
        marking = after


def test_token_game_invariants() -> None:
    for net in (sequence_with_choice(), parallel()):
        random_walks(net)


def test_is_workflow_net() -> None:
    assert sequence_with_choice().is_workflow_net()
    assert parallel().is_workflow_net()
    assert not PetriNet().is_workflow_net()
    two_sources = sequence_with_choice()
    two_sources.add_place("other")
    two_sources.add_arc("other", "a")
    assert not two_sources.is_workflow_net()
    dangling = sequence_with_choice()
    dangling.add_transition("island")
    assert not dangling.is_workflow_net()  # a node off every source-sink path
    dead_end = sequence_with_choice()
    dead_end.add_transition("sink_t")
    dead_end.add_arc("p", "sink_t")
    assert not dead_end.is_workflow_net()  # reachable from the source, cannot reach the sink
    no_sink = PetriNet(places=["p"], transitions=["t"], arcs=[("p", "t"), ("t", "p")])
    assert not no_sink.is_workflow_net()
    assert PetriNet(places=["only"]).is_workflow_net()  # the degenerate one-place net


# ---------------------------------------------------------------------- identity


def test_structural_equality() -> None:
    assert sequence_with_choice() == sequence_with_choice()
    relabeled = sequence_with_choice()
    relabeled.remove_transition("b")
    relabeled.add_transition("b", label="other")
    relabeled.add_arc("p", "b")
    relabeled.add_arc("b", "end")
    assert relabeled != sequence_with_choice()
    weighted = sequence_with_choice()
    weighted.add_arc("start", "a", 2)
    assert weighted != sequence_with_choice()
    marked = sequence_with_choice()
    marked.final_marking = Marking()
    assert marked != sequence_with_choice()
    named = sequence_with_choice()
    named.name = "whatever"
    assert named == sequence_with_choice()  # the name is not structure
    assert (sequence_with_choice() == "net") is False
    with pytest.raises(TypeError):
        hash(sequence_with_choice())


def test_serialization() -> None:
    for net in (sequence_with_choice(), parallel(), PetriNet()):
        data = net.to_dict()
        assert data["type"] == "PetriNet"
        restored = PetriNet.from_dict(json.loads(json.dumps(data)))
        assert restored == net
        assert restored.name == net.name
        assert restored.to_dict() == data
        clone = pickle.loads(pickle.dumps(net))
        assert clone == net
        assert clone.enabled() == net.enabled()
    weighted = PetriNet(
        places=["p"], transitions=[("t", "결제")], arcs=[("p", "t", 4)], initial_marking={"p": 4}
    )
    assert PetriNet.from_dict(weighted.to_dict()) == weighted
    assert weighted.to_dict()["arcs"] == [["p", "t", 4]]
    assert weighted.to_dict()["initial_marking"] == {"p": 4}


def test_plot_is_declared_but_not_available_yet() -> None:
    import importlib.util

    if importlib.util.find_spec("intarsia.plot") is not None:
        pytest.skip("intarsia.plot exists")
    with pytest.raises(
        ia.FeatureNotAvailableError, match=r"PetriNet.plot\(\) needs intarsia.plot.petri_net\(\)"
    ):
        sequence_with_choice().plot()
    assert sequence_with_choice()._repr_svg_() is None
