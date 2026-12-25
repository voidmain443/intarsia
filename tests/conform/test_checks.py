"""Footprint conformance, DFG conformance and soundness."""

from __future__ import annotations

import itertools
import math
import pickle

import numpy as np
import pytest
from hypothesis import given

import intarsia as ia
from intarsia.conform import dfg_conformance, footprint_conformance, soundness
from intarsia.testing import strategies as ist

# ---------------------------------------------------------------------- footprints


def test_footprint_conformance_by_hand() -> None:
    log = ia.datasets.simple("L1")  # abcd, acbd, aed
    same = footprint_conformance(log, model=ia.seq("a", ia.xor(ia.par("b", "c"), "e"), "d"))
    assert same.fitness == 1.0
    assert same.n_differences == 0
    assert same.table().n_rows == 0
    assert float(same) == 1.0

    # the model puts b strictly before c: (b, c) and (c, b) change from parallel to
    # causal, and c can no longer follow a nor b precede d
    result = log | footprint_conformance(model=ia.seq("a", ia.xor(ia.seq("b", "c"), "e"), "d"))
    cells = {(row["a"], row["b"]): (row["log"], row["model"]) for row in result.table().rows()}
    assert cells == {
        ("a", "c"): ("→", "#"),
        ("c", "a"): ("←", "#"),
        ("b", "c"): ("∥", "→"),
        ("c", "b"): ("∥", "←"),
        ("b", "d"): ("→", "#"),
        ("d", "b"): ("←", "#"),
    }
    assert result.n_differences == 6
    assert result.fitness == pytest.approx(1 - 6 / 25)
    assert repr(result) == "FootprintConformance(0.7600 · 6 of 25 cells differ)"
    assert result.activities == ("a", "b", "c", "d", "e")


def test_footprint_conformance_with_different_alphabets() -> None:
    # the model knows z, the log knows x: both count as "#" on the side that lacks them
    result = footprint_conformance(ia.EventLog.from_text("ax"), model=ia.seq("a", "z"))
    assert result.activities == ("a", "x", "z")
    cells = {(row["a"], row["b"]): (row["log"], row["model"]) for row in result.table().rows()}
    assert cells == {
        ("a", "x"): ("→", "#"),
        ("x", "a"): ("←", "#"),
        ("a", "z"): ("#", "→"),
        ("z", "a"): ("#", "←"),
    }
    assert result.fitness == pytest.approx(1 - 4 / 9)


def test_footprint_conformance_accepts_logs_footprints_and_every_model() -> None:
    log = ia.datasets.simple("L2")
    assert footprint_conformance(log, model=log).fitness == 1.0
    assert footprint_conformance(log, model=ia.discover.footprints(log)).fitness == 1.0
    assert footprint_conformance(log, model=ia.discover.dfg(log)).fitness == 1.0
    assert footprint_conformance(log, model=ia.discover.alpha(log)).fitness == 1.0
    assert 0 < footprint_conformance(log, model=ia.discover.heuristics(log)).fitness <= 1.0
    empty = footprint_conformance(ia.EventLog.from_traces([]), model=ia.EventLog.from_traces([]))
    assert empty.fitness == 1.0
    assert empty.activities == ()
    nothing = footprint_conformance(ia.EventLog.from_traces([]), model=ia.seq("a", "b"))
    assert nothing.fitness == pytest.approx(1 - 2 / 4)


@given(ist.event_logs(min_cases=1, max_cases=6))
def test_footprint_conformance_with_own_dfg_is_perfect(log: ia.EventLog) -> None:
    assert footprint_conformance(log, model=ia.discover.dfg(log)).fitness == 1.0
    other = footprint_conformance(log, model=ia.loop(ia.tau(), *log.activities))
    assert 0.0 <= other.fitness <= 1.0
    assert other.n_differences == other.table().n_rows


# ---------------------------------------------------------------------- DFG conformance


def test_dfg_conformance_by_hand() -> None:
    reference = ia.discover.dfg(ia.EventLog.from_text("abcd*3, acbd*2"))
    log = ia.EventLog.from_traces(
        ["abcd", "acbd", "abd", "bcd", "abcda", "adad", "x"], case_ids=list("ABCDEFG")
    )
    result = dfg_conformance(log, model=reference)
    table = result.table()
    assert table.columns == ("case_id", "fitting", "bad_start", "bad_end", "bad_edges")
    assert table["fitting"].tolist() == [True, True, True, False, False, False, False]
    assert table["bad_start"].tolist() == [False, False, False, True, False, False, True]
    assert table["bad_end"].tolist() == [False, False, False, False, True, False, True]
    assert table["bad_edges"].tolist() == [0, 0, 0, 0, 1, 3, 0]
    assert result.fitness == pytest.approx(3 / 7)
    assert result.fitting.tolist() == table["fitting"].tolist()
    violations = result.violations().to_records()
    assert violations[0] == {
        "kind": "edge",
        "source": "a",
        "target": "d",
        "occurrences": 2,
        "cases": 1,
    }
    assert {
        "kind": "edge",
        "source": "d",
        "target": "a",
        "occurrences": 2,
        "cases": 2,
    } in violations
    assert {
        "kind": "start",
        "source": None,
        "target": "b",
        "occurrences": 1,
        "cases": 1,
    } in violations
    assert {
        "kind": "start",
        "source": None,
        "target": "x",
        "occurrences": 1,
        "cases": 1,
    } in violations
    assert {
        "kind": "end",
        "source": "a",
        "target": None,
        "occurrences": 1,
        "cases": 1,
    } in violations
    assert {
        "kind": "end",
        "source": "x",
        "target": None,
        "occurrences": 1,
        "cases": 1,
    } in violations
    assert len(violations) == 6
    assert repr(result) == "DFGConformance(7 cases · 3 fitting (42.9%) · 6 kinds of violation)"
    again = pickle.loads(pickle.dumps(result))
    assert again.table() == table


def test_dfg_conformance_edge_cases() -> None:
    reference = ia.discover.dfg(ia.EventLog.from_text("ab"))
    empty = dfg_conformance(ia.EventLog.from_traces([]), model=reference)
    assert empty.n_cases == 0
    assert math.isnan(empty.fitness)
    assert empty.table().n_rows == 0
    assert empty.violations().columns == ("kind", "source", "target", "occurrences", "cases")
    assert repr(empty) == "DFGConformance(0 cases)"
    with pytest.raises(ia.PieceError, match="needs model= to be a DFG"):
        dfg_conformance(ia.EventLog.from_text("ab"), model=ia.seq("a", "b"))  # type: ignore[arg-type]
    # a graph without any activity allows nothing
    nothing = dfg_conformance(ia.EventLog.from_text("ab, a"), model=ia.DFG())
    assert nothing.fitness == 0.0
    hangul = ia.discover.dfg(ia.EventLog.from_text("접수 심사 종료"))
    result = ia.EventLog.from_text("접수 심사 종료, 접수 종료") | dfg_conformance(model=hangul)
    assert result.fitting.tolist() == [True, False]
    assert result.violations().row(0)["source"] == "접수"


@given(ist.event_logs(max_cases=8))
def test_dfg_conformance_agrees_with_a_plain_loop(log: ia.EventLog) -> None:
    half = log.head(max(log.n_cases // 2, 1)) if log.n_cases else log
    reference = ia.discover.dfg(half)
    result = dfg_conformance(log, model=reference)
    expected = [
        trace[0] in reference.start_activities
        and trace[-1] in reference.end_activities
        and all(pair in reference.edges for pair in itertools.pairwise(trace))
        for trace in log.to_traces()
    ]
    assert result.fitting.tolist() == expected
    assert dfg_conformance(log, model=ia.discover.dfg(log)).fitting.all()
    assert int(result.violations()["occurrences"].sum()) == int(
        result.bad_edges.sum() + result.bad_start.sum() + result.bad_end.sum()
    )


def test_dfg_conformance_is_vectorized_enough_for_big_logs() -> None:
    rng = np.random.default_rng(0)
    traces = [tuple("abcde"[k] for k in rng.integers(0, 5, size=10)) for _ in range(2_000)]
    log = ia.EventLog.from_traces(traces * 25)  # 500,000 events
    reference = ia.discover.dfg(ia.EventLog.from_traces(traces[:20]))
    result = dfg_conformance(log, model=reference)
    assert result.n_cases == 50_000
    assert 0 <= result.fitness <= 1


# ---------------------------------------------------------------------- soundness


def net_from(arcs: list[tuple[str, str]], places: list[str], transitions: list[str]) -> ia.PetriNet:
    return ia.PetriNet(places, transitions, arcs, initial_marking=["i"], final_marking=["o"])


def test_sound_nets() -> None:
    for tree in (
        ia.seq("a", ia.par("b", "c"), "d"),
        ia.loop("a", "b"),
        ia.xor("a", ia.seq("b", ia.xor("c", ia.tau()))),
    ):
        for reduce in (True, False):
            result = soundness(ia.convert.to_petri(tree, reduce=reduce))
            assert result.sound, (str(tree), result)
            assert bool(result)
            assert result.workflow_net
            assert result.bounded
            assert result.option_to_complete
            assert result.proper_completion
            assert result.no_dead_transitions
            assert result.stuck_marking is None
            assert result.dead_transitions == ()
            assert result.deadlocks == ()
    result = ia.seq("a", ia.par("b", "c")) | soundness()
    assert repr(result) == "Soundness(sound · 6 states)"
    assert result.table()["holds"].tolist() == [True] * 5


def test_deadlock_xor_split_and_join() -> None:
    # a or b is chosen, but c needs both: the classic deadlock
    net = net_from(
        [("i", "a"), ("a", "p"), ("i", "b"), ("b", "q"), ("p", "c"), ("q", "c"), ("c", "o")],
        ["i", "p", "q", "o"],
        ["a", "b", "c"],
    )
    result = soundness(net)
    assert not result.sound
    assert not result
    assert result.workflow_net
    assert result.bounded
    assert result.option_to_complete is False
    assert result.proper_completion is True
    assert result.no_dead_transitions is False
    assert result.dead_transitions == ("c",)
    assert result.stuck_marking == ia.Marking(["p"])
    assert set(result.deadlocks) == {ia.Marking(["p"]), ia.Marking(["q"])}
    assert repr(result) == "Soundness(not sound · not option to complete · not no dead transitions)"
    rows = {row["property"]: row for row in result.table().rows()}
    assert rows["option to complete"]["witness"] == "Marking({p: 1})"
    assert rows["no dead transitions"]["witness"] == "c"
    assert rows["bounded"]["holds"] is True


def test_improper_completion_and_split_xor_join() -> None:
    # a starts two branches, each of which puts a token in the sink
    net = net_from(
        [("i", "a"), ("a", "p"), ("a", "q"), ("p", "b"), ("b", "o"), ("q", "c"), ("c", "o")],
        ["i", "p", "q", "o"],
        ["a", "b", "c"],
    )
    result = soundness(net)
    assert not result.sound
    assert result.proper_completion is False
    assert result.improper_marking in {
        ia.Marking(["o", "q"]),
        ia.Marking(["o", "p"]),
        ia.Marking(["o", "o"]),
    }
    assert result.option_to_complete is False  # exactly one token in o is never reached
    assert result.no_dead_transitions is True
    assert result.deadlocks == (ia.Marking(["o", "o"]),)


def test_livelock_and_dead_transition() -> None:
    # after a the net loops between p and q forever; d is unreachable because r never fills
    net = net_from(
        [
            ("i", "a"),
            ("a", "p"),
            ("p", "b"),
            ("b", "q"),
            ("q", "c"),
            ("c", "p"),
            ("r", "d"),
            ("d", "o"),
        ],
        ["i", "p", "q", "r", "o"],
        ["a", "b", "c", "d"],
    )
    result = soundness(net)
    assert not result.sound
    assert result.workflow_net is False  # r has no producer, so it is a second source place
    assert result.bounded is True
    assert result.option_to_complete is False
    assert result.deadlocks == ()  # a livelock, not a deadlock
    assert result.stuck_marking == ia.Marking(["i"])
    assert result.dead_transitions == ("d",)


def test_unbounded_net_gives_a_covering_witness() -> None:
    # b puts the token back and adds one to q each time
    net = net_from(
        [
            ("i", "a"),
            ("a", "p"),
            ("p", "b"),
            ("b", "p"),
            ("b", "q"),
            ("p", "c"),
            ("q", "c"),
            ("c", "o"),
        ],
        ["i", "p", "q", "o"],
        ["a", "b", "c"],
    )
    result = soundness(net, max_states=200)
    assert not result.sound
    assert result.bounded is False
    assert result.option_to_complete is None
    assert result.proper_completion is None
    assert result.no_dead_transitions is None
    assert result.unbounded_witness is not None
    smaller, larger = result.unbounded_witness
    assert smaller <= larger
    assert smaller != larger
    assert (smaller, larger) == (ia.Marking(["p"]), ia.Marking(["p", "q"]))
    assert repr(result).startswith(
        "Soundness(not sound · not bounded · unknown: option to complete"
    )
    assert result.table().row(1)["witness"] == "Marking({p: 1}) < Marking({p: 1, q: 1})"


def test_exploration_limit_without_proof_is_reported_as_unknown() -> None:
    net = ia.convert.to_petri(ia.par(*"abcdefgh"))  # 2^8 markings and more, but bounded
    result = soundness(net, max_states=20)
    assert not result.sound
    assert result.bounded is None
    assert result.unbounded_witness is None
    assert result.option_to_complete is None
    assert soundness(net).sound
    with pytest.raises(ia.OptionError, match="max_states"):
        soundness(net, max_states=0)
    with pytest.raises((ia.ModelError, ia.PieceError)):
        soundness("net")  # type: ignore[arg-type]


def test_not_a_workflow_net_and_default_markings() -> None:
    # a workflow net whose markings were never set: source and sink are assumed
    net = ia.PetriNet(["start", "end"], ["a"], [("start", "a"), ("a", "end")])
    before = net.copy()
    assert soundness(net).sound
    assert net == before  # the caller's net is untouched
    # two sink places: not a workflow net, even though it always completes
    two = ia.PetriNet(
        ["i", "o", "extra"],
        ["a"],
        [("i", "a"), ("a", "o"), ("a", "extra")],
        initial_marking=["i"],
        final_marking=["o", "extra"],
    )
    result = soundness(two)
    assert result.workflow_net is False
    assert not result.sound
    assert result.option_to_complete
    assert result.proper_completion
    assert repr(result) == "Soundness(not sound · not workflow net)"


def test_alpha_miner_results_on_the_toy_logs() -> None:
    # the alpha algorithm rediscovers a sound workflow net for each of the five toy logs
    for name in ("L1", "L2", "L3", "L4", "L5"):
        result = soundness(ia.discover.alpha(ia.datasets.simple(name)))
        assert result.sound, (name, result)
    # on the request-handling log the alpha net is not sound; inductive results always are
    log = ia.datasets.request_handling()
    alpha = soundness(ia.discover.alpha(log))
    assert not alpha.sound
    assert alpha.option_to_complete is False
    assert alpha.stuck_marking is not None
    assert soundness(ia.discover.inductive(log)).sound
    assert soundness(ia.discover.dfg(log)).sound


@given(ist.process_trees(max_leaves=5))
def test_process_trees_convert_to_sound_nets(tree: ia.ProcessTree) -> None:
    assert soundness(tree, max_states=5_000).sound
