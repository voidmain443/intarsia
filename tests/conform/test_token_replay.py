"""Token replay: hand-computed counts on small nets, diagnostics, edge cases."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import intarsia as ia
from intarsia.conform import token_replay
from intarsia.testing import strategies as ist

# replay on duplicate labels is tested on purpose; the warning has a test of its own
pytestmark = pytest.mark.filterwarnings("ignore::intarsia.conform.InexactReplayWarning")


def counts(result: ia.conform.TokenReplay) -> dict[tuple[str, ...], tuple[int, int, int, int]]:
    return {
        variant: (int(p), int(c), int(m), int(r))
        for variant, p, c, m, r in zip(
            result.variants,
            result.produced,
            result.consumed,
            result.missing,
            result.remaining,
            strict=True,
        )
    }


def fitness_of(p: int, c: int, m: int, r: int) -> float:
    return 0.5 * (1 - m / c) + 0.5 * (1 - r / p)


@pytest.fixture
def parallel_net() -> ia.PetriNet:
    """``a``, then ``b`` and ``c`` in parallel, then ``d``."""
    return ia.PetriNet(
        ["i", "p1", "p2", "p3", "p4", "o"],
        ["a", "b", "c", "d"],
        [
            ("i", "a"),
            ("a", "p1"),
            ("a", "p2"),
            ("p1", "b"),
            ("p2", "c"),
            ("b", "p3"),
            ("c", "p4"),
            ("p3", "d"),
            ("p4", "d"),
            ("d", "o"),
        ],
        initial_marking=["i"],
        final_marking=["o"],
    )


def test_hand_computed_counts_on_a_parallel_net(parallel_net: ia.PetriNet) -> None:
    log = ia.EventLog.from_text("abcd*3, acbd, abd, abcbd, d")
    result = token_replay(log, model=parallel_net)
    got = counts(result)
    # a: -1 +2 · b: -1 +1 · c: -1 +1 · d: -2 +1 · start: +1 · end: -1
    assert got["a", "b", "c", "d"] == (6, 6, 0, 0)
    assert got["a", "c", "b", "d"] == (6, 6, 0, 0)
    # d fires without the token of p4 (missing 1); the token for c stays in p2 (remaining 1)
    assert got["a", "b", "d"] == (5, 5, 1, 1)
    # the second b lacks its token in p1 (missing 1) and leaves a second one in p3
    assert got["a", "b", "c", "b", "d"] == (7, 7, 1, 1)
    # d alone: both inputs missing, the start token is never used
    assert got[("d",)] == (2, 3, 2, 1)

    by_variant = dict(zip(result.variants, result.trace_fitness.tolist(), strict=True))
    assert by_variant["a", "b", "d"] == pytest.approx(fitness_of(5, 5, 1, 1)) == 0.8
    assert by_variant[("d",)] == pytest.approx(0.5 * (1 - 2 / 3) + 0.5 * (1 - 1 / 2))
    assert by_variant["a", "b", "c", "d"] == 1.0

    totals = result.totals
    assert totals == {"produced": 38, "consumed": 39, "missing": 4, "remaining": 3}
    assert result.fitness == pytest.approx(fitness_of(38, 39, 4, 3))
    assert result.fitting.tolist() == [True, True, True, True, False, False, False]
    assert result.share_fitting == pytest.approx(4 / 7)


def test_per_place_and_per_transition_diagnostics(parallel_net: ia.PetriNet) -> None:
    log = ia.EventLog.from_text("abcd*3, acbd, abd, abcbd, d")
    result = token_replay(log, model=parallel_net)
    places = {row["place"]: row for row in result.places().rows()}
    assert (places["p4"]["missing"], places["p4"]["remaining"]) == (2, 0)  # abd and d
    assert (places["p3"]["missing"], places["p3"]["remaining"]) == (1, 1)  # d; abcbd
    assert (places["p1"]["missing"], places["p2"]["remaining"]) == (1, 1)
    assert (places["i"]["remaining"], places["o"]["missing"]) == (1, 0)
    # token conservation per place: produced + missing == consumed + remaining
    table = result.places()
    assert (table["produced"] + table["missing"] == table["consumed"] + table["remaining"]).all()
    assert int(table["missing"].sum()) == result.totals["missing"]
    assert int(table["remaining"].sum()) == result.totals["remaining"]
    assert int(table["produced"].sum()) == result.totals["produced"]

    transitions = {row["transition"]: row for row in result.transitions().rows()}
    assert transitions["a"]["fired"] == 6
    assert transitions["b"]["fired"] == 7
    assert transitions["b"]["forced"] == 1
    assert transitions["d"]["fired"] == 7
    assert transitions["d"]["forced"] == 2
    assert result.transitions().row(0)["transition"] == "d"  # most forced first


def test_case_table_broadcasts_variants(parallel_net: ia.PetriNet) -> None:
    log = ia.EventLog.from_traces(["abd", "abcd", "abd"], case_ids=["z", "m", "a"])
    table = token_replay(log, model=parallel_net).table()
    assert table.columns == (
        "case_id",
        "produced",
        "consumed",
        "missing",
        "remaining",
        "fitness",
        "fitting",
    )
    assert table["case_id"].tolist() == ["a", "m", "z"]
    assert table["missing"].tolist() == [1, 0, 1]
    assert table["fitting"].tolist() == [False, True, False]
    assert table["fitness"].tolist() == pytest.approx([0.8, 1.0, 0.8])


@pytest.fixture
def silent_net() -> ia.PetriNet:
    """``a``, then ``b`` or a silent skip, then ``c``."""
    net = ia.PetriNet(
        ["i", "p1", "p2", "o"],
        ["a", "b", "c"],
        [("i", "a"), ("a", "p1"), ("p1", "b"), ("b", "p2"), ("p2", "c"), ("c", "o")],
        initial_marking=["i"],
        final_marking=["o"],
    )
    net.add_transition("skip", label=None)
    net.add_arc("p1", "skip")
    net.add_arc("skip", "p2")
    return net


def test_silent_transitions_fire_when_needed(silent_net: ia.PetriNet) -> None:
    result = token_replay(ia.EventLog.from_text("abc, ac, bc, a"), model=silent_net)
    got = counts(result)
    assert got["a", "b", "c"] == (4, 4, 0, 0)
    # the skip fires between a and c: it produces and consumes one token like b would
    assert got["a", "c"] == (4, 4, 0, 0)
    # b is forced (p1 missing); the start token remains
    assert got["b", "c"] == (3, 3, 1, 1)
    # after a, firing the skip would not bring the marking closer to the final one, so
    # nothing silent fires: the sink token is missing and the token of p1 remains
    assert got[("a",)] == (2, 2, 1, 1)
    fired = {row["transition"]: row["fired"] for row in result.transitions().rows()}
    assert fired["skip"] == 1


def test_silent_closure_at_the_end_of_a_case() -> None:
    # a, then optionally b; the model needs a silent step to finish after a
    tree = ia.seq("a", ia.xor("b", ia.tau()))
    for reduce in (True, False):
        net = ia.convert.to_petri(tree, reduce=reduce)
        result = token_replay(ia.EventLog.from_text("a, ab"), model=net)
        assert result.fitness == 1.0
        assert result.missing.tolist() == [0, 0]
        assert result.remaining.tolist() == [0, 0]


@pytest.fixture
def duplicate_net() -> ia.PetriNet:
    """``a b a``: two transitions carry the label ``a``."""
    net = ia.PetriNet(["i", "p1", "p2", "o"], initial_marking=["i"], final_marking=["o"])
    net.add_transition("a1", label="a")
    net.add_transition("b", label="b")
    net.add_transition("a2", label="a")
    for source, target in [("i", "a1"), ("a1", "p1"), ("p1", "b"), ("b", "p2")]:
        net.add_arc(source, target)
    net.add_arc("p2", "a2")
    net.add_arc("a2", "o")
    return net


def test_duplicate_labels_pick_the_enabled_transition(duplicate_net: ia.PetriNet) -> None:
    result = token_replay(ia.EventLog.from_text("aba, ab, a, ba"), model=duplicate_net)
    got = counts(result)
    assert got["a", "b", "a"] == (4, 4, 0, 0)
    assert got["a", "b"] == (3, 3, 1, 1)  # sink token missing, p2 token remaining
    assert got[("a",)] == (2, 2, 1, 1)
    # b forced (p1 missing), then a1 is enabled: its token ends in p1, p2 keeps one too...
    # start +1, b +1, a1 +1 = 3 produced; b 1, a1 1, end 1 = 3 consumed
    assert got["b", "a"] == (3, 3, 2, 2)
    fired = {row["transition"]: row["fired"] for row in result.transitions().rows()}
    assert fired == {"a1": 4, "a2": 1, "b": 3}


def test_duplicate_labels_look_one_event_ahead() -> None:
    # i -a1-> p1 -b-> o   and   i -a2-> p2 -c-> o : which "a" depends on what follows
    net = ia.PetriNet(["i", "p1", "p2", "o"], initial_marking=["i"], final_marking=["o"])
    for name, label in [("a1", "a"), ("a2", "a"), ("b", "b"), ("c", "c")]:
        net.add_transition(name, label=label)
    for source, target in [
        ("i", "a1"),
        ("a1", "p1"),
        ("p1", "b"),
        ("b", "o"),
        ("i", "a2"),
        ("a2", "p2"),
        ("p2", "c"),
        ("c", "o"),
    ]:
        net.add_arc(source, target)
    result = token_replay(ia.EventLog.from_text("ab, ac"), model=net)
    assert result.fitness == 1.0
    assert counts(result) == {("a", "b"): (3, 3, 0, 0), ("a", "c"): (3, 3, 0, 0)}


def test_unknown_activities_lower_fitness(parallel_net: ia.PetriNet) -> None:
    result = token_replay(ia.EventLog.from_text("abxcd, xy"), model=parallel_net)
    got = counts(result)
    assert got["a", "b", "x", "c", "d"] == (6, 7, 1, 0)
    assert got["x", "y"] == (1, 3, 3, 1)
    assert result.unknown == {"x": 2, "y": 1}
    assert result.fitness < 1.0
    assert not result.fitting.any()


def test_model_activities_the_log_never_shows(parallel_net: ia.PetriNet) -> None:
    result = token_replay(ia.EventLog.from_text("a"), model=parallel_net)
    assert counts(result) == {("a",): (3, 2, 1, 2)}
    never = {row["transition"]: row["fired"] for row in result.transitions().rows()}
    assert never == {"a": 1, "b": 0, "c": 0, "d": 0}


def test_empty_log(parallel_net: ia.PetriNet) -> None:
    result = token_replay(ia.EventLog.from_traces([]), model=parallel_net)
    assert result.n_cases == 0
    assert math.isnan(result.fitness)
    assert math.isnan(result.share_fitting)
    assert result.table().n_rows == 0
    assert result.variant_table().n_rows == 0
    assert result.places()["produced"].tolist() == [0] * 6
    assert repr(result) == "TokenReplay(0 cases)"


def test_accepts_every_model_type_and_is_a_piece() -> None:
    log = ia.datasets.simple("L1")
    tree = ia.discover.inductive(log)
    by_tree = token_replay(log, model=tree)
    assert by_tree.fitness == 1.0
    assert (log | token_replay(model=ia.convert.to_petri(tree))).fitness == 1.0
    assert token_replay(log, model=ia.discover.dfg(log)).fitness == 1.0
    assert 0 < token_replay(log, model=ia.discover.heuristics(log)).fitness <= 1.0
    step = token_replay(model=tree)
    assert step.name == "token_replay"
    assert set(step.params) == {"model"}
    with pytest.raises(ia.ModelError, match="model= to be a PetriNet"):
        token_replay(log, model="nope")  # type: ignore[arg-type]
    with pytest.raises(ia.OptionError, match="max_silent_states"):
        token_replay(log, model=tree, max_silent_states=0)


def test_the_model_is_not_modified_and_results_are_frozen(parallel_net: ia.PetriNet) -> None:
    before = parallel_net.copy()
    result = token_replay(ia.EventLog.from_text("abd, d"), model=parallel_net)
    assert parallel_net == before
    assert result.net == before
    assert result.net is not parallel_net
    for array in (result.produced, result.missing, result.trace_fitness, result.place_counts):
        assert not array.flags.writeable
    again = pickle.loads(pickle.dumps(result))
    assert again.fitness == result.fitness
    assert again.table() == result.table()


def test_hangul_labels() -> None:
    model = ia.seq("접수", ia.xor("심사", "반려"), "종료")
    log = ia.EventLog.from_text("접수 심사 종료 *2, 접수 종료, 접수 반려 종료")
    result = token_replay(log, model=model)
    assert result.missing.tolist() == [0, 0, 1]
    assert result.fitting.tolist() == [True, True, False, True]
    assert "접수" in result.variant_table().to_markdown()


def test_long_trace_and_unbounded_silent_generator() -> None:
    loop = ia.loop("a", ia.tau())
    log = ia.EventLog.from_traces([["a"] * 20_000])
    assert token_replay(log, model=loop).fitness == 1.0
    # a silent transition that produces tokens forever: the look-around must stop
    net = ia.PetriNet(["i", "p", "o"], ["a"], [("i", "a"), ("a", "o")])
    net.add_transition("grow", label=None)
    net.add_arc("i", "grow")
    net.add_arc("grow", "i")
    net.add_arc("grow", "p")
    net.initial_marking, net.final_marking = ["i"], ["o"]
    result = token_replay(ia.EventLog.from_text("ab, b"), model=net, max_silent_states=50)
    assert result.unknown == {"b": 2}
    assert result.missing.tolist() == [1, 2]


@given(ist.event_logs(min_cases=1, max_cases=6, max_length=7))
def test_inductive_models_replay_their_own_log(log: ia.EventLog) -> None:
    tree = ia.discover.inductive(log, noise=0.0)
    result = token_replay(log, model=tree)
    assert result.fitness == 1.0, (str(tree), log.to_traces())
    assert result.fitting.all()


@given(ist.process_trees(max_leaves=5), st.lists(ist.traces(max_length=6), min_size=1, max_size=4))
def test_counters_are_consistent(tree: ia.ProcessTree, traces: list[tuple[str, ...]]) -> None:
    log = ia.EventLog.from_traces(traces)
    result = token_replay(log, model=tree)
    # conservation: what was produced or conjured up was consumed or is still there
    assert (result.produced + result.missing == result.consumed + result.remaining).all()
    assert ((result.trace_fitness >= 0) & (result.trace_fitness <= 1)).all()
    assert 0.0 <= result.fitness <= 1.0
    again = token_replay(log, model=tree)
    assert np.array_equal(result.place_counts, again.place_counts)
    assert result.table() == again.table()
