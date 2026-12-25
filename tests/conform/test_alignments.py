"""Alignments: hand cases, invariants over random trees, optimality, edge cases."""

from __future__ import annotations

import math
import pickle
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import intarsia as ia
from intarsia.conform import Move, MoveCosts, SearchBudgetError, alignments
from intarsia.testing import strategies as ist

Accepts = Callable[[ia.ProcessTree, tuple[str, ...]], bool]
BruteForce = Callable[..., float | None]

TREES = ist.process_trees(max_leaves=5)
TRACES = ist.traces(max_length=6)


def cost_of(model: object, trace: tuple[str, ...] | str, **options: object) -> float:
    result = alignments(ia.EventLog.from_traces([tuple(trace)]), model=model, **options)  # type: ignore[arg-type]
    return result.costs[0].item()  # type: ignore[no-any-return]


# ---------------------------------------------------------------------- hand cases


def test_moves_costs_and_fitness_by_hand() -> None:
    model = ia.seq("a", ia.xor("b", "c"), "d")
    log = ia.EventLog.from_text("abd*3, acd, ad, abxd, dcba")
    result = alignments(log, model=model)
    by_variant = dict(zip(result.variants, result.alignments, strict=True))
    assert by_variant["a", "b", "d"] == (
        Move("a", "a", "a"),
        Move("b", "b", "b"),
        Move("d", "d", "d"),
    )
    assert [m.kind for m in by_variant["a", "d"]] == ["sync", "model", "sync"]
    assert [m.kind for m in by_variant["a", "b", "x", "d"]] == ["sync", "sync", "log", "sync"]
    costs = dict(zip(result.variants, result.costs.tolist(), strict=True))
    assert costs == {
        ("a", "b", "d"): 0,
        ("a", "c", "d"): 0,
        ("a", "d"): 1,
        ("a", "b", "x", "d"): 1,
        # one of d, c|b, a can be kept in order; e.g. keep c: log d, model a, sync c, log b,
        # log a, model d -> 5; or keep nothing useful... the optimum is 5
        ("d", "c", "b", "a"): 5,
    }
    assert result.model_cost == 3  # the cheapest run of the model: a, b|c, d
    worst = dict(zip(result.variants, result.worst_costs.tolist(), strict=True))
    assert worst["a", "d"] == 2 + 3
    fit = dict(zip(result.variants, result.trace_fitness.tolist(), strict=True))
    assert fit["a", "d"] == pytest.approx(1 - 1 / 5)
    assert fit["a", "b", "x", "d"] == pytest.approx(1 - 1 / 7)
    assert fit["d", "c", "b", "a"] == pytest.approx(1 - 5 / 7)
    assert result.cost == 7
    total_worst = 3 * 6 + 6 + 5 + 7 + 7
    assert result.fitness == pytest.approx(1 - 7 / total_worst)
    assert result.mean_trace_fitness == pytest.approx((4 + 0.8 + 6 / 7 + 2 / 7) / 7)
    assert result.fitting.tolist() == [True, True, True, True, False, False, False]
    assert result.share_fitting == pytest.approx(4 / 7)


def test_tables() -> None:
    model = ia.seq("a", ia.xor("b", "c"), "d")
    log = ia.EventLog.from_traces(["ad", "abd", "ad", "abxxd"], case_ids=[4, 3, 2, 1])
    result = alignments(log, model=model)
    table = result.table()
    assert table.columns == (
        "case_id",
        "cost",
        "fitness",
        "fitting",
        "sync_moves",
        "log_moves",
        "model_moves",
        "variant",
    )
    assert table["case_id"].tolist() == [1, 2, 3, 4]
    assert table["cost"].tolist() == [2, 1, 0, 1]
    assert table["log_moves"].tolist() == [2, 0, 0, 0]
    assert table["model_moves"].tolist() == [0, 1, 0, 1]
    assert table["sync_moves"].tolist() == [3, 2, 3, 2]
    assert table["fitting"].tolist() == [False, False, True, False]

    moves = {row["activity"]: row for row in result.moves().rows()}
    assert (moves["b"]["synchronous"], moves["b"]["skipped"], moves["b"]["inserted"]) == (2, 2, 0)
    assert (moves["x"]["synchronous"], moves["x"]["skipped"], moves["x"]["inserted"]) == (0, 0, 2)
    assert moves["a"]["deviation_share"] == 0.0
    assert moves["x"]["deviation_share"] == 1.0
    assert moves["b"]["deviation_share"] == 0.5
    assert result.moves()["activity"].tolist()[:2] == ["b", "x"]

    deviations = result.deviations()
    assert deviations.to_records() == [
        {"deviation": "skipped", "activity": "b", "cases": 2, "share": 0.5, "occurrences": 2},
        {"deviation": "inserted", "activity": "x", "cases": 1, "share": 0.25, "occurrences": 2},
    ]
    variants = result.variant_table()
    assert variants["cases"].tolist() == [2, 1, 1]
    assert variants["alignment"][0] == "(a, a) (>>, b) (d, d)"
    assert result.alignment_of(3) == result.alignments[result.variants.index(("a", "b", "d"))]
    with pytest.raises(ia.OptionError, match="case_id.*got 99"):
        result.alignment_of(99)
    assert result.show(0).splitlines() == ["log    a  >>  d", "model  a  b   d"]
    with pytest.raises(ia.OptionError, match="variant"):
        result.show(7)
    assert result.model_trace(0) == ("a", "b", "d")
    assert repr(result) == "Alignments(4 cases · 3 variants · fitness 0.8333 · 1 fitting · cost 4)"


def test_silent_moves_are_free_and_reported() -> None:
    tree = ia.seq("a", ia.xor("b", ia.tau()), "c")
    result = alignments(ia.EventLog.from_text("ac"), model=ia.convert.to_petri(tree, reduce=False))
    assert result.costs.tolist() == [0]
    kinds = [m.kind for m in result.alignments[0]]
    assert kinds.count("silent") >= 1
    assert set(kinds) == {"sync", "silent"}
    silent = next(m for m in result.alignments[0] if m.kind == "silent")
    assert silent.log is None
    assert silent.model is None
    assert silent.transition is not None
    assert str(silent) == "(>>, τ)"
    assert result.variant_table()["model_moves"].tolist() == [0]
    assert result.deviations().n_rows == 0


def test_duplicate_labels_choose_the_right_transition() -> None:
    # a (b a)* style with distinct transitions for the two "a"
    net = ia.PetriNet(["i", "p1", "p2", "o"], initial_marking=["i"], final_marking=["o"])
    for name, label in [("a1", "a"), ("b", "b"), ("a2", "a")]:
        net.add_transition(name, label=label)
    for source, target in [("i", "a1"), ("a1", "p1"), ("p1", "b"), ("b", "p2"), ("p2", "a2")]:
        net.add_arc(source, target)
    net.add_arc("a2", "o")
    result = alignments(ia.EventLog.from_text("aba, ba, a"), model=net)
    by_variant = dict(zip(result.variants, result.alignments, strict=True))
    assert [m.transition for m in by_variant["a", "b", "a"]] == ["a1", "b", "a2"]
    assert [m.transition for m in by_variant["b", "a"]] == ["a1", "b", "a2"]
    assert [m.kind for m in by_variant["b", "a"]] == ["model", "sync", "sync"]
    assert dict(zip(result.variants, result.costs.tolist(), strict=True))[("a",)] == 2


def test_custom_costs() -> None:
    model = ia.seq("a", ia.xor("b", "c"), "d")
    log = ia.EventLog.from_text("ad, abxd")
    # skipping b is expensive, c is cheap: the model move switches to c
    result = alignments(log, model=model, costs=MoveCosts(model={"b": 5, "c": 2}))
    by_variant = dict(zip(result.variants, result.alignments, strict=True))
    assert [m.model for m in by_variant["a", "d"]] == ["a", "c", "d"]
    assert dict(zip(result.variants, result.costs.tolist(), strict=True)) == {
        ("a", "d"): 2,
        ("a", "b", "x", "d"): 1,
    }
    assert result.model_cost == 1 + 2 + 1
    assert result.costs.dtype == np.int64

    # as a mapping, with a default for unmentioned activities and float costs
    result = alignments(log, model=model, costs={"log": {"x": 0.25, None: 3}, "model": 1.5})
    costs = dict(zip(result.variants, result.costs.tolist(), strict=True))
    assert costs == {("a", "d"): 1.5, ("a", "b", "x", "d"): 0.25}
    assert result.costs.dtype == np.float64
    assert result.model_cost == pytest.approx(4.5)
    worst = dict(zip(result.variants, result.worst_costs.tolist(), strict=True))
    assert worst == {("a", "d"): 4.5 + 6, ("a", "b", "x", "d"): 4.5 + 9.25}

    # a positive synchronous cost is paid on every matched event
    assert cost_of(model, "abd", costs={"sync": 1}) == 3
    # an expensive silent step makes the detour through b cheaper than skipping
    tree = ia.seq("a", ia.xor("b", ia.tau()), "c")
    assert cost_of(tree, "ac", costs={"silent": 7}) == 1
    assert cost_of(tree, "ac", costs={"silent": 7, "model": 9}) == 7
    assert cost_of(tree, "ac") == 0


def test_cost_validation() -> None:
    log, model = ia.EventLog.from_text("ab"), ia.seq("a", "b")
    with pytest.raises(ia.PieceError, match=r"finite numbers >= 0"):
        alignments(log, model=model, costs=MoveCosts(log=-1))
    with pytest.raises(ia.PieceError, match=r"finite numbers >= 0"):
        alignments(log, model=model, costs={"model": {"a": float("inf")}})
    with pytest.raises(ia.PieceError, match="no entry 'skip'"):
        alignments(log, model=model, costs={"skip": 1})
    with pytest.raises(ia.PieceError, match="costs must be"):
        alignments(log, model=model, costs=3)  # type: ignore[arg-type]
    with pytest.raises(ia.OptionError, match="max_states"):
        alignments(log, model=model, max_states=0)
    with pytest.raises(ia.PieceError, match="max_states must be an integer"):
        alignments(log, model=model, max_states=2.5)  # type: ignore[arg-type]
    with pytest.raises(ia.ModelError, match="model= to be a PetriNet"):
        alignments(log, model=log)  # type: ignore[arg-type]
    assert MoveCosts(log=2).integral
    assert not MoveCosts(log=0.5).integral
    assert MoveCosts(model={"a": 2}) == MoveCosts(model={"a": 2})
    assert pickle.loads(pickle.dumps(MoveCosts(model={"a": 2}))) == MoveCosts(model={"a": 2})


# ---------------------------------------------------------------------- edge cases


def test_empty_log() -> None:
    result = alignments(ia.EventLog.from_traces([]), model=ia.seq("a", "b"))
    assert result.n_cases == 0
    assert result.n_variants == 0
    assert math.isnan(result.fitness)
    assert math.isnan(result.mean_trace_fitness)
    assert math.isnan(result.share_fitting)
    assert result.cost == 0
    assert result.model_cost == 2
    for table in (result.table(), result.variant_table(), result.moves(), result.deviations()):
        assert table.n_rows == 0
    assert repr(result) == "Alignments(0 cases)"


def test_empty_trace_against_a_model() -> None:
    # an EventLog cannot hold an empty case; the alignment of the empty trace is exposed
    # as model_cost: the cheapest complete run of the model
    assert alignments(ia.EventLog.from_text("a"), model=ia.seq("a", "b", "c")).model_cost == 3
    assert alignments(ia.EventLog.from_text("a"), model=ia.xor("a", ia.tau())).model_cost == 0
    optional = ia.seq(ia.xor("a", ia.tau()), ia.loop(ia.tau(), "b"))
    assert alignments(ia.EventLog.from_text("a"), model=optional).model_cost == 0
    assert (
        alignments(
            ia.EventLog.from_text("a"),
            model=ia.par("a", ia.seq("b", "c")),
            costs={"model": {"b": 4}},
        ).model_cost
        == 6
    )


def test_model_that_accepts_only_the_empty_trace() -> None:
    result = alignments(ia.EventLog.from_text("ab, a"), model=ia.tau())
    assert result.model_cost == 0
    assert result.costs.tolist() == [1, 2] or result.costs.tolist() == [2, 1]
    assert sorted(result.trace_fitness.tolist()) == [0.0, 0.0]
    assert result.fitness == 0.0
    assert all(m.kind in ("log", "silent") for a in result.alignments for m in a)
    # a net without any transition whose initial marking is final
    bare = ia.PetriNet(["p"], initial_marking=["p"], final_marking=["p"])
    assert alignments(ia.EventLog.from_text("ab"), model=bare).costs.tolist() == [2]


def test_zero_worst_cost_means_fitness_one() -> None:
    result = alignments(ia.EventLog.from_text("ab"), model=ia.tau(), costs={"log": 0})
    assert result.costs.tolist() == [0]
    assert result.trace_fitness.tolist() == [1.0]
    assert result.fitness == 1.0


def test_labels_unknown_to_the_model_and_to_the_log() -> None:
    model = ia.seq("a", "b", "c")
    result = alignments(ia.EventLog.from_text("xyz, axc, a"), model=model)
    costs = dict(zip(result.variants, result.costs.tolist(), strict=True))
    assert costs == {("x", "y", "z"): 6, ("a", "x", "c"): 2, ("a",): 2}
    assert (
        dict(zip(result.variants, result.trace_fitness.tolist(), strict=True))["x", "y", "z"] == 0
    )
    moves = {row["activity"]: row for row in result.moves().rows()}
    assert moves["x"]["inserted"] == 2
    assert moves["b"]["skipped"] == 3
    assert moves["b"]["synchronous"] == 0


def test_hangul_labels() -> None:
    model = ia.seq("접수", ia.xor("심사", "반려"), "종료")
    log = ia.EventLog.from_text("접수 심사 종료 *2, 접수 종료, 접수 반려 환불 종료")
    result = alignments(log, model=model)
    assert sorted(result.costs.tolist()) == [0, 1, 1]
    assert result.deviations().to_records()[0]["activity"] in {"환불", "반려", "심사"}
    assert set(result.deviations()["activity"]) <= {"환불", "반려", "심사"}
    assert "접수" in result.show(0)
    renamed = model.map_labels({"접수": "a", "심사": "b", "반려": "c", "종료": "d"})
    same = alignments(
        log.map_activities({"접수": "a", "심사": "b", "반려": "c", "종료": "d", "환불": "x"}),
        model=renamed,
    )
    assert sorted(same.costs.tolist()) == sorted(result.costs.tolist())


def test_very_long_traces_do_not_recurse() -> None:
    loop = ia.loop(ia.seq("a", "b"), ia.tau())
    fitting = ["a", "b"] * 2_000
    noisy = list(fitting)
    for position in range(100, 4_000, 400):
        noisy[position] = "z"
    result = alignments(ia.EventLog.from_traces([fitting, noisy]), model=loop)
    costs = dict(zip(result.variants, result.costs.tolist(), strict=True))
    assert costs[tuple(fitting)] == 0
    # each replaced event costs one log move (z) and one model move (the a or b it hid)
    assert costs[tuple(noisy)] == 20
    assert len(result.alignments[result.variants.index(tuple(fitting))]) >= 4_000
    # a deep chain of operators is fine too
    deep: ia.ProcessTree = ia.ProcessTree.leaf("a")
    for _ in range(300):
        deep = ia.seq(deep, ia.xor("b", ia.tau()))
    assert cost_of(ia.convert.to_petri(deep), ["a"] + ["b"] * 250) == 0


def test_state_budget_raises_a_clear_error() -> None:
    # a loop over three orders of a, b, c: the structural bounds say little here
    model = ia.loop(
        ia.xor(ia.seq("a", "b", "c"), ia.seq("c", "b", "a"), ia.seq("b", "a", "c")), ia.tau()
    )
    log = ia.EventLog.from_traces([list("ccbbaaccbbaacb" * 2)])
    with pytest.raises(SearchBudgetError, match=r"max_states=40\b.*raise the budget") as info:
        alignments(log, model=model, max_states=40)
    assert "⟨c, c, b, b, a, a, c, c, …⟩ (28 events)" in str(info.value)
    assert isinstance(info.value, ia.IntarsiaError)
    with pytest.raises(SearchBudgetError, match="no complete run of the model was found"):
        alignments(log, model=ia.par(*"abcdefgh"), max_states=3)
    result = alignments(log, model=model)
    assert result.costs.tolist() == [10]
    assert result.states.tolist()[0] > 40


def test_unreachable_final_marking_and_unbounded_nets() -> None:
    dead = ia.PetriNet(
        ["i", "p", "o"], ["a"], [("i", "a"), ("a", "p")], initial_marking=["i"], final_marking=["o"]
    )
    with pytest.raises(ia.ModelError, match="final marking of the model cannot be reached"):
        alignments(ia.EventLog.from_text("a"), model=dead)
    # a net that can only grow: no run ends, and the search has no finite space to exhaust
    grow = ia.PetriNet(["i", "o"], initial_marking=["i"], final_marking=["o"])
    grow.add_transition("t", label=None)
    grow.add_arc("i", "t")
    grow.add_arc("t", "i", 2)
    with pytest.raises((ia.ModelError, SearchBudgetError)):
        alignments(ia.EventLog.from_text("a"), model=grow, max_states=500)
    # unbounded but completable: a* with a token generator on the side
    net = ia.PetriNet(["i", "o", "junk"], ["a", "b"], initial_marking=["i"], final_marking=["o"])
    for source, target in [("i", "a"), ("a", "i"), ("i", "b"), ("b", "o")]:
        net.add_arc(source, target)
    result = alignments(ia.EventLog.from_text("aaab, ab, a"), model=net)
    costs = dict(zip(result.variants, result.costs.tolist(), strict=True))
    assert costs == {("a", "a", "a", "b"): 0, ("a", "b"): 0, ("a",): 1}


def test_weighted_arcs() -> None:
    # a puts two tokens; b needs both at once; c takes them one by one
    net = ia.PetriNet(["i", "p", "o"], ["a", "b", "c", "d"], initial_marking=["i"])
    net.add_arc("i", "a")
    net.add_arc("a", "p", 2)
    net.add_arc("p", "b", 2)
    net.add_arc("b", "o", 2)
    net.add_arc("p", "c")
    net.add_arc("c", "o")
    net.add_arc("o", "d", 2)
    net.add_place("end")
    net.add_arc("d", "end")
    net.final_marking = ["end"]
    result = alignments(ia.EventLog.from_text("abd, accd, acd, acbd"), model=net)
    costs = dict(zip(result.variants, result.costs.tolist(), strict=True))
    assert costs == {
        ("a", "b", "d"): 0,
        ("a", "c", "c", "d"): 0,
        ("a", "c", "d"): 1,
        ("a", "c", "b", "d"): 1,
    }


def test_every_model_type_and_purity() -> None:
    log = ia.datasets.request_handling()
    tree = ia.discover.inductive(log)
    net = ia.convert.to_petri(tree)
    before = net.copy()
    by_net = alignments(log, model=net)
    assert net == before
    assert by_net.net == before
    assert by_net.net is not net
    assert alignments(log, model=tree).costs.tolist() == by_net.costs.tolist()
    assert (log | alignments(model=ia.discover.dfg(log))).fitness == 1.0
    assert 0 < alignments(log, model=ia.discover.heuristics(log)).fitness <= 1
    assert alignments(log, model=ia.discover.alpha(log)).fitness < 1
    step = alignments(model=tree, max_states=10_000)
    assert step.name == "alignments"
    assert step.params["max_states"] == 10_000
    for array in (by_net.costs, by_net.trace_fitness, by_net.counts, by_net.states):
        assert not array.flags.writeable
    again = pickle.loads(pickle.dumps(by_net))
    assert again.alignments == by_net.alignments
    assert again.table() == by_net.table()


# ---------------------------------------------------------------------- properties


def replay_model_side(net: ia.PetriNet, moves: tuple[Move, ...]) -> ia.Marking:
    marking = net.initial_marking
    for move in moves:
        if move.transition is not None:
            transition = net.transition(move.transition)
            assert transition.label == move.model
            marking = net.fire(marking, transition)  # raises if not enabled
    return marking


@given(TREES, TRACES)
def test_cost_is_zero_exactly_for_traces_of_the_language(
    accepts: Accepts, tree: ia.ProcessTree, trace: tuple[str, ...]
) -> None:
    assert (cost_of(tree, trace) == 0) == accepts(tree, trace), (str(tree), trace)


@given(TREES, st.lists(TRACES, min_size=1, max_size=4), st.booleans())
def test_alignments_are_valid(
    tree: ia.ProcessTree, traces: list[tuple[str, ...]], reduce: bool
) -> None:
    net = ia.convert.to_petri(tree, reduce=reduce)
    log = ia.EventLog.from_traces(traces)
    result = alignments(log, model=net)
    for variant, moves, cost, worst in zip(
        result.variants,
        result.alignments,
        result.costs.tolist(),
        result.worst_costs.tolist(),
        strict=True,
    ):
        # the log projection is the trace
        assert tuple(m.log for m in moves if m.log is not None) == variant
        # the model projection is a complete firing sequence
        assert replay_model_side(net, moves) == net.final_marking
        # synchronous moves agree; the cost is what the moves say
        assert all(m.log == m.model for m in moves if m.kind == "sync")
        assert cost == sum(m.kind in ("log", "model") for m in moves)
        # never worse than "all log moves, then the cheapest run of the model"
        assert 0 <= cost <= worst == len(variant) + result.model_cost
    assert ((result.trace_fitness >= 0) & (result.trace_fitness <= 1)).all()
    assert 0.0 <= result.fitness <= 1.0
    # deterministic
    again = alignments(log, model=net)
    assert again.alignments == result.alignments
    assert again.states.tolist() == result.states.tolist()


@given(TREES, TRACES)
def test_costs_are_invariant_to_renaming(tree: ia.ProcessTree, trace: tuple[str, ...]) -> None:
    # reverse the alphabet so that the sorted order of labels (and transitions) flips
    mapping = {a: f"{chr(ord('z') - i)}-활동" for i, a in enumerate(ist.DEFAULT_ACTIVITIES)}
    renamed = tree.map_labels(mapping)
    assert cost_of(tree, trace) == cost_of(renamed, tuple(mapping[a] for a in trace))


@given(TREES, TRACES, st.booleans())
def test_costs_are_optimal(
    brute_force: BruteForce, tree: ia.ProcessTree, trace: tuple[str, ...], reduce: bool
) -> None:
    net = ia.convert.to_petri(tree, reduce=reduce)
    expected = brute_force(net, trace)
    if expected is not None:
        assert cost_of(net, trace) == expected, (str(tree), trace)


COSTS = st.fixed_dictionaries(
    {
        "log": st.dictionaries(st.sampled_from("abcde"), st.integers(0, 4), max_size=5),
        "model": st.dictionaries(st.sampled_from("abcde"), st.integers(0, 4), max_size=5),
        "sync": st.dictionaries(st.sampled_from("abcde"), st.integers(0, 2), max_size=2),
        "silent": st.sampled_from([0, 0, 1]),
    }
)


@given(TREES, TRACES, COSTS)
def test_costs_are_optimal_with_custom_move_costs(
    brute_force: BruteForce, tree: ia.ProcessTree, trace: tuple[str, ...], costs: dict[str, object]
) -> None:
    net = ia.convert.to_petri(tree)
    spec = MoveCosts(**costs)  # type: ignore[arg-type]
    expected = brute_force(
        net,
        trace,
        log_cost=spec.log_cost,
        model_cost=spec.model_cost,
        sync_cost=spec.sync_cost,
        silent_cost=spec.silent,
    )
    if expected is not None:
        assert cost_of(net, trace, costs=spec) == expected, (str(tree), trace, costs)


@given(TREES, TRACES)
def test_float_costs_agree_with_integer_costs(tree: ia.ProcessTree, trace: tuple[str, ...]) -> None:
    exact = cost_of(tree, trace)
    scaled = cost_of(tree, trace, costs=MoveCosts(log=0.1, model=0.1))
    assert scaled == pytest.approx(0.1 * exact, abs=1e-9)


@settings(max_examples=30)
@given(ist.event_logs(min_cases=1, max_cases=6, max_length=7))
def test_inductive_models_fit_their_own_log(log: ia.EventLog) -> None:
    tree = ia.discover.inductive(log, noise=0.0)
    result = alignments(log, model=tree)
    assert result.fitness == 1.0, (str(tree), log.to_traces())
    assert result.costs.tolist() == [0] * result.n_variants
    assert result.fitting.all()


# ---------------------------------------------------------------------- scale


def test_search_effort_stays_small_on_a_realistic_model() -> None:
    """1,000-variant logs are routine: effort is measured in states, not seconds."""
    rng = np.random.default_rng(5)
    names = [f"act{i:02d}" for i in range(22)]
    model = ia.seq(
        names[0],
        ia.xor(names[1], names[2], ia.seq(names[3], names[4])),
        ia.par(ia.seq(names[5], names[6]), ia.xor(names[7], names[8]), names[9]),
        ia.loop(ia.seq(names[10], ia.xor(names[11], names[12])), names[13]),
        ia.par(names[14], ia.seq(names[15], names[16]), names[17]),
        ia.xor(ia.seq(names[18], names[19]), names[20]),
        names[21],
    )
    language = sorted(model.language(max_loops=2, limit=None))
    traces = []
    for k in rng.integers(0, len(language), size=300).tolist():
        trace = list(language[k])
        for _ in range(int(rng.integers(0, 4))):  # up to three random edits
            at = int(rng.integers(0, len(trace)))
            if rng.random() < 0.5:
                trace.pop(at)
            else:
                trace.insert(at, names[int(rng.integers(0, len(names)))])
        traces.append(trace)
    result = alignments(ia.EventLog.from_traces(traces), model=model)
    assert result.n_variants > 200
    assert int(result.costs.max()) <= 3
    # without a heuristic this needs thousands of states per variant
    assert int(result.states.max()) < 600
    assert float(result.states.mean()) < 120


def test_flower_like_models_with_many_silent_choices_stay_tractable() -> None:
    # 14 optional, repeatable activities in parallel: 3^14 markings reachable for free
    names = [f"a{i:02d}" for i in range(14)]
    model = ia.par(*(ia.xor(ia.tau(), ia.loop(name, ia.tau())) for name in names))
    rng = np.random.default_rng(1)
    traces = [[names[k] for k in rng.integers(0, 14, size=25)] for _ in range(20)]
    result = alignments(ia.EventLog.from_traces(traces), model=model, max_states=20_000)
    assert result.costs.tolist() == [0] * 20
    assert int(result.states.max()) < 2_000
    with_noise = [[*trace[:10], "zz", *trace[10:]] for trace in traces[:5]]
    noisy = alignments(ia.EventLog.from_traces(with_noise), model=model, max_states=20_000)
    assert noisy.costs.tolist() == [1] * 5
