"""What all of ``intarsia.conform`` shares: calling convention, result objects, warnings, budget."""

from __future__ import annotations

import pickle
import warnings
from collections import deque
from dataclasses import dataclass

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import intarsia as ia
from intarsia.conform import rules as r
from intarsia.conform._net import DEFAULT_MAX_STATES, compile_model
from intarsia.testing import strategies as ist

conform = ia.conform


@pytest.fixture
def log() -> ia.EventLog:
    return ia.datasets.request_handling()


@pytest.fixture
def tree(log: ia.EventLog) -> ia.ProcessTree:
    return ia.discover.inductive(log)


# ---------------------------------------------------------------------- one way to call


def test_the_four_quality_dimensions_are_called_alike(
    log: ia.EventLog, tree: ia.ProcessTree
) -> None:
    metrics = [conform.fitness, conform.precision, conform.generalization, conform.simplicity]
    values = [metric(log, model=tree) for metric in metrics]
    assert all(isinstance(value, float) for value in values)
    assert all(0.0 <= value <= 1.0 for value in values)
    # as steps of a pipeline, which is how an experiment applies its metrics
    steps = [metric(model=tree) for metric in metrics]
    assert [log | step for step in steps] == values
    assert [step.name for step in steps] == [
        "fitness",
        "precision",
        "generalization",
        "simplicity",
    ]
    row = conform.quality(log, model=tree).row(0)
    assert [row[step.name] for step in steps] == pytest.approx(values)


def test_simplicity_takes_a_model_or_a_log_with_a_model(
    log: ia.EventLog, tree: ia.ProcessTree
) -> None:
    alone = conform.simplicity(tree)
    assert conform.simplicity(log, model=tree) == alone
    assert (tree | conform.simplicity()) == alone
    assert (log | conform.simplicity(model=tree)) == alone
    assert conform.simplicity(ia.convert.to_petri(tree)) == alone
    with pytest.raises(ia.PieceError, match=r"simplicity\(log, model=\.\.\.\)"):
        conform.simplicity(log)
    with pytest.raises(ia.PieceError, match="two models"):
        conform.simplicity(tree, model=tree)
    with pytest.raises(ia.ModelError):
        conform.simplicity(log, model=3)  # type: ignore[arg-type]


def test_a_bpmn_diagram_is_a_model_everywhere(log: ia.EventLog, tree: ia.ProcessTree) -> None:
    diagram = ia.convert.to_bpmn(tree)
    assert isinstance(diagram, ia.BPMN)
    assert conform.alignments(log, model=diagram).fitness == 1.0
    assert conform.token_replay(log, model=diagram).fitness == 1.0
    assert conform.fitness(log, model=diagram) == 1.0
    assert conform.fitness(log, model=diagram, method="token_replay") == 1.0
    assert conform.precision(log, model=diagram) == pytest.approx(
        conform.precision(log, model=tree)
    )
    assert 0 < conform.generalization(log, model=diagram) < 1
    assert 0 < conform.simplicity(diagram) <= 1
    assert conform.simplicity(log, model=diagram) == conform.simplicity(diagram)
    assert conform.quality(log, model=diagram)["fitness"][0] == 1.0
    assert conform.soundness(diagram).sound
    assert conform.footprint_conformance(log, model=diagram).fitness == pytest.approx(
        conform.footprint_conformance(log, model=tree).fitness
    )


# ---------------------------------------------------------------------- result objects


def results(log: ia.EventLog, tree: ia.ProcessTree) -> list[ia.Result]:
    return [
        conform.alignments(log, model=tree),
        conform.token_replay(log, model=tree),
        conform.precision(log, model=tree),
        conform.soundness(tree),
        conform.footprint_conformance(log, model=tree),
        conform.dfg_conformance(log, model=ia.discover.dfg(log)),
        conform.temporal_profile(log),
        r.check(log, rules=[r.starts_with("register request")]),
    ]


def test_result_objects_follow_the_shared_convention(
    log: ia.EventLog, tree: ia.ProcessTree
) -> None:
    for result in results(log, tree):
        name = type(result).__name__
        assert isinstance(result, ia.Result), name
        summary = repr(result)
        assert "\n" not in summary, name
        assert summary.startswith(f"{name}("), name
        table = result.table()  # type: ignore[attr-defined]
        assert isinstance(table, ia.Table), name
        assert str(result).splitlines()[0] == summary
        assert str(result) == f"{summary}\n{table}"
        html = result._repr_html_()
        assert html.startswith('<div class="intarsia-result">'), name
        assert "<table" in html, name
        again = pickle.loads(pickle.dumps(result))
        assert repr(again) == summary
        assert again.table() == table


def test_reprs_count_with_the_right_noun(log: ia.EventLog) -> None:
    one = ia.EventLog.from_traces(["ab"], start="2024-01-01")
    model = ia.seq("a", "b")
    assert repr(r.check(one, rules=[r.starts_with("a")])) == (
        "RuleCheck(1 rule · 1 case · 1 satisfy all (100.0%))"
    )
    assert repr(conform.alignments(one, model=model)) == (
        "Alignments(1 case · 1 variant · fitness 1.0000 · 1 fitting · cost 0)"
    )
    assert repr(conform.token_replay(one, model=model)).startswith("TokenReplay(1 case · ")
    assert repr(conform.temporal_profile(one)) == "TemporalProfile(2 activities · 1 pair)"
    assert repr(conform.dfg_conformance(one, model=ia.discover.dfg(one))) == (
        "DFGConformance(1 case · 1 fitting (100.0%) · 0 kinds of violation)"
    )
    assert repr(conform.soundness(ia.ProcessTree.leaf("a"))) == "Soundness(sound · 2 states)"
    assert repr(conform.precision(one, model=ia.ProcessTree.leaf("a"))).startswith(
        "Precision(1.0000 · 2 prefixes"
    )
    lone = ia.EventLog.from_traces(["a"])
    assert repr(conform.footprint_conformance(lone, model=ia.EventLog.from_traces(["b"]))) == (
        "FootprintConformance(1.0000 · 0 of 4 cells differ)"
    )
    assert repr(conform.footprint_conformance(lone, model=lone)) == (
        "FootprintConformance(1.0000 · 0 of 1 cell differ)"
    )
    many = r.check(log, rules=[r.starts_with("register request"), r.at_most("decide", 2)])
    assert repr(many).startswith("RuleCheck(2 rules · 6 cases")


def test_the_score_is_called_fitness_everywhere(log: ia.EventLog, tree: ia.ProcessTree) -> None:
    scored = [
        conform.alignments(log, model=tree),
        conform.token_replay(log, model=tree),
        conform.footprint_conformance(log, model=tree),
        conform.dfg_conformance(log, model=ia.discover.dfg(log)),
    ]
    for result in scored:
        assert isinstance(result.fitness, float), type(result).__name__
        assert 0.0 <= result.fitness <= 1.0
    assert not hasattr(scored[2], "score")
    assert float(scored[2]) == scored[2].fitness


def test_tables_name_what_they_count_and_carry_units(
    log: ia.EventLog, tree: ia.ProcessTree
) -> None:
    aligned = conform.alignments(log, model=ia.discover.heuristics(log))
    assert aligned.variant_table().columns[:2] == ("variant", "cases")
    assert aligned.variant_table().units["cases"] == "count"
    assert aligned.deviations().units == {
        "cases": "count",
        "share": "share",
        "occurrences": "count",
    }
    assert aligned.moves().unit("deviation_share") == "share"
    assert aligned.table().unit("log_moves") == "count"
    replay = conform.token_replay(log, model=tree)
    assert replay.variant_table().columns[:2] == ("variant", "cases")
    assert set(replay.table().units.values()) == {"count"}
    assert replay.places().unit("missing") == "count"
    assert replay.transitions().units == {"fired": "count", "forced": "count"}
    profile = conform.temporal_profile(log)
    assert profile.table().columns == ("source", "target", "pairs", "mean", "std")
    assert profile.table().units == {"pairs": "count", "mean": "seconds", "std": "seconds"}
    assert not profile.pairs.flags.writeable
    found = conform.temporal_deviations(log)
    assert found.units == {"duration": "seconds", "mean": "seconds", "std": "seconds"}
    assert found["duration"].dtype == np.float64  # the values stay plain seconds
    assert "6d 7h" in str(found)
    assert "543900" in found.to_text(raw=True)
    violations = conform.dfg_conformance(log, model=ia.discover.dfg(log.head(3))).violations()
    assert violations.columns == ("kind", "source", "target", "occurrences", "cases")
    assert violations.units == {"occurrences": "count", "cases": "count"}
    checked = r.check(log, rules=[r.at_most("decide", 1)])
    assert checked.table().units == {
        "cases": "count",
        "violations": "count",
        "share_violating": "share",
    }
    assert checked.case_table().unit("violations") == "count"
    assert conform.quality(log, model=tree).units == {}  # scores, not shares of a whole


# ---------------------------------------------------------------------- warnings


def test_token_replay_warns_once_on_duplicate_labels() -> None:
    twice = ia.seq("a", ia.xor(ia.seq("b", "c"), ia.seq("b", "d")))
    log = ia.EventLog.from_text("abc, abd")
    with pytest.warns(conform.InexactReplayWarning, match=r"'b' \(2 transitions\)") as caught:
        result = conform.token_replay(log, model=twice)
    assert len(caught) == 1
    assert caught[0].filename == __file__  # points at the caller, not into the library
    assert "ia.conform.alignments" in str(caught[0].message)
    assert result.n_cases == 2
    with pytest.warns(conform.InexactReplayWarning):
        conform.fitness(log, model=twice, method="token_replay")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # unique labels, with or without silent transitions: no warning
        conform.token_replay(log, model=ia.seq("a", "b", ia.xor("c", "d", ia.tau())))
        conform.fitness(log, model=twice)  # alignments are exact
        conform.token_replay(ia.EventLog.from_traces([]), model=twice)
    assert issubclass(conform.InexactReplayWarning, UserWarning)


def test_a_misspelled_activity_in_a_rule_is_noticed_once(log: ia.EventLog) -> None:
    rule = r.always_before("decdie", "check ticket")
    with pytest.warns(ia.MissingActivityWarning, match="'decdie'.*Did you mean 'decide'") as seen:
        assert rule.holds(log).all()  # "decdie" never happens, so the rule holds: the trap
    assert len(seen) == 1
    assert seen[0].filename == __file__
    combined = (rule | r.exactly("xyz", 0)) & ~r.starts_with("nope") & r.ends_with("decide")
    assert combined.activity_names() == ("decdie", "check ticket", "xyz", "nope", "decide")
    with pytest.warns(ia.MissingActivityWarning) as seen:
        combined.violations(log)
    assert len(seen) == 1  # once for the whole combination
    # exactly(xyz, 0) and ~starts_with(nope) forbid their activity: only the typo is named
    assert combined.expected_activities() == ("decdie", "check ticket", "decide")
    assert "): activity 'decdie' does not occur" in str(seen[0].message)
    with pytest.warns(ia.MissingActivityWarning, match=r"check\(\): activities") as seen:
        r.check(log, rules=[rule, r.at_least("xyz", 1), r.starts_with("register request")])
    assert len(seen) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r.check(log, rules=[r.starts_with("register request"), r.four_eyes("decide", "decide")])
        with ia.ignore_missing_activities():
            assert r.check(log, rules=[rule]).satisfied.all()
        # an empty log knows no activity: nothing to point out
        r.check(log.filter_cases(np.zeros(log.n_cases, dtype=bool)), rules=[rule])


A, B, X = "decide", "check ticket", "refund"  # X does not occur in request_handling

# rule, names it expects as written, names it expects when negated
EXPECTED = [
    (r.always_before(X, A), (X, A), (X,)),
    (r.always_before(A, X), (A, X), (A,)),
    (r.always_after(X, A), (X, A), (X,)),
    (r.always_after(A, X), (A, X), (A,)),
    (r.within(X, A, "1d"), (X, A), (X,)),
    (r.within(A, X, "1d"), (A, X), (A,)),
    (r.eventually_follows(A, X), (A, X), ()),
    (r.directly_follows(X, A), (X, A), ()),
    (r.never_follows(A, X), (), (A, X)),
    (r.never_together(X, A), (), (X, A)),
    (r.exactly(X, 0), (), (X,)),
    (r.exactly(X, 2), (X,), (X,)),
    (r.at_most(X, 0), (), (X,)),
    (r.at_most(X, 2), (X,), (X,)),
    (r.at_least(X, 0), (), ()),
    (r.at_least(X, 1), (X,), ()),
    (r.at_least(X, 2), (X,), (X,)),
    (r.starts_with(A, X), (A, X), ()),
    (r.ends_with(X), (X,), ()),
    (r.four_eyes(A, X), (A, X), (A, X)),
]


@pytest.mark.parametrize(("rule", "plain", "negated"), EXPECTED, ids=lambda value: repr(value))
def test_a_rule_warns_only_about_names_it_expects_to_occur(
    log: ia.EventLog, rule: r.Rule, plain: tuple[str, ...], negated: tuple[str, ...]
) -> None:
    assert rule.expected_activities() == plain
    assert rule.expected_activities(negated=True) == negated
    assert (~rule).expected_activities() == negated
    assert (~~rule).expected_activities() == plain
    for subject, expected in ((rule, plain), (~rule, negated)):
        for call in (subject.holds, lambda log, subject=subject: r.check(log, rules=subject)):
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                call(log)
            assert len(seen) == (X in expected), (subject, call)
            if seen:
                assert issubclass(seen[0].category, ia.MissingActivityWarning)
                assert f"activity '{X}' does not occur" in str(seen[0].message)


def test_rules_that_forbid_are_quiet_on_a_compliant_log(log: ia.EventLog) -> None:
    forbidding = [
        r.never_follows("pay compensation", X),
        r.never_together(A, X),
        r.at_most(X, 0),
        r.exactly(X, 0),
        ~r.at_least(X, 1),
        ~r.eventually_follows(A, X),
        ~r.directly_follows(A, X),
        ~r.starts_with(X),
        ~r.ends_with(X),
        r.at_most(X, 0) & ~r.starts_with(X),
        ~(r.at_least(X, 1) | r.directly_follows(A, X)),  # De Morgan: both parts negated
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = r.check(log, rules=forbidding)
        for rule in forbidding:
            assert rule.holds(log).all()
    assert result.satisfied.all()
    # an implication "if refund then decide" still expects its trigger to exist somewhere
    implication = ~r.at_least(X, 1) | r.at_least(A, 1)
    assert implication.expected_activities() == (A,)
    # negation flips the demanded side inside a combination
    assert (~(r.never_together(A, X) & r.at_most(X, 0))).expected_activities() == (A, X)
    assert (r.never_follows(A, X) | r.at_least("decdie", 1)).expected_activities() == ("decdie",)


def test_a_rule_of_your_own_expects_every_name_unless_it_says_otherwise(
    log: ia.EventLog,
) -> None:
    @dataclass(frozen=True, repr=False)
    class Absent(r.Rule):
        activity: str

        def holds(self, log: ia.EventLog, /) -> np.ndarray:
            return np.ones(log.n_cases, dtype=bool)

    assert Absent(X).expected_activities(negated=True) == (X,)
    with pytest.warns(ia.MissingActivityWarning, match="refund"):
        Absent(X).holds(log)
    with pytest.warns(ia.MissingActivityWarning, match="refund"):
        (~Absent(X)).holds(log)


# ---------------------------------------------------------------------- search budget


def test_the_budget_error_says_how_far_it_got_and_what_to_do() -> None:
    model = ia.loop(
        ia.xor(ia.seq("a", "b", "c"), ia.seq("c", "b", "a"), ia.seq("b", "a", "c")), ia.tau()
    )
    log = ia.EventLog.from_traces(["abc", "abc", "cba", list("ccbbaaccbbaacb" * 2)])
    with pytest.raises(ia.SearchBudgetError) as info:
        conform.alignments(log, model=model, max_states=40)
    message = str(info.value)
    assert type(info.value) is ia.SearchBudgetError is conform.SearchBudgetError
    assert type(info.value).__module__ == "intarsia.core.errors"
    assert "aligning variant 3 of 3, ⟨c, c, b, b, a, a, c, c, …⟩ (28 events)" in message
    assert "2 variants of 3 (3 of 4 cases) were aligned before it" in message
    # a bounded model: raising the budget comes first, then replay, the model, the log
    order = [
        message.index(part)
        for part in (
            "max_states=400)",
            'method="token_replay"',
            "simplify the model",
            "top_variants",
        )
    ]
    assert order == sorted(order)
    assert conform.alignments(log, model=model, max_states=400).n_cases == 4
    # every function built on alignments stops with the same error
    for function in (conform.fitness, conform.generalization, conform.quality):
        with pytest.raises(ia.SearchBudgetError, match="max_states=40"):
            function(log, model=model, max_states=40)
    with pytest.raises(ia.SearchBudgetError):
        conform.precision(log, model=model, method="alignments", max_states=40)
    assert conform.precision(log, model=model, max_states=40) > 0  # needs no search


def test_an_unbounded_model_is_named_as_the_reason() -> None:
    # after "a" a silent loop can add tokens to q for ever
    net = ia.PetriNet(["i", "p", "q", "o"], initial_marking=["i"], final_marking=["o"])
    for name, label in [("a", "a"), ("grow", None), ("b", "b"), ("c", "c"), ("drop", None)]:
        net.add_transition(name, label=label)
    for source, target in [
        ("i", "a"),
        ("a", "p"),
        ("p", "grow"),
        ("grow", "p"),
        ("grow", "q"),
        ("q", "drop"),
        ("p", "b"),
        ("q", "b"),
        ("b", "o"),
    ]:
        net.add_arc(source, target)
    assert conform.soundness(net).bounded is False
    # the cheapest run of the model itself is found although the state space is infinite
    assert conform.alignments(ia.EventLog.from_text("ab"), model=net).cost == 0
    with pytest.raises(ia.SearchBudgetError, match="The model is not bounded") as info:
        conform.alignments(ia.EventLog.from_text("abbbbbbbb"), model=net, max_states=50)
    message = str(info.value)
    assert message.index("repair or replace the model") < message.index("raise the budget")
    assert "ia.conform.soundness(model)" in message


def test_the_default_budget_is_small_enough_to_fail_fast() -> None:
    import inspect

    assert DEFAULT_MAX_STATES == 50_000
    for function in (
        conform.alignments,
        conform.fitness,
        conform.precision,
        conform.generalization,
        conform.quality,
    ):
        signature = inspect.signature(function)
        assert signature.parameters["max_states"].default == 50_000, function


# ---------------------------------------------------------------------- end of a case


def silent_end_game(net: ia.PetriNet, start: tuple[int, ...]) -> tuple[int, int]:
    """Reference: one breadth-first search over all silent moves from ``start``.

    Returns the smallest distance to the final marking that silent transitions can reach
    and the fewest transitions needed for it.
    """
    compiled = compile_model(net, "test")
    final = compiled.markings[compiled.final]

    def distance(mid: int) -> int:
        return sum(abs(a - b) for a, b in zip(compiled.markings[mid], final, strict=True))

    first = compiled.intern(start)
    depth = {first: 0}
    queue = deque([first])
    best = (distance(first), 0)
    while queue:
        current = queue.popleft()
        best = min(best, (distance(current), depth[current]))
        for _, following in compiled.silent_steps(current):
            if following not in depth:
                depth[following] = depth[current] + 1
                queue.append(following)
    return best


@settings(max_examples=60)
@given(
    ist.process_trees(max_leaves=6),
    st.lists(ist.traces(max_length=6), min_size=1, max_size=4),
)
def test_the_end_of_a_case_is_settled_as_one_search_over_all_silent_moves_would(
    tree: ia.ProcessTree, traces: list[tuple[str, ...]]
) -> None:
    """Independent groups of tokens are searched separately; the outcome must not change."""
    from intarsia.conform._replay import Replayer

    net = ia.convert.to_petri(tree)
    compiled = compile_model(net, "test")
    replayer = Replayer(compiled, 10_000)
    final = compiled.markings[compiled.final]
    seen = {compiled.initial}
    for trace in traces:
        mid = compiled.initial
        for activity in trace:
            label = compiled.label_index.get(activity)
            if label is None:
                continue
            mid = replayer.records[replayer.event(mid, label, -1)].target
            seen.add(mid)
    for mid in seen:
        start = compiled.markings[mid]
        want_distance, want_steps = silent_end_game(net, start)
        vector = start
        steps = 0
        for transitions, places in replayer._parts(start):
            for t in replayer._settle(transitions, places, tuple(start[p] for p in places)):
                assert compiled.label_of[t] < 0
                assert all(vector[p] >= w for p, w in compiled.pre[t])  # really enabled
                vector = compiled.fire(vector, t)
                steps += 1
        got_distance = sum(abs(a - b) for a, b in zip(vector, final, strict=True))
        assert (got_distance, steps) == (want_distance, want_steps), (str(tree), start)
