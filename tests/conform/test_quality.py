"""Fitness, precision, generalization, simplicity and the combined quality table."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import intarsia as ia
from intarsia.conform import fitness, generalization, precision, quality, simplicity
from intarsia.testing import strategies as ist

# replay on duplicate labels is tested on purpose; the warning has a test of its own
pytestmark = pytest.mark.filterwarnings("ignore::intarsia.conform.InexactReplayWarning")


def flower(activities: str | tuple[str, ...]) -> ia.ProcessTree:
    """A model that allows every sequence over ``activities``."""
    return ia.loop(ia.tau(), *activities)


def exact_model(log: ia.EventLog) -> ia.ProcessTree:
    """A model whose language is exactly the set of variants of ``log``."""
    variants = [
        ia.seq(*variant) if len(variant) > 1 else ia.ProcessTree.leaf(variant[0])
        for variant in log.to_variants()
    ]
    return ia.xor(*variants) if len(variants) > 1 else variants[0]


# ---------------------------------------------------------------------- fitness


def test_fitness_by_both_methods() -> None:
    log = ia.EventLog.from_text("abd*3, acd, ad")
    model = ia.seq("a", ia.xor("b", "c"), "d")
    # alignments: one model move in "ad"; worst case = 4 * (3 + 3) + (2 + 3)
    assert fitness(log, model=model) == pytest.approx(1 - 1 / 29)
    assert log | fitness(model=model, method="alignments") == pytest.approx(1 - 1 / 29)
    # token replay: "ad" misses one token and leaves one; 19 produced and consumed overall
    assert fitness(log, model=model, method="token_replay") == pytest.approx(1 - 1 / 19)
    assert fitness(log, model=model, costs={"model": 3}) == pytest.approx(1 - 3 / (4 * 12 + 11))
    with pytest.raises(ia.OptionError, match="'alignments', 'token_replay'.*Did you mean"):
        fitness(log, model=model, method="replay")  # type: ignore[arg-type]
    assert math.isnan(fitness(ia.EventLog.from_traces([]), model=model))
    assert math.isnan(fitness(ia.EventLog.from_traces([]), model=model, method="token_replay"))


def test_fitness_of_discovered_models_on_request_handling() -> None:
    log = ia.datasets.request_handling()
    assert fitness(log, model=ia.discover.inductive(log)) == 1.0
    assert fitness(log, model=ia.discover.dfg(log)) == 1.0
    assert fitness(log, model=ia.discover.alpha(log)) == pytest.approx(0.75)
    assert fitness(log, model=ia.discover.heuristics(log)) == pytest.approx(67 / 72)


# ---------------------------------------------------------------------- precision


def test_precision_by_hand() -> None:
    log = ia.EventLog.from_text("abd*3, acd")
    exact = ia.seq("a", ia.xor("b", "c"), "d")
    assert float(precision(log, model=exact)) == 1.0
    # the flower allows all four activities after every prefix; the log continues with
    # one activity after <>, ab, ac and with two after a: (4 + 8 + 3 + 1) / (12 * 4)
    result = precision(log, model=flower("abcd"))
    assert result.value == pytest.approx(16 / 48)
    assert float(result) == result.value
    by_prefix = {row["prefix"]: row for row in result.table().rows()}
    assert by_prefix[()]["escaping"] == ("b", "c", "d")
    assert by_prefix[("a",)]["cases"] == 4
    assert by_prefix[("a",)]["observed"] == 2
    assert by_prefix[("a", "b")]["cases"] == 3
    assert ("a", "b", "d") not in by_prefix  # nothing continues after a complete trace
    assert repr(result) == "Precision(0.3333 · 6 prefixes)"
    # a model that allows one extra branch: after a, {b, c, e} allowed and {b, c} seen
    wider = ia.seq("a", ia.xor("b", "c", "e"), "d")
    assert precision(log, model=wider).value == pytest.approx((4 + 8 + 3 + 1) / (4 + 12 + 3 + 1))


def test_precision_uses_alignments_for_non_fitting_cases() -> None:
    model = ia.seq("a", ia.xor("b", "c"), "d")
    fitting = ia.EventLog.from_text("abd*3, acd")
    # "ad" is aligned to a-b-d, "xabd" to a-b-d: they add weight to prefixes already seen
    noisy = ia.EventLog.from_text("abd*3, acd, ad, xabd")
    aligned = precision(noisy, model=model, method="alignments")
    assert aligned == 1.0
    assert aligned.method == "alignments"
    assert aligned.covered == 1.0
    only_b = ia.EventLog.from_text("abd*3, ad")
    # after a the model allows b and c, the (aligned) log only shows b: (4 + 4 + 4) / (4 + 8 + 4)
    assert precision(only_b, model=model, method="alignments") == pytest.approx(12 / 16)
    assert precision(fitting, model=model, method="alignments") == 1.0
    assert precision(fitting, model=model) == 1.0


def test_precision_over_log_prefixes_stops_at_the_first_deviation() -> None:
    model = ia.seq("a", ia.xor("b", "c"), "d")
    only_b = ia.EventLog.from_text("abd*3, ad")
    # ⟨⟩: 4 cases, allowed {a}, seen {a}. ⟨a⟩: 4 cases, allowed {b, c}; the log goes on with
    # b (3 cases) and with d, which the model does not allow there: seen {b}.
    # ⟨a, b⟩: 3 cases, allowed {d}, seen {d}. The prefix ⟨a, d⟩ cannot be replayed: left out.
    result = precision(only_b, model=model)
    assert result == pytest.approx((4 * 1 + 4 * 1 + 3 * 1) / (4 * 1 + 4 * 2 + 3 * 1))
    assert result.method == "prefixes"
    assert result.covered == 1.0  # every event follows a prefix the model can replay
    assert set(result.prefixes) == {(), ("a",), ("a", "b"), ("a", "b", "d")}
    # a case that starts wrongly is not compared at all after its first event
    noisy = ia.EventLog.from_text("abd*3, acd, xabd")
    partly = precision(noisy, model=model)
    assert partly == 1.0
    assert partly.covered == pytest.approx(13 / 16)
    assert repr(partly) == "Precision(1.0000 · 6 prefixes · 81.2% of the events compared)"
    assert precision(noisy, model=model, method="alignments").covered == 1.0
    # an activity the model does not know is an ordinary deviation
    assert precision(ia.EventLog.from_text("b"), model=ia.seq("a")) == 0.0
    with pytest.raises(ia.OptionError, match="'prefixes', 'alignments'"):
        precision(noisy, model=model, method="etc")  # type: ignore[arg-type]


def test_precision_of_the_heuristics_net_of_the_request_log() -> None:
    # both numbers were confirmed with another implementation run as a black box
    log = ia.datasets.request_handling()
    model = ia.discover.heuristics(log)
    assert precision(log, model=model) == pytest.approx(48 / 65)
    assert precision(log, model=ia.discover.inductive(log)) == pytest.approx(0.5412844036697247)
    assert precision(log, model=model, method="alignments") == pytest.approx(0.5368421052631579)
    assert quality(log, model=model)["precision"][0] == pytest.approx(48 / 65)
    table = quality(log, model=model, precision_method="alignments")
    assert table["precision"][0] == pytest.approx(0.5368421052631579)


def test_precision_is_a_number() -> None:
    log = ia.EventLog.from_text("abd*3, acd")
    result = precision(log, model=flower("abcd"))
    assert isinstance(result, float)
    assert result == pytest.approx(1 / 3)
    assert result.value == float(result)
    assert type(result.value) is float
    assert f"{result:.2f}" == "0.33"
    assert round(result, 3) == 0.333
    assert result < 0.5 < result + 0.5
    assert result * 3 == pytest.approx(1.0)
    assert float(np.mean([result, precision(log, model=ia.seq("a", ia.xor("b", "c"), "d"))])) == (
        pytest.approx(2 / 3)
    )
    assert sorted([result, 0.1, 0.9]) == [0.1, result, 0.9]
    assert np.array([result, result]).dtype == np.float64
    again = pickle.loads(pickle.dumps(result))
    assert again == result
    assert again.prefixes == result.prefixes
    assert again.table() == result.table()
    assert again.method == "prefixes"
    assert not result.weights.flags.writeable
    assert repr(result) == "Precision(0.3333 · 6 prefixes)"
    assert str(result).splitlines()[0] == repr(result)
    assert "<table" in result._repr_html_()
    assert result.table().units == {"cases": "count", "allowed": "count", "observed": "count"}


def test_precision_with_duplicate_labels_and_silent_transitions() -> None:
    # two branches start with the same label: after "a" the model is in either of them
    model = ia.xor(ia.seq("a", "b"), ia.seq("a", "c"))
    assert precision(ia.EventLog.from_text("ab, ac"), model=model).value == 1.0
    assert precision(ia.EventLog.from_text("ab*2"), model=model).value == pytest.approx(4 / 6)
    # an optional activity: after a both b and c are allowed
    optional = ia.seq("a", ia.xor("b", ia.tau()), "c")
    assert precision(ia.EventLog.from_text("abc, ac"), model=optional).value == 1.0
    assert precision(ia.EventLog.from_text("ac"), model=optional).value == pytest.approx(2 / 3)


def test_flower_model_fits_everything_and_is_imprecise() -> None:
    log = ia.datasets.simple("L1")
    model = flower(log.activities)
    assert fitness(log, model=model) == 1.0
    assert fitness(log, model=model, method="token_replay") == 1.0
    assert precision(log, model=model).value == pytest.approx(7 / 23)
    table = quality(log, model=model)
    assert table["fitness"][0] == 1.0
    assert table["precision"][0] < 0.35


def test_precision_edge_cases() -> None:
    empty = precision(ia.EventLog.from_traces([]), model=ia.seq("a", "b"))
    assert math.isnan(empty.value)
    assert empty.table().n_rows == 0
    # nothing can be aligned to a visible run: the model side is empty, nothing escapes
    assert precision(ia.EventLog.from_text("ab"), model=ia.tau()).value == 1.0
    with pytest.raises(ia.ModelError):
        precision(ia.EventLog.from_text("ab"), model=42)  # type: ignore[arg-type]


@given(ist.event_logs(min_cases=1, max_cases=6, max_length=6))
def test_a_model_of_exactly_the_variants_has_precision_one(log: ia.EventLog) -> None:
    model = exact_model(log)
    assert fitness(log, model=model) == 1.0
    assert precision(log, model=model).value == 1.0


@settings(max_examples=40)
@given(
    ist.process_trees(max_leaves=5, allow_loops=False),
    st.lists(ist.traces(max_length=5), min_size=1, max_size=4),
)
def test_precision_matches_a_definition_over_the_language(
    tree: ia.ProcessTree, traces: list[tuple[str, ...]]
) -> None:
    language = tree.language()
    log = ia.EventLog.from_traces(traces)
    result = ia.conform.alignments(log, model=tree)
    numerator = denominator = 0
    for variant, count in enumerate(result.counts.tolist()):
        run = result.model_trace(variant)
        assert run in language
        for cut in range(len(run)):
            prefix = run[:cut]
            allowed = {w[cut] for w in language if w[:cut] == prefix and len(w) > cut}
            observed = {
                other[cut]
                for v in range(result.n_variants)
                if (other := result.model_trace(v))[:cut] == prefix and len(other) > cut
            }
            assert observed <= allowed
            numerator += count * len(observed)
            denominator += count * len(allowed)
    expected = 1.0 if denominator == 0 else numerator / denominator
    got = precision(log, model=tree, method="alignments")
    assert got.value == pytest.approx(expected)
    assert 0.0 <= got.value <= 1.0
    assert all(seen <= allowed for seen, allowed in zip(got.observed, got.allowed, strict=True))


# ---------------------------------------------------------------------- generalization, simplicity


def test_generalization_by_hand() -> None:
    model = ia.seq("a", ia.xor("b", "c"), "d")
    # executions: a 2, b 1, c 1, d 2 -> 1 - (2 / sqrt(2) + 2) / 4
    assert generalization(ia.EventLog.from_text("abd, acd"), model=model) == pytest.approx(
        1 - (2 / math.sqrt(2) + 2) / 4
    )
    # c never fires: it counts as 1
    assert generalization(ia.EventLog.from_text("abd*4"), model=model) == pytest.approx(
        1 - (3 / 2 + 1) / 4
    )
    more = generalization(ia.EventLog.from_text("abd*50, acd*50"), model=model)
    assert more == pytest.approx(1 - (2 / 10 + 2 / math.sqrt(50)) / 4)
    assert math.isnan(generalization(ia.EventLog.from_traces([]), model=model))
    bare = ia.PetriNet(["p"], initial_marking=["p"], final_marking=["p"])
    assert generalization(ia.EventLog.from_text("a"), model=bare) == 1.0


def test_simplicity_by_hand() -> None:
    # a sequence of three: 4 places + 3 transitions, 6 arcs -> mean degree 12 / 7 < 2
    assert simplicity(ia.seq("a", "b", "c")) == 1.0
    assert ia.seq("a", "b", "c") | simplicity() == 1.0
    net = ia.convert.to_petri(ia.par("a", "b", "c"))
    arcs, nodes = len(net.arcs), len(net.places) + len(net.transitions)
    assert simplicity(net) == pytest.approx(1 / (1 + max(2 * arcs / nodes - 2, 0)))
    assert simplicity(ia.par("a", "b", "c")) == simplicity(net)
    log = ia.datasets.request_handling()
    assert 0 < simplicity(ia.discover.dfg(log)) <= 1
    assert 0 < simplicity(ia.discover.heuristics(log)) <= 1
    assert simplicity(ia.PetriNet()) == 1.0
    with pytest.raises(ia.PieceError):
        simplicity(log)  # type: ignore[arg-type]


# ---------------------------------------------------------------------- quality


def test_quality_table() -> None:
    log = ia.datasets.request_handling()
    model = ia.discover.inductive(log)
    table = log | quality(model=model)
    assert table.columns == ("fitness", "precision", "f_score", "generalization", "simplicity")
    assert table.n_rows == 1
    row = table.row(0)
    assert row["fitness"] == fitness(log, model=model) == 1.0
    assert row["precision"] == pytest.approx(precision(log, model=model).value)
    assert row["generalization"] == pytest.approx(generalization(log, model=model))
    assert row["simplicity"] == pytest.approx(simplicity(model))
    assert row["f_score"] == pytest.approx(
        2 * row["fitness"] * row["precision"] / (row["fitness"] + row["precision"])
    )
    alpha = quality(log, model=ia.discover.alpha(log)).row(0)
    assert alpha["fitness"] == pytest.approx(0.75)
    assert 0 < alpha["f_score"] < 1


def test_quality_of_an_empty_log_and_a_hopeless_model() -> None:
    empty = quality(ia.EventLog.from_traces([]), model=ia.seq("a", "b")).row(0)
    assert math.isnan(empty["fitness"])
    assert math.isnan(empty["precision"])
    assert empty["simplicity"] == 1.0
    hopeless = quality(ia.EventLog.from_text("xy"), model=ia.tau()).row(0)
    assert hopeless["fitness"] == 0.0
    assert hopeless["f_score"] == 0.0


@settings(max_examples=30)
@given(ist.process_trees(max_leaves=5), st.lists(ist.traces(max_length=5), min_size=1, max_size=4))
def test_all_measures_stay_in_range(tree: ia.ProcessTree, traces: list[tuple[str, ...]]) -> None:
    row = quality(ia.EventLog.from_traces(traces), model=tree).row(0)
    for name in ("fitness", "precision", "f_score", "generalization", "simplicity"):
        assert 0.0 <= row[name] <= 1.0, name
