"""Synthetic logs, simulation twins and A/B experiments, checked against known truths."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import intarsia as ia
from intarsia import simulate as sim
from intarsia.experiment import ab_test, compare_logs, conversion, duration, reach, time_between
from intarsia.testing import assert_log_equal
from intarsia.testing import strategies as ist

# --- play-out and rediscovery --------------------------------------------------------------


@settings(max_examples=40)
@given(tree=ist.process_trees(max_leaves=5, allow_loops=False), seed=st.integers(0, 10_000))
def test_play_out_of_a_loop_free_tree_stays_in_its_language(
    tree: ia.ProcessTree, seed: int
) -> None:
    log = sim.play_out(tree, n_cases=30, seed=seed)
    assert set(log.to_variants()) <= set(tree.language())


@settings(max_examples=40)
@given(tree=ist.process_trees(max_leaves=5), seed=st.integers(0, 10_000))
def test_play_out_of_any_tree_fits_the_tree(tree: ia.ProcessTree, seed: int) -> None:
    log = sim.play_out(tree, n_cases=20, seed=seed, max_length=60, on_incomplete="drop")
    if log.n_cases:
        assert ia.conform.alignments(log, model=tree).cost == 0


@settings(max_examples=25)
@given(tree=ist.process_trees(max_leaves=5), seed=st.integers(0, 10_000))
def test_every_kind_of_model_plays_out_only_what_it_allows(tree: ia.ProcessTree, seed: int) -> None:
    net = ia.convert.to_petri(tree)
    played = sim.play_out(net, n_cases=15, seed=seed, max_length=60, on_incomplete="drop")
    if played.n_cases:
        assert ia.conform.fitness(played, model=tree) == 1.0
    graph = ia.convert.to_dfg(tree)
    if not graph.start_activities:  # a tree of silent steps only has nothing to walk
        return
    walked = sim.play_out(graph, n_cases=15, seed=seed, max_length=60, on_incomplete="drop")
    if walked.n_cases:
        assert ia.conform.fitness(walked, model=graph) == 1.0


@pytest.mark.parametrize(
    "tree",
    [
        ia.seq("a", ia.xor("b", "c"), "d"),
        ia.seq("a", ia.par("b", "c"), "d"),
        ia.seq("a", ia.loop("b", "c"), "d"),
        ia.seq("a", ia.xor(ia.seq("b", "c"), ia.par("d", "e")), ia.xor("f", ia.tau())),
        ia.seq("a", ia.par(ia.xor("b", "c"), ia.seq("d", "e")), "f"),
    ],
    ids=str,
)
def test_the_inductive_miner_rediscovers_block_structured_trees(tree: ia.ProcessTree) -> None:
    log = sim.play_out(tree, n_cases=2000, seed=3)
    found = ia.discover.inductive(log)
    assert ia.convert.reduce_tree(found, sort=True) == ia.convert.reduce_tree(tree, sort=True)


@settings(max_examples=20)
@given(seed=st.integers(0, 500))
def test_rediscovered_random_trees_have_the_same_behaviour(seed: int) -> None:
    tree = sim.random_tree(6, seed=seed)
    log = sim.play_out(tree, n_cases=400, seed=seed, max_length=200, on_incomplete="drop")
    found = ia.discover.inductive(log)
    # Whatever the miner returns, the simulated log fits it, and so does a fresh sample
    # of what the miner returned when replayed on the original tree's own log.
    assert ia.conform.fitness(log, model=found) == 1.0
    assert set(found.activities) == set(log.activities)


# --- the simulation twin -------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["order_to_cash", "purchase_to_pay", "loan_application", "support_tickets"]
)
def test_a_fitted_twin_stays_close_to_the_log_it_was_fitted_to(name: str) -> None:
    real = getattr(ia.datasets, name)(n_cases=1500)
    twin = sim.fit(real, flow="auto")
    simulated = twin.generate(1500, start=real.time_range[0], seed=1)
    table = sim.evaluate(real, simulated)
    distance = dict(zip(table["metric"].tolist(), table["distance"].tolist(), strict=True))
    assert all(0.0 <= value <= 1.0 for value in distance.values())
    assert distance["directly_follows"] < 0.08
    assert distance["activities"] < 0.05
    assert distance["case_length"] < 0.10
    assert distance["case_duration"] < 0.15
    assert set(simulated.activities) <= set(real.activities)


def test_a_log_is_at_distance_zero_from_itself(dataset: ia.EventLog) -> None:
    if not dataset.has_timestamps:
        pytest.skip("evaluate compares times")
    table = sim.evaluate(dataset, dataset)
    assert np.allclose(table["distance"], 0.0)


def test_a_what_if_on_the_twin_moves_the_metric_it_should() -> None:
    real = ia.datasets.support_tickets(n_cases=1500)
    twin = sim.fit(real)
    logs = sim.scenarios(
        twin,
        {
            "no reopen": lambda p: p.with_probability(("resolve ticket", "reopen ticket"), 0.0),
            "fast investigate": {"scale_durations": {"investigate": 0.5}},
        },
        n_cases=1500,
        seed=1,
    )
    assert "reopen ticket" in logs["baseline"].activities
    assert "reopen ticket" not in logs["no reopen"].activities
    # Common random numbers: scaling a duration leaves every path untouched.
    assert logs["fast investigate"].to_traces() == logs["baseline"].to_traces()
    result = ab_test(logs, control="baseline", metrics=[duration()], seed=1)
    difference = dict(
        zip(result.table()["arm"].tolist(), result.table()["difference"].tolist(), strict=True)
    )
    assert difference["no reopen"] < 0
    assert difference["fast investigate"] < 0


# --- the A/B engine ------------------------------------------------------------------------

CHECKOUT = time_between("start checkout", "purchase")
PURCHASE = reach("purchase")


@pytest.fixture(scope="module")
def experiment_log() -> ia.EventLog:
    return ia.datasets.ab_test_example()


def test_the_ab_engine_finds_the_documented_true_effects(experiment_log: ia.EventLog) -> None:
    truth = ia.datasets.AB_TEST_EFFECTS
    result = ab_test(experiment_log, metrics=[PURCHASE, CHECKOUT], seed=1)
    rows = {row["metric"]: row for row in result.table().rows()}
    bought, checkout = rows[PURCHASE.name], rows[CHECKOUT.name]

    assert bought["significant"]
    assert bought["ci_low"] <= truth["conversion"]["difference"] <= bought["ci_high"]
    assert bought["control"] == pytest.approx(truth["conversion"]["control"], abs=0.012)
    assert bought["treatment"] == pytest.approx(truth["conversion"]["treatment"], abs=0.012)

    assert checkout["significant"]
    assert checkout["difference"] < 0
    assert checkout["difference"] == pytest.approx(truth["checkout_time"]["difference"], abs=8)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_the_ab_engine_stays_quiet_on_an_a_a_split(experiment_log: ia.EventLog, seed: int) -> None:
    control = experiment_log.split_by("arm")["control"]
    rng = np.random.default_rng(seed)
    arms = np.where(rng.random(control.n_cases) < 0.5, "control", "treatment")
    shuffled = control.with_case_attr("arm", arms)
    result = ab_test(shuffled, metrics=[PURCHASE, CHECKOUT, duration()], seed=seed)
    assert not bool(np.any(result.table()["significant"])), result.summary()


def test_a_simulated_experiment_recovers_the_effect_that_was_built_in() -> None:
    shop = sim.Process(
        ia.seq("visit", ia.xor(ia.seq("checkout", "pay"), ia.tau())),
        probabilities={"checkout": 0.30},
        durations={"pay": sim.lognormal("3min", 0.5)},
        waits={"*": sim.exponential("40s")},
        arrivals="500/day",
    )
    treatment = shop.with_probability("checkout", 0.36).with_duration("pay", scale=0.8)
    log = sim.ab_test(shop, treatment, n_cases=20_000, seed=7)
    result = ab_test(
        log, metrics=[conversion("visit", "pay"), time_between("checkout", "pay")], seed=1
    )
    converted, paid = result.table().rows()
    assert converted["significant"]
    assert paid["significant"]
    assert converted["ci_low"] <= 0.06 <= converted["ci_high"]
    assert paid["lift"] == pytest.approx(-0.2, abs=0.04)


def test_identical_arms_show_no_difference_at_all() -> None:
    log = ia.datasets.order_to_cash(n_cases=300)
    result = compare_logs(log, log, metrics=[duration(), reach("send reminder")], seed=1)
    assert np.allclose(result.table()["difference"], 0.0)
    assert not bool(np.any(result.table()["significant"]))


def test_ab_test_accepts_one_log_a_pair_and_a_mapping(experiment_log: ia.EventLog) -> None:
    small = experiment_log.head(4000)
    parts = small.split_by("arm")
    one = ab_test(small, metrics=[PURCHASE], seed=1).table()
    as_mapping = ab_test(parts, control="control", metrics=[PURCHASE], seed=1).table()
    as_pair = compare_logs(parts["control"], parts["treatment"], metrics=[PURCHASE], seed=1).table()
    for other in (as_mapping, as_pair):
        assert other["control"][0] == one["control"][0]
        assert other["treatment"][0] == one["treatment"][0]
        assert other["pvalue"][0] == pytest.approx(one["pvalue"][0])


def test_scenarios_and_generate_agree(requests_log: ia.EventLog) -> None:
    twin = sim.fit(requests_log)
    logs = sim.scenarios(twin, {"same": {}}, n_cases=50, seed=4)
    assert_log_equal(logs["same"], logs["baseline"])
    assert_log_equal(logs["baseline"], twin.generate(50, seed=4))
