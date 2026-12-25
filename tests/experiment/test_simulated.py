"""End to end: experiments simulated with `intarsia.simulate`, whose true effects are known."""

from __future__ import annotations

import math

import numpy as np
import pytest

import intarsia as ia
from intarsia import simulate as sim
from intarsia.experiment import ab_test, duration, reach, stats, time_between

SHOP = sim.Process(
    ia.seq("visit", "browse", ia.xor("buy", ia.tau())),
    probabilities={"buy": 0.30},
    waits={"browse": sim.exponential("5min"), "buy": sim.exponential("1min")},
)
CHANGES = {"probabilities": {"buy": 0.36}, "scale_waits": {"browse": 0.8}}
METRICS = {"buys": reach("buy"), "browsing": time_between("visit", "browse")}
TRUTH = {"buys": 0.06, "browsing": -60.0}


def test_the_next_call_after_a_simulated_experiment() -> None:
    log = sim.ab_test(SHOP, effects=CHANGES, n_cases=8000, seed=1)
    result = ia.experiment.ab_test(log, metrics=METRICS, seed=0)
    assert result == ab_test(log, by="arm", metrics=METRICS, seed=0)
    assert [name for name, _ in result.arms] == ["control", "treatment"]
    assert result.srm_ok
    for name, truth in TRUTH.items():
        assert result[name].significant
        assert result[name].ci[0] <= truth <= result[name].ci[1]
    uneven = sim.ab_test(SHOP, effects=CHANGES, n_cases=8000, split=0.2, seed=1)
    assert not ab_test(uneven, metrics=reach("buy")).srm_ok
    planned = {"control": 0.8, "treatment": 0.2}
    assert ab_test(uneven, metrics=reach("buy"), split=planned).srm_ok
    # Names that do not tell which arm is the control have to be explained.
    named = sim.ab_test({"old page": SHOP, "new page": SHOP}, n_cases=200, seed=1)
    with pytest.raises(ia.OptionError, match="control='new page' or control='old page'"):
        ab_test(named, metrics=reach("buy"))
    assert ab_test(named, metrics=reach("buy"), control="old page").arms[0][0] == "old page"


def test_effects_are_found_as_often_as_planned() -> None:
    """At the planned size, 80% of the experiments find the effect."""
    runs = 250
    spread = math.sqrt((300**2 + 240**2) / 2)  # an exponential's sd equals its mean
    plans = {
        "buys": stats.sample_size_proportions(0.30, 0.36, power=0.8).n_a,
        "browsing": stats.sample_size_means(60, sd=spread, power=0.8).n_a,
    }
    for name, n in plans.items():
        hits = covered = 0
        for seed in range(runs):
            log = sim.ab_test(SHOP, effects=CHANGES, n_cases=2 * n, seed=seed)
            found = ab_test(log, metrics={name: METRICS[name]}, seed=0)[name]
            hits += found.significant
            covered += found.ci[0] <= TRUTH[name] <= found.ci[1]
        # Three standard errors of the simulation: 0.076 and 0.041.
        assert hits / runs == pytest.approx(0.8, abs=0.076), name
        assert covered / runs == pytest.approx(0.95, abs=0.041), name


def test_scenarios_are_paired() -> None:
    covered = dict.fromkeys(TRUTH, 0)
    widths = []
    runs = 150
    for seed in range(runs):
        logs = sim.scenarios(SHOP, {"new": CHANGES}, n_cases=400, seed=seed)
        paired = ab_test(logs, metrics=METRICS, paired=True, seed=0)
        assert paired.arms[0][0] == "baseline"
        plain = ab_test(logs, metrics=METRICS, split=None, seed=0)
        for name, truth in TRUTH.items():
            low, high = paired[name].ci
            covered[name] += low <= truth <= high
        widths.append([np.ptp(r[name].ci) for r in (paired, plain) for name in TRUTH])
    for name, hits in covered.items():
        assert hits / runs == pytest.approx(0.95, abs=0.054), name
    # Intervals are several times narrower: as if there were many times as many cases.
    buys, browsing, buys_plain, browsing_plain = np.mean(widths, axis=0)
    assert buys_plain > 2 * buys
    assert browsing_plain > 4 * browsing


def test_queues_need_replications() -> None:
    """Cases that share a queue are not independent; runs with different seeds are."""
    desk = sim.Process(
        ia.seq("arrive", "serve"),
        durations={"serve": sim.exponential("20min")},
        arrivals="2/h",
        resources={"clerk": 1},
        performed_by={"serve": "clerk"},
    )
    means, single = [], []
    for seed in range(20):
        logs = sim.scenarios(
            desk, {"fast": {"scale_durations": {"serve": 0.9}}}, n_cases=1000, seed=seed
        )
        means.append([log.case_durations().mean() for log in logs.values()])
        single.append(np.ptp(ab_test(logs, metrics=duration(), paired=True)["duration"].ci))
    before, after = np.array(means).T
    replicated = stats.paired_t(before, after)
    assert replicated.pvalue is not None
    assert replicated.pvalue < 0.001
    # The interval of a single run claims far more precision than 20 runs show it has.
    assert np.std(after - before, ddof=1) > 2 * np.mean(single) / (2 * 1.96)
