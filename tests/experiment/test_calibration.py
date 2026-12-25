"""Do the error rates hold? Simulated experiments with fixed seeds."""

from __future__ import annotations

import math

import numpy as np
import pytest

import intarsia as ia
from intarsia.experiment import (
    activities,
    case_length,
    compare_logs,
    compare_process,
    duration,
    reach,
    stats,
    time_to,
)

RUNS = 300
SPREAD = 1.2  # log-scale standard deviation of a case's pace: a heavy tail


def simulate(
    n: int, rng: np.random.Generator, *, pay: float = 0.4, slow: float = 1.0
) -> ia.EventLog:
    """Cases with many dependent events: each has its own pace and its own habits."""
    lengths = 2 + np.minimum(rng.geometric(0.12, n), 60)
    case = np.repeat(np.arange(n), lengths)
    ends = np.cumsum(lengths) - 1
    habit = rng.random(n)
    labels = np.where(rng.random(case.size) < habit[case], "check", "fix").astype("<U6")
    labels[ends - lengths + 1] = "open"
    paid = rng.random(n) < pay
    labels[ends[paid]] = "pay"
    gaps = rng.exponential(1, case.size) * rng.lognormal(0, SPREAD, n)[case] * 100 * slow
    clock = np.cumsum(gaps)
    clock -= np.repeat(clock[ends - lengths + 1], lengths)
    return ia.EventLog.from_columns(
        {
            "case_id": case,
            "activity": labels,
            "timestamp": np.datetime64("2024-01-01", "ns") + (clock * 1e9).astype("m8[ns]"),
            "gap": gaps,
        }
    )


def two_events(durations: np.ndarray, paid: np.ndarray) -> ia.EventLog:
    """One case per duration, so the true mean is known."""
    n = durations.shape[0]
    clock = np.zeros((n, 2))
    clock[:, 1] = durations
    return ia.EventLog.from_columns(
        {
            "case_id": np.repeat(np.arange(n), 2),
            "activity": np.column_stack(
                (np.full(n, "view"), np.where(paid, "pay", "exit"))
            ).ravel(),
            "timestamp": np.datetime64("2024-01-01", "ns") + (clock.ravel() * 1e9).astype("m8[ns]"),
        }
    )


@pytest.mark.parametrize(("n_a", "n_b"), [(150, 150), (50, 400)])
def test_false_positive_rate_and_uniform_pvalues(n_a: int, n_b: int) -> None:
    metrics = [
        duration(),
        duration(stat="median"),
        case_length(),
        reach("pay"),
        time_to("pay"),
        activities(),
    ]
    pvalues, naive = [], []
    for run in range(RUNS):
        rng = np.random.default_rng([run, n_a])
        a, b = simulate(n_a, rng), simulate(n_b, rng)
        result = compare_logs(a, b, metrics=metrics, correction="none", n_resamples=300, seed=run)
        pvalues.append([c.pvalue for c in result])
        naive.append(stats.welch_t(a["gap"], b["gap"]).pvalue)
    table = np.array(pvalues)
    # 0.05 plus 3 standard errors of the simulation is 0.088.
    rates = (table <= 0.05).mean(axis=0)
    assert (rates <= 0.088).all(), dict(zip([m.name for m in metrics], rates, strict=True))
    assert (rates >= 0.01).all()
    for column, m in zip(table.T, metrics, strict=True):
        if m.name != "duration (median)":  # the bootstrap of a median is a little conservative
            uniform = np.linspace(0, 1, 20_001)
            assert stats.kolmogorov_smirnov(column, uniform).pvalue > 1e-3, m.name
    # Treating the events as independent finds "effects" in half of these null experiments.
    assert np.mean(np.array(naive) <= 0.05) > 0.3


def test_intervals_cover_the_truth_and_power_grows() -> None:
    lift, faster = 0.12, 1.4
    true_gap = 100 * math.exp(0.5) * (faster - 1)
    covered = {"duration": 0, "median": 0, "reach(pay)": 0}
    power = []
    true_median = 100 * (faster - 1)
    for n in (100, 400):
        found = 0
        for run in range(RUNS):
            rng = np.random.default_rng([run, n])
            a = two_events(100 * rng.lognormal(0, 1, n), rng.random(n) < 0.3)
            b = two_events(100 * faster * rng.lognormal(0, 1, n), rng.random(n) < 0.3 + lift)
            result = compare_logs(
                a,
                b,
                metrics=[duration(), duration(stat="median").named("median"), reach("pay")],
                correction="none",
                n_resamples=300,
                seed=run,
            )
            for name, truth in (
                ("duration", true_gap),
                ("median", true_median),
                ("reach(pay)", lift),
            ):
                low, high = result[name].ci
                covered[name] += low <= truth <= high
            found += result["reach(pay)"].significant
        power.append(found / RUNS)
    for name, hits in covered.items():
        assert 0.92 <= hits / (2 * RUNS) <= 0.98, name
    planned = [stats.power_proportions(0.3, 0.3 + lift, n_a=n).power for n in (100, 400)]
    assert power == pytest.approx(planned, abs=0.09)
    assert power[1] > power[0] + 0.3


def test_the_difference_map_keeps_its_error_rate() -> None:
    pvalues: dict[str, list[float]] = {"case_share": [], "probability": [], "mean_duration": []}
    flagged = 0
    for run in range(150):
        rng = np.random.default_rng([run, 7])
        logs = [simulate(50, rng), simulate(300, rng)]
        found = compare_process(logs, n_resamples=300)
        for test, collected in pvalues.items():
            collected.extend(found.edge_metrics[f"{test}_pvalue"].values())
        flagged += max(found.edge_metrics["significant"].values()) > 0
    for test, values in pvalues.items():
        assert 0.02 <= np.mean(np.array(values) <= 0.05) <= 0.08, test
    assert flagged / 150 <= 0.11
