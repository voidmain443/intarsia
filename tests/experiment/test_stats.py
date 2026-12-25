"""The statistics toolkit against scipy (test oracle only) and first principles."""

from __future__ import annotations

import math
import pickle
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import intarsia as ia
from intarsia.experiment import _special, stats

RNG_SEEDS = range(25)


def _samples(seed: int, *, ties: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    m, n = rng.integers(2, 60, size=2)
    a, b = rng.lognormal(0, 1, m), rng.lognormal(rng.uniform(-1, 1), 1, n)
    if ties:
        a, b = np.round(a), np.round(b)
    return a, b


# ---------------------------------------------------------------------- special functions


@pytest.mark.parametrize("df", [1, 2, 3, 7.3, 30, 199.5, 1000, 1e5, 1e7])
def test_tails_match_scipy(ss: Any, df: float) -> None:
    for t in (0.0, 1e-6, 0.1, 1, 1.96, 3, 6, 20):
        assert _special.t_sf2(t, df) == pytest.approx(2 * ss.t.sf(t, df), rel=1e-9)
    for alpha in (0.2, 0.05, 0.01, 1e-6):
        assert _special.t_ppf2(alpha, df) == pytest.approx(ss.t.isf(alpha / 2, df), rel=1e-9)
    for factor in (0.01, 0.5, 0.99, 1.0, 1.01, 1.5, 3):
        expected = ss.chi2.sf(df * factor, df)
        assert _special.chi2_sf(df * factor, df) == pytest.approx(expected, rel=1e-7, abs=1e-300)


def test_other_special_functions(ss: Any, sp: Any) -> None:
    for x in (0.05, 0.3, 0.7, 0.999, 1.0, 1.5, 4):
        assert _special.kolmogorov_sf(x) == pytest.approx(sp.kolmogorov(x), rel=1e-9, abs=1e-13)
    for a, b, x in ((0.5, 0.5, 0.2), (3, 8, 0.9), (50, 2, 0.95), (2, 300, 1e-3)):
        assert _special.beta_i(a, b, x, 1 - x) == pytest.approx(sp.betainc(a, b, x), rel=1e-10)
    assert _special.norm_ppf(0) == -math.inf
    assert _special.norm_ppf(1) == math.inf
    assert _special.norm_ppf(0.975) == pytest.approx(ss.norm.ppf(0.975), rel=1e-12)
    assert _special.norm_sf(30) == pytest.approx(ss.norm.sf(30), rel=1e-10)
    assert (_special.gamma_q(2, 0), _special.gamma_q(2, math.inf)) == (1.0, 0.0)
    assert _special.t_sf2(math.inf, 5) == 0
    assert _special.t_sf2(1.5, math.inf) == pytest.approx(2 * ss.norm.sf(1.5))


# ---------------------------------------------------------------------- tests


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_two_sample_tests_match_scipy(ss: Any, seed: int, ties: bool) -> None:
    a, b = _samples(seed, ties=ties)
    if np.ptp(a) > 0 or np.ptp(b) > 0:
        ours, theirs = stats.welch_t(a, b), ss.ttest_ind(b, a, equal_var=False)
        assert ours.statistic == pytest.approx(theirs.statistic, rel=1e-10)
        assert ours.pvalue == pytest.approx(theirs.pvalue, rel=1e-9)
        assert ours.df == pytest.approx(theirs.df, rel=1e-10)
        interval = theirs.confidence_interval(0.95)
        assert ours.ci == pytest.approx((interval.low, interval.high), rel=1e-8)

    normal = ss.mannwhitneyu(b, a, method="asymptotic")
    ours = stats.mann_whitney(a, b, method="normal")
    assert (ours.statistic, ours.pvalue) == pytest.approx((normal.statistic, normal.pvalue))
    if not ties:
        exact = ss.mannwhitneyu(b, a, method="exact")
        assert stats.mann_whitney(a, b, method="exact").pvalue == pytest.approx(exact.pvalue)

    ks = ss.ks_2samp(a, b, method="exact")
    ours = stats.kolmogorov_smirnov(a, b)
    assert (ours.statistic, ours.pvalue) == pytest.approx((ks.statistic, ks.pvalue), rel=1e-8)


def test_mann_whitney_auto_and_degenerate(ss: Any) -> None:
    a, b = np.arange(5.0), np.arange(5.0) + 0.5
    assert "exact" in stats.mann_whitney(a, b).method
    assert stats.mann_whitney(a, b).pvalue == pytest.approx(ss.mannwhitneyu(b, a).pvalue)
    assert "normal" in stats.mann_whitney([1, 1, 2], [1, 2, 3]).method
    same = stats.mann_whitney([1, 1], [1, 1])
    assert (same.estimate, same.pvalue) == (0.5, 1.0)
    with pytest.raises(ValueError, match="method"):
        stats.mann_whitney(a, b, method="asymptotic")  # type: ignore[arg-type]


def test_kolmogorov_smirnov_small_tails_and_large_samples(ss: Any) -> None:
    a, b = np.arange(300.0), np.arange(300.0) + 200
    expected = ss.ks_2samp(a, b, method="exact").pvalue
    assert expected < 1e-50
    assert stats.kolmogorov_smirnov(a, b).pvalue == pytest.approx(expected, rel=1e-6)
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=12_000), rng.normal(0.02, 1, size=11_000)
    expected = ss.ks_2samp(a, b, method="asymp").pvalue
    assert stats.kolmogorov_smirnov(a, b).pvalue == pytest.approx(expected, abs=2e-3)
    assert stats.kolmogorov_smirnov([1, 2], [1, 2]).pvalue == 1


def test_welch_degenerate(ss: Any) -> None:
    same = stats.welch_t([0.1] * 5, [0.1] * 7)
    assert (same.statistic, same.pvalue, same.ci) == (0.0, 1.0, (0.0, 0.0))
    apart = stats.welch_t([1, 1], [2, 2])
    assert (apart.statistic, apart.pvalue) == (math.inf, 0.0)
    one_sided = stats.welch_t([1, 1, 1], [1, 2, 4])  # one constant arm: a one-sample t-test
    assert one_sided.pvalue == pytest.approx(ss.ttest_1samp([1, 2, 4], 1).pvalue)
    # Rounding noise in the mean of a constant must not look like an effect.
    tiny = stats.permutation_test([0.1] * 5, [0.1] * 7, statistic="t")
    assert (tiny.statistic, tiny.pvalue) == (0.0, 1.0)


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_proportions_match_scipy(ss: Any, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_a, n_b = (int(v) for v in rng.integers(1, 80, size=2))
    k_a, k_b = int(rng.integers(0, n_a + 1)), int(rng.integers(0, n_b + 1))
    table = np.array([[k_a, n_a - k_a], [k_b, n_b - k_b]])
    ours = stats.two_proportions(k_a, n_a, k_b, n_b)
    if (table.sum(axis=0) > 0).all():
        oracle = ss.chi2_contingency(table, correction=False)
        assert ours.statistic**2 == pytest.approx(oracle.statistic, abs=1e-10)
        assert ours.pvalue == pytest.approx(oracle.pvalue, rel=1e-9)
    else:
        assert (ours.statistic, ours.pvalue) == (0, 1)
    fisher = stats.fisher_exact(k_a, n_a, k_b, n_b)
    assert fisher.pvalue == pytest.approx(ss.fisher_exact(table).pvalue, rel=1e-8)
    # Newcombe's interval from scipy's Wilson intervals.
    wa = ss.binomtest(k_a, n_a).proportion_ci(method="wilson")
    wb = ss.binomtest(k_b, n_b).proportion_ci(method="wilson")
    p_a, p_b = k_a / n_a, k_b / n_b
    low = p_b - p_a - math.hypot(p_b - wb.low, wa.high - p_a)
    high = p_b - p_a + math.hypot(wb.high - p_b, p_a - wa.low)
    assert ours.ci == pytest.approx((low, high), abs=1e-9)
    assert fisher.ci == ours.ci


def test_newcombe_published_example() -> None:
    # Newcombe (1998), table II, example (a): 56/70 - 48/80, method 10.
    ci = stats.two_proportions(48, 80, 56, 70).ci
    assert ci == pytest.approx((0.0524, 0.3339), abs=5e-5)


@pytest.mark.parametrize("seed", RNG_SEEDS)
def test_contingency_tables_match_scipy(ss: Any, seed: int) -> None:
    rng = np.random.default_rng(seed)
    table = rng.integers(0, 30, size=tuple(rng.integers(2, 6, size=2)))
    table[:, 0] += 1
    kept = table[:, table.sum(axis=0) > 0]
    chi = ss.chi2_contingency(kept, correction=False)
    ours = stats.chi_square(table)
    assert (ours.statistic, ours.df) == pytest.approx((chi.statistic, chi.dof))
    assert ours.pvalue == pytest.approx(chi.pvalue, rel=1e-8)
    assert ours.estimate == pytest.approx(
        ss.contingency.association(kept, method="cramer"), abs=1e-9
    )
    g = ss.chi2_contingency(kept, correction=False, lambda_="log-likelihood")
    ours = stats.g_test(table)
    assert (ours.statistic, ours.pvalue) == pytest.approx((g.statistic, g.pvalue), rel=1e-8)


def test_contingency_degenerate_and_errors() -> None:
    assert stats.chi_square([[3, 0], [5, 0]]).pvalue == 1
    assert stats.g_test([[3], [5]]).pvalue == 1
    for bad, message in (
        ([1, 2], "two-dimensional"),
        ([[1, -1], [1, 1]], "negative"),
        ([[0, 0], [1, 2]], "every arm"),
    ):
        with pytest.raises(ia.SchemaError, match=message):
            stats.chi_square(bad)


def test_sample_ratio_matches_scipy(ss: Any) -> None:
    ours = stats.sample_ratio([480, 520, 130], expected=[0.45, 0.45, 0.1])
    total = 1130
    oracle = ss.chisquare([480, 520, 130], [0.45 * total, 0.45 * total, 0.1 * total])
    assert (ours.statistic, ours.pvalue) == pytest.approx((oracle.statistic, oracle.pvalue))
    assert stats.sample_ratio([10, 10]).pvalue == 1
    for bad in ({"expected": [1, 0]}, {"expected": [1, 1, 1]}):
        with pytest.raises(ia.SchemaError, match="expected"):
            stats.sample_ratio([5, 5], **bad)
    with pytest.raises(ia.SchemaError, match="sizes"):
        stats.sample_ratio([0, 0])


# ---------------------------------------------------------------------- resampling


@pytest.mark.parametrize("statistic", ["mean", "median", "t"])
@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
def test_exact_permutation_matches_scipy(ss: Any, statistic: str, alternative: str) -> None:
    functions = {
        "mean": lambda x, y, axis: np.mean(y, axis=axis) - np.mean(x, axis=axis),
        "median": lambda x, y, axis: np.median(y, axis=axis) - np.median(x, axis=axis),
        "t": lambda x, y, axis: ss.ttest_ind(y, x, equal_var=False, axis=axis).statistic,
    }
    for seed in range(6):
        rng = np.random.default_rng(seed)
        a, b = rng.normal(size=5), rng.normal(0.8, 1, size=4)
        ours = stats.permutation_test(a, b, statistic=statistic, alternative=alternative)  # type: ignore[arg-type]
        oracle = ss.permutation_test(
            (a, b), functions[statistic], vectorized=True, n_resamples=9999, alternative=alternative
        )
        assert "exact" in ours.method
        assert (ours.statistic, ours.pvalue) == pytest.approx((oracle.statistic, oracle.pvalue))


def test_random_permutation_matches_the_t_test_and_custom_functions(ss: Any) -> None:
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=60), rng.normal(0.4, 1, size=80)
    reference = ss.ttest_ind(b, a, equal_var=False).pvalue
    shuffled = stats.permutation_test(a, b, statistic="t", seed=1)
    assert shuffled.pvalue == pytest.approx(reference, abs=0.01)
    assert shuffled.pvalue == stats.permutation_test(a[::-1], b[::-1], statistic="t", seed=1).pvalue

    def gap(x: np.ndarray, y: np.ndarray) -> float:
        return float(y.mean() - x.mean())

    ours = stats.permutation_test(a, b, statistic=gap, n_resamples=500, seed=1)
    fast = stats.permutation_test(a, b, n_resamples=500, seed=1)
    assert ours.pvalue == pytest.approx(fast.pvalue, abs=0.02)
    assert ours.statistic == fast.statistic
    with pytest.raises(ia.OptionError, match="statistic"):
        stats.permutation_test(a, b, statistic="var")
    with pytest.raises(ValueError, match="alternative"):
        stats.permutation_test(a, b, alternative="up")  # type: ignore[arg-type]


@pytest.mark.parametrize("statistic", ["mean", "median", "p90"])
def test_bootstrap_intervals_match_scipy_on_the_same_replicates(ss: Any, statistic: str) -> None:
    rng = np.random.default_rng(5)
    x = rng.lognormal(size=40)
    q = stats.quantile_of(statistic)

    def function(v: np.ndarray, axis: int = -1) -> np.ndarray:
        return np.mean(v, axis=axis) if q is None else np.quantile(v, q, axis=axis)

    replicates = stats.bootstrap_distribution(x, statistic, 3000, np.random.default_rng(1))
    for method in ("bca", "percentile"):
        ours = stats.bootstrap_ci(x, statistic=statistic, method=method, n_resamples=3000, seed=1)  # type: ignore[arg-type]
        oracle = ss.bootstrap(
            (x,),
            function,
            n_resamples=0,
            method=method,
            bootstrap_result=SimpleNamespace(bootstrap_distribution=replicates),
        ).confidence_interval
        assert ours.ci == pytest.approx((oracle.low, oracle.high), rel=1e-9)


def test_two_sample_bca_matches_scipy(ss: Any) -> None:
    rng = np.random.default_rng(6)
    x, y = rng.lognormal(size=25), rng.lognormal(0.4, size=35)
    gen = np.random.default_rng(2)
    drawn = stats.bootstrap_distribution(x, "mean", 4000, gen)
    drawn = stats.bootstrap_distribution(y, "mean", 4000, gen) - drawn
    oracle = ss.bootstrap(
        (x, y),
        lambda p, q, axis: np.mean(q, axis=axis) - np.mean(p, axis=axis),
        n_resamples=0,
        method="BCa",
        bootstrap_result=SimpleNamespace(bootstrap_distribution=drawn),
    ).confidence_interval
    ours = stats.bootstrap_difference(x, y, n_resamples=4000, seed=2)
    assert ours.ci == pytest.approx((oracle.low, oracle.high), rel=1e-9)


@pytest.mark.parametrize("n", [1, 2, 7, 40])
@pytest.mark.parametrize("statistic", ["mean", "median", "p90"])
def test_fast_resampling_has_the_distribution_of_naive_resampling(statistic: str, n: int) -> None:
    rng = np.random.default_rng(n)
    q = stats.quantile_of(statistic)
    for x in (rng.normal(size=n), rng.integers(0, 3, size=n).astype(float)):
        fast = stats.bootstrap_distribution(x, statistic, 20_000, np.random.default_rng(1))
        block = x[rng.integers(0, n, size=(20_000, n))]
        naive = block.mean(axis=1) if q is None else np.quantile(block, q, axis=1)
        gap = stats.kolmogorov_smirnov(np.round(fast, 9), np.round(naive, 9)).statistic
        assert gap < 0.02


def test_bootstrap_custom_functions_and_degenerate_input() -> None:
    x = np.random.default_rng(0).normal(size=50)

    def spread(v: np.ndarray) -> float:
        return float(np.std(v))

    def spread_axis(v: np.ndarray, axis: int = -1) -> np.ndarray:
        return np.std(v, axis=axis)

    slow = stats.bootstrap_ci(x, statistic=spread, n_resamples=2000, seed=0)
    fast = stats.bootstrap_ci(x, statistic=spread_axis, n_resamples=2000, seed=0)
    assert slow.estimate == fast.estimate
    assert slow.ci == pytest.approx(fast.ci, abs=1e-12)
    assert stats.bootstrap_ci([2, 2, 2], seed=0).ci == (2, 2)
    assert stats.bootstrap_ci([2], seed=0).ci == (2, 2)
    large = stats.bootstrap_ci(np.arange(3000.0), statistic=spread_axis, n_resamples=50, seed=0)
    assert large.ci is not None
    zero = stats.bootstrap_difference([0, 0, 0], [1, 2, 3], relative=True, seed=0)
    assert math.isnan(zero.pvalue or 0)
    assert math.isnan(stats.ratio([0, 0], [1, 2]).estimate or 0)


# ---------------------------------------------------------------------- effect sizes


@pytest.mark.parametrize("seed", range(8))
def test_effect_sizes(seed: int) -> None:
    a, b = _samples(seed, ties=True)
    gaps = np.sign(b[:, None] - a[None, :])
    delta = stats.cliffs_delta(a, b)
    assert delta.estimate == pytest.approx(gaps.mean())
    assert delta.estimate == pytest.approx(2 * (stats.mann_whitney(a, b).estimate or 0) - 1)
    pooled = math.sqrt(
        ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
    )
    if pooled:
        assert stats.cohens_d(a, b).estimate == pytest.approx((b.mean() - a.mean()) / pooled)
    assert stats.difference(a, b).ci == stats.welch_t(a, b).ci
    assert stats.difference(a, b, of="median").estimate == np.median(b) - np.median(a)
    if a.mean() > 0:
        r, lift = stats.ratio(a, b), stats.relative_lift(a, b)
        assert r.estimate == pytest.approx(b.mean() / a.mean())
        assert (lift.estimate or 0) + 1 == pytest.approx(r.estimate)


def test_effect_size_edge_cases() -> None:
    assert stats.cohens_d([1, 1], [1, 1]).estimate == 0
    assert math.isnan(stats.cohens_d([1, 1], [2, 2]).estimate or 0)
    assert stats.cliffs_delta([1], [2]).ci is None
    assert stats.ratio([1, 2, 3], [2, 4, 6], of="median").estimate == 2
    assert stats.ratio([0, 1, 1], [1, 1, 1], of="proportion").estimate == pytest.approx(1.5)
    with pytest.raises(ia.SchemaError, match="0/1"):
        stats.difference([0, 2], [0, 1], of="proportion")
    with pytest.raises(ia.OptionError, match="p90"):
        stats.difference([0, 2], [0, 1], of="mode")


def test_divergences_match_scipy() -> None:
    jensenshannon = pytest.importorskip("scipy.spatial.distance").jensenshannon

    rng = np.random.default_rng(0)
    for _ in range(20):
        p, q = rng.integers(0, 5, 8) + np.eye(8)[0], rng.integers(0, 5, 8) + np.eye(8)[1]
        expected = jensenshannon(p, q, base=2) ** 2
        assert stats.jensen_shannon(p, q).estimate == pytest.approx(expected, abs=1e-12)
        tv = 0.5 * np.abs(p / p.sum() - q / q.sum()).sum()
        assert stats.total_variation(p, q).estimate == pytest.approx(tv)
    assert stats.jensen_shannon({"a": 1}, {"b": 1}).estimate == 1
    assert stats.total_variation({"a": 1, "b": 1}, {"b": 2, "a": 2}).estimate == 0
    with pytest.raises(ia.SchemaError, match="positive sum"):
        stats.jensen_shannon([0, 0], [1, 1])
    with pytest.raises(ia.SchemaError, match="same categories"):
        stats.total_variation([1], [1, 1])


# ---------------------------------------------------------------------- multiple comparisons


def test_adjustments(ss: Any) -> None:
    rng = np.random.default_rng(0)
    for size in (1, 5, 40):
        p = rng.uniform(size=size) ** 3
        bh = stats.benjamini_hochberg(p).adjusted
        assert bh == pytest.approx(ss.false_discovery_control(p))
        assert stats.bonferroni(p).adjusted == pytest.approx(np.minimum(p * size, 1))
        order = np.argsort(p)
        running, expected = 0.0, np.empty(size)
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (size - rank) * p[i]))
            expected[i] = running
        assert stats.holm(p).adjusted == pytest.approx(expected)
    # The example of Holm (1979) style step-down: a known textbook set.
    assert stats.holm([0.01, 0.04, 0.03, 0.005]).adjusted.tolist() == pytest.approx(
        [0.03, 0.06, 0.06, 0.02]
    )
    gappy = stats.adjust([0.01, math.nan, 0.02], method="bonferroni")
    assert gappy.adjusted.tolist()[::2] == [0.02, 0.04]
    assert math.isnan(gappy.adjusted[1])
    assert gappy.rejected.tolist() == [True, False, True]
    assert stats.adjust([], method="holm").adjusted.shape == (0,)
    assert stats.adjust([0.2], method="none").adjusted.tolist() == [0.2]
    with pytest.raises(ia.SchemaError, match="p-values"):
        stats.adjust([1.2])
    with pytest.raises(ValueError, match="method"):
        stats.adjust([0.2], method="sidak")  # type: ignore[arg-type]


# ---------------------------------------------------------------------- planning


@pytest.mark.parametrize(("n_a", "n_b"), [(2, 2), (3, 2), (10, 10), (64, 64), (500, 100)])
def test_power_of_the_t_test_is_exact(ss: Any, n_a: int, n_b: int) -> None:
    df = n_a + n_b - 2
    for effect in (0.0, 0.2, 0.5, 1.5):
        shift = effect / math.sqrt(1 / n_a + 1 / n_b)
        critical = ss.t.isf(0.025, df)
        expected = ss.nct.sf(critical, df, shift) + ss.nct.cdf(-critical, df, shift)
        ours = stats.power_means(effect, sd=1, n_a=n_a, n_b=n_b).power
        assert ours == pytest.approx(expected, abs=1e-8)


def test_planning_round_trips() -> None:
    plan = stats.sample_size_means(0.3, sd=1, power=0.9, allocation=2)
    assert plan.n_b == 2 * plan.n_a
    assert (
        plan.power >= 0.9 > stats.power_means(0.3, sd=1, n_a=plan.n_a - 1, n_b=plan.n_b - 2).power
    )
    assert stats.mde_means(sd=1, n_a=plan.n_a, n_b=plan.n_b, power=0.9).effect <= 0.3
    plan = stats.sample_size_proportions(0.3, 0.25)
    assert plan.power >= 0.8 > stats.power_proportions(0.3, 0.25, n_a=plan.n_a - 1).power
    down = stats.mde_proportions(0.3, n_a=plan.n_a, direction="decrease")
    assert down.effect == pytest.approx(-0.05, abs=1e-4)


def test_power_of_the_proportion_test_matches_simulation() -> None:
    rng = np.random.default_rng(0)
    k_a, k_b = rng.binomial(400, 0.2, 20_000), rng.binomial(400, 0.28, 20_000)
    pooled = (k_a + k_b) / 800
    z = (k_b - k_a) / 400 / np.sqrt(pooled * (1 - pooled) * 2 / 400)
    simulated = np.mean(np.abs(z) > 1.959964)
    assert stats.power_proportions(0.2, 0.28, n_a=400).power == pytest.approx(simulated, abs=0.012)


def test_planning_errors_and_limits() -> None:
    assert stats.power_proportions(0, 0, n_a=10).power == 0.05
    assert stats.power_proportions(0, 1, n_a=100).power == 1
    calls = [
        (lambda: stats.sample_size_proportions(0.1, 0.1), "equal"),
        (lambda: stats.sample_size_proportions(0.1, 1.1), "between 0 and 1"),
        (lambda: stats.sample_size_means(0, sd=1), "zero"),
        (lambda: stats.sample_size_means(1, sd=1, allocation=0), "allocation"),
        (lambda: stats.power_means(1, sd=0, n_a=5), "sd"),
        (lambda: stats.power_means(1, sd=1, n_a=1), "at least 2"),
        (lambda: stats.mde_proportions(0.99, n_a=5), "no increase"),
        (lambda: stats.mde_proportions(0.5, n_a=5, direction="up"), "direction"),  # type: ignore[arg-type]
        (lambda: stats.sample_size_means(1, sd=1, power=1), "power"),
    ]
    for call, message in calls:
        with pytest.raises(ValueError, match=message):
            call()


# ---------------------------------------------------------------------- general behavior


def test_input_errors_are_clear() -> None:
    calls = [
        (lambda: stats.welch_t([], [1, 2]), "a is empty"),
        (lambda: stats.welch_t([1, 2], [1]), r"b has 1 value"),
        (lambda: stats.mann_whitney([1, math.nan], [1]), "nan"),
        (lambda: stats.bootstrap_ci(["x"]), "numbers"),
        (lambda: stats.permutation_test([[1, 2]], [1]), "one-dimensional"),
        (lambda: stats.two_proportions(0, 0, 1, 2), "arm a is empty"),
        (lambda: stats.two_proportions(3, 2, 1, 2), "impossible"),
    ]
    for call, message in calls:
        with pytest.raises(ia.SchemaError, match=message):
            call()
    for bad in ({"confidence": 1.0}, {"n_resamples": 0}, {"method": "basic"}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            stats.bootstrap_ci([1, 2], **bad)  # type: ignore[arg-type]


def test_results_are_small_frozen_and_picklable() -> None:
    result = stats.welch_t([1, 2, 3], [2, 3, 5])
    assert pickle.loads(pickle.dumps(result)) == result
    with pytest.raises(AttributeError):
        result.pvalue = 0.0  # type: ignore[misc]
    adjusted = pickle.loads(pickle.dumps(stats.holm([0.1, 0.2])))
    assert adjusted.adjusted.tolist() == [0.2, 0.2]
    assert "holm: 0 of 2" in repr(adjusted)


def test_paired_tests_agree_with_scipy(ss: Any) -> None:
    rng = np.random.default_rng(11)
    for n in (2, 3, 10, 200):
        x = rng.lognormal(0, 1, n)
        y = x + rng.normal(0.1, 0.5, n)
        ours, theirs = stats.paired_t(x, y), ss.ttest_rel(y, x)
        assert (ours.statistic, ours.pvalue) == pytest.approx((theirs.statistic, theirs.pvalue))
        assert ours.ci == pytest.approx(tuple(theirs.confidence_interval()))
        assert ours.df == n - 1
        u, v = rng.random(n) < 0.4, rng.random(n) < 0.6
        won, lost = int((v & ~u).sum()), int((u & ~v).sum())
        found = stats.mcnemar(u, v)
        expected = ss.binomtest(won, won + lost).pvalue if won + lost else 1.0
        assert found.pvalue == pytest.approx(expected)
        assert found.estimate == pytest.approx(v.mean() - u.mean())
        assert found.ci is not None
        assert -1 <= found.ci[0] <= found.ci[1] <= 1
    assert stats.paired_t([1, 2, 3], [1, 2, 3]).pvalue == 1
    assert stats.paired_t([1, 2, 3], [2, 3, 4]).pvalue == 0
    assert stats.mcnemar([1, 0], [1, 0]).pvalue == 1
    with pytest.raises(ia.PieceError, match="one value of b for each"):
        stats.paired_t([1, 2], [1, 2, 3])
    with pytest.raises(ia.PieceError, match="yes/no"):
        stats.mcnemar([1, 2], [0, 1])


@pytest.mark.parametrize(("won", "lost", "n"), [(12, 2, 100), (24, 0, 400), (1, 6, 30), (0, 0, 20)])
def test_mcnemar_interval_inverts_the_score_test(sp: Any, won: int, lost: int, n: int) -> None:
    """Tango's closed form against a grid search for the constrained likelihood."""
    a = np.repeat([0, 1, 0], [won, lost, n - won - lost])
    b = np.repeat([1, 0, 0], [won, lost, n - won - lost])
    accepted = []
    for gap in np.linspace(-0.4, 0.4, 801):
        share = np.linspace(max(0, -gap), (1 - gap) / 2, 2001)[1:-1]
        likelihood = (
            sp.xlogy(won, share + gap)
            + sp.xlogy(lost, share)
            + sp.xlogy(n - won - lost, 1 - 2 * share - gap)
        )
        q = share[np.argmax(likelihood)]
        if abs(won - lost - n * gap) <= 1.96 * math.sqrt(n * (2 * q + gap - gap**2)):
            accepted.append(gap)
    assert stats.mcnemar(a, b).ci == pytest.approx((accepted[0], accepted[-1]), abs=0.003)
