"""Two-sample statistics in plain NumPy: resampling, tests, effect sizes, planning.

Conventions shared by every function here:

* ``a`` is the control sample and ``b`` the treatment. Effects are **b relative to a**: a
  positive difference means the treatment has the larger value.
* A sample holds **independent** observations. For event logs that is one value per case,
  never one value per event.
* Results are small frozen objects: :class:`StatResult`, :class:`Adjustment` and
  :class:`Plan`.
* Missing values are an error; drop them deliberately before testing.

====================  ================================================================
resampling            :func:`bootstrap_ci`, :func:`bootstrap_difference`,
                      :func:`permutation_test`
tests                 :func:`welch_t`, :func:`mann_whitney`, :func:`kolmogorov_smirnov`,
                      :func:`two_proportions`, :func:`fisher_exact`, :func:`chi_square`,
                      :func:`g_test`, :func:`sample_ratio`
effect sizes          :func:`difference`, :func:`ratio`, :func:`relative_lift`,
                      :func:`cohens_d`, :func:`cliffs_delta`, :func:`jensen_shannon`,
                      :func:`total_variation`
multiple comparisons  :func:`adjust`, :func:`bonferroni`, :func:`holm`,
                      :func:`benjamini_hochberg`
planning              :func:`power_proportions`, :func:`sample_size_proportions`,
                      :func:`mde_proportions`, :func:`power_means`,
                      :func:`sample_size_means`, :func:`mde_means`
====================  ================================================================
"""

from __future__ import annotations

import inspect
import itertools
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from intarsia.core import OptionError, PieceError, SchemaError, Seed, as_rng
from intarsia.experiment._special import (
    beta_i,
    chi2_sf,
    kolmogorov_sf,
    norm_cdf,
    norm_cdf_array,
    norm_ppf,
    norm_sf,
    t_ppf2,
    t_sf2,
)

__all__ = [
    "Adjustment",
    "Plan",
    "StatResult",
    "adjust",
    "benjamini_hochberg",
    "bonferroni",
    "bootstrap_ci",
    "bootstrap_difference",
    "chi_square",
    "cliffs_delta",
    "cohens_d",
    "difference",
    "fisher_exact",
    "g_test",
    "holm",
    "jensen_shannon",
    "kolmogorov_smirnov",
    "mann_whitney",
    "mcnemar",
    "mde_means",
    "mde_proportions",
    "paired_t",
    "permutation_test",
    "power_means",
    "power_proportions",
    "ratio",
    "relative_lift",
    "sample_ratio",
    "sample_size_means",
    "sample_size_proportions",
    "total_variation",
    "two_proportions",
    "welch_t",
]

Floats: TypeAlias = NDArray[np.float64]
Statistic: TypeAlias = str | Callable[..., Any]
Alternative: TypeAlias = Literal["two-sided", "greater", "less"]
Correction: TypeAlias = Literal["holm", "bonferroni", "bh", "none"]
Distribution: TypeAlias = Mapping[Any, float] | ArrayLike

_CHUNK = 1 << 22  # resampled values held in memory at once


# ---------------------------------------------------------------------- results


@dataclass(frozen=True)
class StatResult:
    """What a statistical procedure found. Fields that do not apply are ``None``.

    Attributes
    ----------
    method
        Name of the procedure.
    estimate
        The estimated effect, ``b`` relative to ``a``.
    statistic
        The test statistic.
    pvalue
        The p-value.
    ci
        Confidence interval of ``estimate`` as ``(low, high)``.
    confidence
        Level of ``ci``.
    df
        Degrees of freedom.
    n
        Sample sizes.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> found = stats.two_proportions(100, 1000, 150, 1000)
    >>> found.method, round(found.pvalue, 6)
    ('two-proportion z', 0.000723)
    >>> round(found.estimate, 3), found.n
    (0.05, (1000, 1000))
    """

    method: str
    estimate: float | None = None
    statistic: float | None = None
    pvalue: float | None = None
    ci: tuple[float, float] | None = None
    confidence: float | None = None
    df: float | None = None
    n: tuple[int, ...] = ()

    def __repr__(self) -> str:
        parts = []
        if self.estimate is not None:
            parts.append(f"estimate={self.estimate:.4g}")
        if self.ci is not None and self.confidence is not None:
            low, high = self.ci
            parts.append(f"{self.confidence * 100:g}% CI [{low:.4g}, {high:.4g}]")
        if self.statistic is not None:
            parts.append(f"statistic={self.statistic:.4g}")
        if self.df is not None:
            parts.append(f"df={self.df:.4g}")
        if self.pvalue is not None:
            parts.append(f"p={self.pvalue:.3g}")
        if self.n:
            parts.append(f"n={'/'.join(map(str, self.n))}")
        return f"<{self.method}: {', '.join(parts)}>"


@dataclass(frozen=True, eq=False)
class Adjustment:
    """P-values corrected for multiple comparisons.

    Attributes
    ----------
    method
        ``"holm"``, ``"bonferroni"``, ``"bh"`` or ``"none"``.
    pvalues, adjusted
        The raw and the corrected p-values (``nan`` stays ``nan`` and does not count).
    alpha
        The level ``rejected`` refers to.

    Examples
    --------
    Made by :func:`adjust` and its shortcuts:

    >>> from intarsia.experiment import stats
    >>> found = stats.adjust([0.01, 0.04, 0.03], method="holm")
    >>> found.adjusted.tolist(), found.rejected.tolist()
    ([0.03, 0.06, 0.06], [True, False, False])
    """

    method: str
    pvalues: Floats
    adjusted: Floats
    alpha: float

    @property
    def rejected(self) -> NDArray[np.bool_]:
        """Which hypotheses are rejected at ``alpha``."""
        out: NDArray[np.bool_] = self.adjusted < self.alpha
        return out

    def __repr__(self) -> str:
        shown = ", ".join(f"{p:.3g}" for p in self.adjusted[:8].tolist())
        more = ", …" if self.adjusted.shape[0] > 8 else ""
        return (
            f"<{self.method}: {int(self.rejected.sum())} of {self.adjusted.shape[0]} rejected at "
            f"alpha={self.alpha:g}, adjusted p=[{shown}{more}]>"
        )


@dataclass(frozen=True)
class Plan:
    """A study design: any three of size, effect, power and level determine the fourth.

    Attributes
    ----------
    method
        Test the design is for.
    n_a, n_b
        Cases per arm.
    effect
        Difference ``b - a`` to detect.
    power
        Probability that the two-sided test at level ``alpha`` detects ``effect``.
    alpha
        Significance level.

    Examples
    --------
    Made by the planning functions, such as :func:`sample_size_proportions`:

    >>> from intarsia.experiment import stats
    >>> plan = stats.sample_size_proportions(0.10, 0.12, power=0.8)
    >>> plan.n_a, plan.power > 0.8
    (3841, True)
    """

    method: str
    n_a: int
    n_b: int
    effect: float
    power: float
    alpha: float

    def __repr__(self) -> str:
        return (
            f"<plan for {self.method}: n={self.n_a}/{self.n_b}, effect={self.effect:.4g}, "
            f"power={self.power:.3f}, alpha={self.alpha:g}>"
        )


# ---------------------------------------------------------------------- input checks


def _sample(values: ArrayLike, name: str, at_least: int = 1) -> Floats:
    array = np.asarray(values)
    if array.dtype.kind not in "biuf" or array.ndim != 1:
        raise SchemaError(
            f"{name} must be a one-dimensional array of numbers, got dtype {array.dtype} and "
            f"shape {array.shape}"
        )
    if array.shape[0] < at_least:
        need = "is empty" if array.shape[0] == 0 else f"has {array.shape[0]} value(s)"
        raise SchemaError(f"{name} {need}, but at least {at_least} are needed")
    out = array.astype(np.float64)
    if not np.isfinite(out).all():
        raise SchemaError(f"{name} contains nan or infinite values; drop them first")
    return out


def _level(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise OptionError(f"confidence must be between 0 and 1, got {confidence!r}")
    return float(confidence)


def _resamples(n_resamples: int) -> int:
    if n_resamples < 1:
        raise OptionError(f"n_resamples must be at least 1, got {n_resamples!r}")
    return int(n_resamples)


# ---------------------------------------------------------------------- statistics


def quantile_of(name: str) -> float | None:
    """``"median"`` -> 0.5, ``"p90"`` -> 0.9, ``"mean"`` -> ``None``."""
    if name == "mean":
        return None
    if name == "median":
        return 0.5
    match = re.fullmatch(r"p(\d+(?:\.\d+)?)", name)
    if match and 0 <= float(match[1]) <= 100:
        return float(match[1]) / 100
    raise OptionError(
        f"unknown statistic {name!r}: use 'mean', 'median', a percentile such as 'p90', or a "
        "function"
    )


def evaluate(values: Floats, statistic: Statistic) -> float:
    """The statistic of one sample."""
    if callable(statistic):
        return float(statistic(values))
    q = quantile_of(statistic)
    return float(np.mean(values) if q is None else np.quantile(values, q))


def _takes_axis(function: Callable[..., Any]) -> bool:
    try:
        return "axis" in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False


def _chunks(total: int, width: int) -> Iterator[int]:
    size = max(1, _CHUNK // max(width, 1))
    while total > 0:
        yield min(size, total)
        total -= size


def bootstrap_distribution(
    values: Floats, statistic: Statistic, n_resamples: int, rng: np.random.Generator
) -> Floats:
    """The statistic of ``n_resamples`` samples drawn from ``values`` with replacement.

    Means of columns with few distinct values draw how often each value occurs, and
    quantiles draw the ranks of the order statistics. Both have exactly the distribution of
    naive resampling, at a fraction of the cost.
    """
    x = np.sort(values)
    n = x.shape[0]
    if not callable(statistic):
        q = quantile_of(statistic)
        if q is not None:
            return _bootstrap_quantile(x, q, n_resamples, rng)
        distinct, counts = np.unique(x, return_counts=True)
        if distinct.shape[0] <= max(2, min(64, n // 8)):
            drawn = rng.multinomial(n, counts / n, size=n_resamples)
            out: Floats = drawn @ distinct / n
            return out
        parts = [
            x[rng.integers(0, n, size=(size, n))].mean(axis=1) for size in _chunks(n_resamples, n)
        ]
        return np.concatenate(parts)
    if _takes_axis(statistic):
        parts = [
            np.asarray(statistic(x[rng.integers(0, n, size=(size, n))], axis=-1), np.float64)
            for size in _chunks(n_resamples, n)
        ]
        return np.concatenate(parts)
    return np.array(
        [float(statistic(x[rng.integers(0, n, size=n)])) for _ in range(n_resamples)], np.float64
    )


def _bootstrap_quantile(x: Floats, q: float, n_resamples: int, rng: np.random.Generator) -> Floats:
    """Quantiles of resamples from the joint law of two neighbouring uniform order statistics."""
    n = x.shape[0]
    position = (n - 1) * q
    k = math.floor(position) + 1  # rank, from 1
    weight = position - (k - 1)
    low = rng.beta(k, n - k + 1, size=n_resamples)
    out: Floats = x[np.minimum((low * n).astype(np.int64), n - 1)]
    if weight > 0:
        high = low + (1 - low) * rng.beta(1, n - k, size=n_resamples)
        out = out + weight * (x[np.minimum((high * n).astype(np.int64), n - 1)] - out)
    return out


def _leave_out(values: Floats, statistic: Statistic) -> Floats:
    """Jackknife replicates; groups of cases are left out together in large samples."""
    x = np.sort(values)
    n = x.shape[0]
    if statistic == "mean":
        out: Floats = (x.sum() - x) / (n - 1)
        return out
    groups = min(n, 200) if n > 1000 else n
    label = np.arange(n) % groups  # spread over the sorted values, hence balanced groups
    return np.array([evaluate(x[label != g], statistic) for g in range(groups)], np.float64)


def _interval(
    replicates: Floats,
    observed: float,
    left_out: Callable[[], Sequence[Floats]] | None,
    confidence: float,
) -> tuple[float, float]:
    """Percentile interval, or BCa when jackknife replicates are given."""
    tail = (1 - confidence) / 2
    levels = np.array([tail, 1 - tail])
    replicates = replicates[np.isfinite(replicates)]
    if replicates.shape[0] == 0:
        return (math.nan, math.nan)
    if np.ptp(replicates) == 0:
        return (float(replicates[0]), float(replicates[0]))
    if left_out is not None:
        below = np.count_nonzero(replicates < observed) + np.count_nonzero(replicates <= observed)
        share = below / (2 * replicates.shape[0])
        if 0 < share < 1:
            bias = norm_ppf(share)
            top = bottom = 0.0
            for part in left_out():
                m = part.shape[0]
                u = (m - 1) * (part.mean() - part)
                top += float((u**3).sum()) / m**3
                bottom += float((u**2).sum()) / m**2
            a = top / (6 * bottom**1.5) if bottom > 0 else 0.0
            z = bias + np.array([norm_ppf(tail), norm_ppf(1 - tail)])
            levels = norm_cdf_array(bias + z / (1 - a * z))
    low, high = np.quantile(replicates, levels)
    return (float(low), float(high))


# ---------------------------------------------------------------------- resampling


def bootstrap_ci(
    sample: ArrayLike,
    /,
    *,
    statistic: Statistic = "mean",
    method: Literal["bca", "percentile"] = "bca",
    confidence: float = 0.95,
    n_resamples: int = 9999,
    seed: Seed = None,
) -> StatResult:
    """Bootstrap a confidence interval for any statistic of one sample.

    Parameters
    ----------
    sample
        Independent observations (one value per case). Their order does not matter.
    statistic
        ``"mean"``, ``"median"``, a percentile such as ``"p90"``, or a function of an
        array. A function with an ``axis`` parameter is called once on many resamples.
    method
        ``"bca"`` corrects the percentile interval for bias and skewness;
        ``"percentile"`` is the better choice for medians and other quantiles.
    confidence, n_resamples, seed
        Level, number of resamples, and random seed.

    Returns
    -------
    StatResult
        ``estimate`` and ``ci``.

    References
    ----------
    Efron, B. (1987). Better bootstrap confidence intervals. *JASA* 82, 171-185.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.bootstrap_ci([3, 5, 4, 8, 6, 5, 7, 4], seed=1)
    <bootstrap (bca): estimate=5.25, 95% CI [4.25, 6.5], n=8>
    """
    x = _sample(sample, "sample")
    level = _level(confidence)
    observed = evaluate(x, statistic)
    drawn = bootstrap_distribution(x, statistic, _resamples(n_resamples), as_rng(seed))
    bca = _is_bca(method) and x.shape[0] > 1
    ci = _interval(drawn, observed, (lambda: [_leave_out(x, statistic)]) if bca else None, level)
    return StatResult(f"bootstrap ({method})", observed, ci=ci, confidence=level, n=(x.shape[0],))


def _is_bca(method: str) -> bool:
    if method not in ("bca", "percentile"):
        raise OptionError(f"method must be 'bca' or 'percentile', got {method!r}")
    return method == "bca"


def bootstrap_difference(
    a: ArrayLike,
    b: ArrayLike,
    /,
    *,
    statistic: Statistic = "mean",
    relative: bool = False,
    method: Literal["bca", "percentile"] = "bca",
    confidence: float = 0.95,
    n_resamples: int = 9999,
    seed: Seed = None,
) -> StatResult:
    """Bootstrap the difference ``statistic(b) - statistic(a)`` of two samples.

    Both samples are resampled independently. The p-value is that of the bootstrap
    distribution shifted to a difference of zero.

    Parameters
    ----------
    a, b
        Control and treatment, one value per case.
    statistic
        As in :func:`bootstrap_ci`.
    relative
        Estimate the relative lift ``statistic(b) / statistic(a) - 1`` instead.
    method, confidence, n_resamples, seed
        As in :func:`bootstrap_ci`.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.bootstrap_difference([1, 2, 3, 4, 5] * 4, [3, 4, 5, 6, 7] * 4, seed=1)
    <bootstrap (bca): estimate=2, 95% CI [1.1, 2.85], p=0.0001, n=20/20>
    """
    x, y = _sample(a, "a"), _sample(b, "b")
    level, count, rng = _level(confidence), _resamples(n_resamples), as_rng(seed)

    def compare(left: Any, right: Any) -> Any:
        if not relative:
            return right - left
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.true_divide(right, left) - 1

    base, other = evaluate(x, statistic), evaluate(y, statistic)
    observed = float(compare(np.float64(base), np.float64(other)))
    drawn = np.asarray(
        compare(
            bootstrap_distribution(x, statistic, count, rng),
            bootstrap_distribution(y, statistic, count, rng),
        )
    )

    def left_out() -> list[Floats]:
        return [compare(_leave_out(x, statistic), other), compare(base, _leave_out(y, statistic))]

    bca = _is_bca(method) and min(x.shape[0], y.shape[0]) > 1
    usable = drawn[np.isfinite(drawn)]
    pvalue = math.nan
    if usable.shape[0] and math.isfinite(observed):
        slack = 1e-12 * max(1.0, abs(observed))
        extreme = np.count_nonzero(np.abs(usable - observed) >= abs(observed) - slack)
        pvalue = (1 + int(extreme)) / (1 + usable.shape[0])
    return StatResult(
        f"bootstrap ({method})",
        observed,
        pvalue=pvalue,
        ci=_interval(drawn, observed, left_out if bca else None, level),
        confidence=level,
        n=(x.shape[0], y.shape[0]),
    )


def _mean_difference(a: Floats, b: Floats, axis: int = -1) -> Floats:
    out: Floats = b.mean(axis=axis) - a.mean(axis=axis)
    return out


def _median_difference(a: Floats, b: Floats, axis: int = -1) -> Floats:
    return np.asarray(np.median(b, axis=axis) - np.median(a, axis=axis))


def _welch_statistic(a: Floats, b: Floats, axis: int = -1) -> Floats:
    gap = b.mean(axis=axis) - a.mean(axis=axis)
    error = np.sqrt(
        a.var(axis=axis, ddof=1) / a.shape[axis] + b.var(axis=axis, ddof=1) / b.shape[axis]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.true_divide(gap, error)
    return np.where((error == 0) & (gap == 0), 0.0, t)


_TWO_SAMPLE: dict[str, Callable[..., Any]] = {
    "mean": _mean_difference,
    "median": _median_difference,
    "t": _welch_statistic,
}


def permutation_test(
    a: ArrayLike,
    b: ArrayLike,
    /,
    *,
    statistic: Statistic = "mean",
    alternative: Alternative = "two-sided",
    n_resamples: int = 9999,
    seed: Seed = None,
) -> StatResult:
    """Test whether two samples come from the same distribution by shuffling their labels.

    Parameters
    ----------
    a, b
        Control and treatment, one value per case. Their order does not matter.
    statistic
        ``"mean"`` or ``"median"`` (the difference ``b - a``), ``"t"`` (Welch's t, which
        stays valid when only the means are equal and the variances differ), or a function
        ``f(a, b)``. A function with an ``axis`` parameter is called on many shuffles at
        once.
    alternative
        ``"two-sided"``, ``"greater"`` (``b`` has the larger statistic) or ``"less"``.
    n_resamples
        Number of random shuffles. When there are no more distinct shuffles than this, all
        of them are enumerated and the p-value is exact.
    seed
        Random seed.

    Returns
    -------
    StatResult
        ``statistic`` (also as ``estimate`` unless it is ``"t"``) and ``pvalue``.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.permutation_test([1, 2, 3, 4], [5, 6, 7, 8])
    <permutation (exact): estimate=4, statistic=4, p=0.0286, n=4/4>
    """
    at_least = 2 if statistic == "t" else 1
    x, y = np.sort(_sample(a, "a", at_least)), np.sort(_sample(b, "b", at_least))
    if alternative not in ("two-sided", "greater", "less"):
        raise OptionError(
            f"alternative must be 'two-sided', 'greater' or 'less', got {alternative!r}"
        )
    if isinstance(statistic, str):
        if statistic not in _TWO_SAMPLE:
            raise OptionError(
                f"statistic must be 'mean', 'median', 't' or a function, got {statistic!r}"
            )
        function = _TWO_SAMPLE[statistic]
    else:
        function = statistic
    if statistic == "t":
        x, y = _centred(x, y)
    count, rng = _resamples(n_resamples), as_rng(seed)
    observed = float(function(x, y))
    pooled = np.concatenate((x, y))
    total, n_a = pooled.shape[0], x.shape[0]
    exact = min(n_a, total - n_a) * math.log(2) < 40 and math.comb(total, n_a) <= count
    null = _shuffled(pooled, n_a, function, None if exact else count, rng)
    slack = 1e-10 * max(abs(observed), 1e-300) if math.isfinite(observed) else 0.0
    extra = 0 if exact else 1
    size = null.shape[0] + extra
    greater = (np.count_nonzero(null >= observed - slack) + extra) / size
    less = (np.count_nonzero(null <= observed + slack) + extra) / size
    pvalue = {"greater": greater, "less": less}.get(alternative, min(1.0, 2 * min(greater, less)))
    return StatResult(
        f"permutation ({'exact' if exact else f'{count} shuffles'})",
        estimate=None if statistic == "t" else observed,
        statistic=observed,
        pvalue=float(pvalue),
        n=(n_a, total - n_a),
    )


def _shuffled(
    pooled: Floats,
    n_a: int,
    function: Callable[..., Any],
    count: int | None,
    rng: np.random.Generator,
) -> Floats:
    """The statistic under random relabelings, or under all of them if ``count`` is None."""
    total = pooled.shape[0]
    vectorized = _takes_axis(function)
    out: list[Floats] = []
    if count is None:
        picks = itertools.combinations(range(total), n_a)
        for size in _chunks(math.comb(total, n_a), total):
            chosen = np.array(list(itertools.islice(picks, size)), dtype=np.int64)
            in_a = np.zeros((size, total), dtype=bool)
            np.put_along_axis(in_a, chosen, True, axis=1)
            tiled = np.broadcast_to(pooled, in_a.shape)
            left, right = tiled[in_a].reshape(size, n_a), tiled[~in_a].reshape(size, total - n_a)
            out.append(_apply(function, left, right, vectorized))
        return np.concatenate(out)
    if function is _mean_difference or function is _welch_statistic:
        centred = pooled - pooled.mean()
        powers = np.column_stack((centred, centred**2))
        whole = powers.sum(axis=0)
        for size in _chunks(count, total):
            with np.errstate(all="ignore"):  # some BLAS builds raise spurious flags
                sums = subsets(rng, total, n_a, size).astype(np.float64) @ powers
            out.append(_from_sums(sums, whole - sums, n_a, total - n_a, function))
        return np.concatenate(out)
    for size in _chunks(count, total):
        block = rng.permuted(np.broadcast_to(pooled, (size, total)), axis=1)
        out.append(_apply(function, block[:, :n_a], block[:, n_a:], vectorized))
    return np.concatenate(out)


def subsets(rng: np.random.Generator, n: int, k: int, count: int) -> NDArray[np.uint8]:
    """``count`` random subsets of ``k`` out of ``n`` things, as rows of zeros and ones.

    Every thing is first taken independently with about the right probability; then things
    picked at random are added or dropped until there are ``k``. No step prefers one thing
    to another, so all subsets are equally likely, as after a full shuffle, which takes
    several times as long.
    """
    if n < 512:  # few things: shuffling them is the faster way
        first = (np.arange(n) < k).view(np.uint8)
        return rng.permuted(np.broadcast_to(first, (count, n)), axis=1)
    limit = min(255, max(1, round(k / n * 256)))
    out = (rng.integers(0, 256, size=(count, n), dtype=np.uint8) < limit).view(np.uint8)
    surplus = out.sum(axis=1, dtype=np.int64) - k
    for i in np.flatnonzero(surplus):
        wrong = 1 if surplus[i] > 0 else 0
        candidates = np.flatnonzero(out[i] == wrong)
        out[i, rng.choice(candidates, abs(int(surplus[i])), replace=False)] = 1 - wrong
    return out


def _from_sums(a: Floats, b: Floats, n_a: int, n_b: int, function: Callable[..., Any]) -> Floats:
    """The difference of means, or Welch's t, from sums and sums of squares per sample."""
    gap: Floats = b[:, 0] / n_b - a[:, 0] / n_a
    if function is _mean_difference:
        return gap
    error = np.zeros(gap.shape[0])
    for sums, n in ((a, n_a), (b, n_b)):
        spread = sums[:, 1] - sums[:, 0] ** 2 / n
        spread[spread < 1e-12 * sums[:, 1]] = 0.0  # a constant sample, up to rounding
        error += spread / (n - 1) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        t = gap / np.sqrt(error)
    out: Floats = np.where((error == 0) & (gap == 0), 0.0, t)
    return out


def _apply(function: Callable[..., Any], a: Floats, b: Floats, vectorized: bool) -> Floats:
    if vectorized:
        return np.asarray(function(a, b, axis=-1), dtype=np.float64)
    return np.array([float(function(p, q)) for p, q in zip(a, b, strict=True)], dtype=np.float64)


# ---------------------------------------------------------------------- classical tests


def _centred(x: Floats, y: Floats) -> tuple[Floats, Floats]:
    """Move the origin into the data: constant samples then have a variance of exactly 0."""
    if np.ptp(x) == 0 and np.ptp(y) == 0:
        return np.zeros_like(x), np.full_like(y, y[0] - x[0])
    origin = x[0] if np.ptp(x) == 0 else y[0]
    return x - origin, y - origin


def welch_t(a: ArrayLike, b: ArrayLike, /, *, confidence: float = 0.95) -> StatResult:
    """Welch's t-test: compare two means without assuming equal variances.

    ``estimate`` is ``mean(b) - mean(a)`` and ``ci`` its interval. If both samples are
    constant the interval has no width and the p-value is 1 (same constant) or 0.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.welch_t([1, 2, 3, 4, 5], [3, 4, 5, 6, 9])
    <Welch t: estimate=2.4, 95% CI [-0.5461, 5.346], statistic=1.922, df=7.087, p=0.0956, n=5/5>
    """
    x, y = _sample(a, "a", 2), _sample(b, "b", 2)
    level = _level(confidence)
    n = (x.shape[0], y.shape[0])
    x, y = _centred(x, y)
    gap = float(y.mean() - x.mean())
    var_a, var_b = float(x.var(ddof=1)) / n[0], float(y.var(ddof=1)) / n[1]
    t, df, pvalue, ci = welch_from_moments(gap, var_a, var_b, n[0] - 1, n[1] - 1, level)
    return StatResult("Welch t", gap, t, pvalue, ci, level, df, n)


def _pairs(a: ArrayLike, b: ArrayLike, at_least: int) -> tuple[Floats, Floats]:
    x, y = _sample(a, "a", at_least), _sample(b, "b", at_least)
    if x.shape != y.shape:
        raise PieceError(
            f"paired samples need one value of b for each of a, got {x.shape[0]} and {y.shape[0]}"
        )
    return x, y


def paired_t(a: ArrayLike, b: ArrayLike, /, *, confidence: float = 0.95) -> StatResult:
    """Paired t-test: compare two means when ``a[i]`` and ``b[i]`` belong together.

    For the same cases measured twice, such as the logs of
    :func:`intarsia.simulate.scenarios`, or for one number per pair of simulation runs with
    the same seed. What a pair has in common cancels, which can make the test far more
    powerful than :func:`welch_t`. The pairs must be independent of each other.

    If all differences are equal the interval has no width and the p-value is 1 (no
    difference) or 0.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> before, after = [12, 30, 55, 18, 41], [11, 27, 53, 17, 38]
    >>> stats.paired_t(before, after)
    <paired t: estimate=-2, 95% CI [-3.242, -0.7583], statistic=-4.472, df=4, p=0.0111, n=5>
    >>> round(stats.welch_t(before, after).pvalue, 2)
    0.86
    """
    x, y = _pairs(a, b, 2)
    level = _level(confidence)
    gaps = y - x
    n = gaps.shape[0]
    gap = float(gaps[0]) + float((gaps - gaps[0]).mean())
    variance = float((gaps - gaps[0]).var(ddof=1)) / n
    t, df, pvalue, ci = welch_from_moments(gap, 0.0, variance, n - 1, n - 1, level)
    if variance <= 0:
        df = float(n - 1)
    return StatResult("paired t", gap, t, pvalue, ci, level, df, (n,))


def _tango(won: int, lost: int, n: int, z: float) -> tuple[float, float]:
    """Score interval for ``(won - lost) / n``: the differences a score test accepts."""

    def score(gap: float) -> float:
        # The maximum likelihood share of lost pairs, given that the difference is `gap`.
        b = (2 * n - won + lost) * gap - won - lost
        share = (math.sqrt(b * b + 8 * n * lost * gap * (1 - gap)) - b) / (4 * n)
        variance = n * (2 * share + gap * (1 - gap))
        distance = won - lost - n * gap
        return distance / math.sqrt(variance) if variance > 0 else math.copysign(math.inf, distance)

    middle = (won - lost) / n
    limits = []
    for end, sign in ((-1.0, 1), (1.0, -1)):
        inside, outside = middle, end
        for _ in range(60):
            trial = (inside + outside) / 2
            if sign * score(trial) < z:
                inside = trial
            else:
                outside = trial
        limits.append(inside)
    return limits[0], limits[1]


def mcnemar(a: ArrayLike, b: ArrayLike, /, *, confidence: float = 0.95) -> StatResult:
    """McNemar's exact test: compare two shares when ``a[i]`` and ``b[i]`` belong together.

    Only the pairs with different answers tell the sides apart. The p-value is that of a
    fair coin deciding who says yes in each of them.

    Parameters
    ----------
    a, b
        Yes/no answers (booleans or 0/1), one pair per case.
    confidence
        Level of Tango's score interval for ``mean(b) - mean(a)``. It is approximate, so
        with a handful of differing pairs it can exclude 0 although the exact p-value is
        above ``1 - confidence``.

    Returns
    -------
    StatResult
        ``statistic`` is the number of pairs in which only ``b`` says yes.

    References
    ----------
    Tango, T. (1998). Equivalence test and confidence interval for the difference in
    proportions for the paired-sample design. *Statistics in Medicine* 17, 891-908.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> a = [1] * 30 + [0] * 70
    >>> b = [1] * 28 + [0] * 2 + [1] * 12 + [0] * 58
    >>> stats.mcnemar(a, b)
    <McNemar exact: estimate=0.1, 95% CI [0.031, 0.1819], statistic=12, p=0.0129, n=100>
    """
    x, y = _pairs(a, b, 1)
    if not (np.isin(x, (0, 1)).all() and np.isin(y, (0, 1)).all()):
        raise PieceError("mcnemar() needs yes/no answers (booleans or 0/1)")
    level = _level(confidence)
    n = x.shape[0]
    lost, won = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    low, high = min(lost, won), max(lost, won)
    pvalue = 1.0 if low == high else min(1.0, 2 * beta_i(high, low + 1, 0.5, 0.5))
    ci = _tango(won, lost, n, norm_ppf(0.5 + level / 2))
    return StatResult("McNemar exact", (won - lost) / n, float(won), pvalue, ci, level, n=(n,))


def welch_from_moments(
    gap: float, var_a: float, var_b: float, df_a: float, df_b: float, confidence: float
) -> tuple[float, float, float, tuple[float, float]]:
    """``(t, df, p, ci)`` from a difference and the squared standard errors of both sides."""
    total = var_a + var_b
    if total <= 0:
        return (
            math.copysign(math.inf, gap) if gap else 0.0,
            float(df_a + df_b),
            0.0 if gap else 1.0,
            (gap, gap),
        )
    # Shares instead of raw variances: squares of tiny variances would underflow.
    share_a, share_b = var_a / total, var_b / total
    df = 1 / (share_a**2 / df_a + share_b**2 / df_b)
    error = math.sqrt(total)
    half = t_ppf2(1 - confidence, df) * error
    return gap / error, df, t_sf2(gap / error, df), (gap - half, gap + half)


def _wins(x: Floats, y: Floats) -> Floats:
    """For each value of ``y``: how many ``x`` are smaller, counting ties as one half."""
    ordered = np.sort(x)
    out: Floats = (np.searchsorted(ordered, y, "left") + np.searchsorted(ordered, y, "right")) / 2
    return out


def mann_whitney(
    a: ArrayLike, b: ArrayLike, /, *, method: Literal["auto", "exact", "normal"] = "auto"
) -> StatResult:
    """Mann-Whitney U test: does ``b`` tend to larger values than ``a``?

    Parameters
    ----------
    a, b
        Control and treatment.
    method
        ``"exact"`` null distribution (only correct without ties), ``"normal"``
        approximation with tie and continuity correction, or ``"auto"``: exact if there are
        no ties and the smaller sample has at most 8 values.

    Returns
    -------
    StatResult
        ``statistic`` is U of ``b``; ``estimate`` is the probability that a random value
        of ``b`` exceeds one of ``a`` (ties count one half), 0.5 meaning no tendency.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.mann_whitney([1, 2, 3, 4], [3.5, 5, 6, 7])
    <Mann-Whitney U (exact): estimate=0.9375, statistic=15, p=0.0571, n=4/4>
    """
    if method not in ("auto", "exact", "normal"):
        raise OptionError(f"method must be 'auto', 'exact' or 'normal', got {method!r}")
    x, y = _sample(a, "a"), _sample(b, "b")
    m, n = x.shape[0], y.shape[0]
    u = float(_wins(x, y).sum())
    _, ties = np.unique(np.concatenate((x, y)), return_counts=True)
    tied = bool((ties > 1).any())
    exact = method == "exact" or (
        method == "auto" and not tied and min(m, n) <= 8 and m * n <= 10**4
    )
    if exact:
        pvalue = min(1.0, 2 * _u_tail(max(u, m * n - u), m, n))
    else:
        total = m + n
        cubes = float((ties.astype(np.float64) ** 3 - ties).sum())
        spread = m * n / 12 * ((total + 1) - cubes / (total * (total - 1)))
        z = (abs(u - m * n / 2) - 0.5) / math.sqrt(spread) if spread > 0 else 0.0
        pvalue = min(1.0, 2 * norm_sf(z)) if spread > 0 else 1.0
    kind = "exact" if exact else "normal"
    return StatResult(f"Mann-Whitney U ({kind})", u / (m * n), u, pvalue, n=(m, n))


def _u_tail(u: float, m: int, n: int) -> float:
    """``P(U >= u)`` without ties, from the Gaussian binomial coefficient ``[m+n over m]``."""
    size = m * n + 1
    ways = [0] * size
    ways[0] = 1
    small, large = min(m, n), max(m, n)
    for i in range(1, small + 1):
        for j in range(size - 1, large + i - 1, -1):  # multiply by 1 - q^(large + i)
            ways[j] -= ways[j - large - i]
        for j in range(i, size):  # divide by 1 - q^i
            ways[j] += ways[j - i]
    return sum(ways[math.ceil(u) :]) / math.comb(m + n, m)


def kolmogorov_smirnov(a: ArrayLike, b: ArrayLike, /) -> StatResult:
    """Two-sample Kolmogorov-Smirnov test: do the distributions differ in any way?

    ``statistic`` (and ``estimate``) is the largest gap between the two cumulative
    distributions. The p-value is exact up to 10,000 cases per arm (conservative with ties)
    and asymptotic beyond.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.kolmogorov_smirnov([1, 2, 3, 4, 5], [4, 5, 6, 7, 8])
    <Kolmogorov-Smirnov: estimate=0.6, statistic=0.6, p=0.357, n=5/5>
    """
    x, y = np.sort(_sample(a, "a")), np.sort(_sample(b, "b"))
    m, n = x.shape[0], y.shape[0]
    points = np.concatenate((x, y))
    # In units of 1 / (m n) the gap is an integer, so ties cannot be blurred by rounding.
    gap = int(
        np.abs(
            np.searchsorted(x, points, "right") * n - np.searchsorted(y, points, "right") * m
        ).max()
    )
    d = gap / (m * n)
    if max(m, n) <= 10_000:
        pvalue = _ks_exact(m, n, gap)
    else:
        root = math.sqrt(m * n / (m + n))
        pvalue = kolmogorov_sf((root + 0.12 + 0.11 / root) * d)
    return StatResult("Kolmogorov-Smirnov", d, d, min(1.0, max(0.0, pvalue)), n=(m, n))


def _ks_exact(m: int, n: int, gap: int) -> float:
    """Share of lattice paths from (0, 0) to (m, n) that touch ``|i n - j m| >= gap``.

    ``p[i, j]`` is that share for the paths to ``(i, j)``. A random path arrives from
    ``(i - 1, j)`` with probability ``i / (i + j)``, which gives an average over the
    previous anti-diagonal: no cancellation, so small p-values stay accurate.
    """
    if gap <= 0:
        return 1.0
    i = np.arange(m + 1, dtype=np.int64)
    share = np.zeros(m + 1)  # share[i] = p[i, step - i]
    for step in range(1, m + n + 1):
        low, high = max(0, step - n), min(m, step)
        here = i[low : high + 1]
        left = np.where(here > 0, share[np.maximum(here - 1, 0)], 0.0)
        new = (here * left + (step - here) * share[here]) / step
        new[np.abs(here * n - (step - here) * m) >= gap] = 1.0
        share[low : high + 1] = new
    return float(share[m])


def _counts(successes: int, n: int, name: str) -> tuple[int, int]:
    if n < 1:
        raise SchemaError(f"arm {name} is empty: a proportion needs at least one case")
    if not 0 <= successes <= n:
        raise SchemaError(f"arm {name}: {successes!r} successes out of {n!r} is impossible")
    return int(successes), int(n)


def _wilson(k: int, n: int, z: float) -> tuple[float, float]:
    share = k / n
    centre = share + z * z / (2 * n)
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    low = 0.0 if k == 0 else (centre - half) / scale
    high = 1.0 if k == n else (centre + half) / scale
    return low, high


def _newcombe(k_a: int, n_a: int, k_b: int, n_b: int, level: float) -> tuple[float, float]:
    z = norm_ppf(0.5 + level / 2)
    p_a, p_b = k_a / n_a, k_b / n_b
    (low_a, high_a), (low_b, high_b) = _wilson(k_a, n_a, z), _wilson(k_b, n_b, z)
    gap = p_b - p_a
    return gap - math.hypot(p_b - low_b, high_a - p_a), gap + math.hypot(high_b - p_b, p_a - low_a)


def two_proportions(
    k_a: int, n_a: int, k_b: int, n_b: int, /, *, confidence: float = 0.95
) -> StatResult:
    """Two-proportion z-test (pooled variance) with Newcombe's score interval.

    Parameters
    ----------
    k_a, n_a, k_b, n_b
        Successes and cases of control and treatment.
    confidence
        Level of the interval for ``k_b / n_b - k_a / n_a``.

    References
    ----------
    Newcombe, R. G. (1998). Interval estimation for the difference between independent
    proportions. *Statistics in Medicine* 17, 873-890 (method 10).

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.two_proportions(48, 80, 56, 70)
    <two-proportion z: estimate=0.2, 95% CI [0.05243, 0.3339], statistic=2.65, p=0.00805, n=80/70>
    """
    (k_a, n_a), (k_b, n_b) = _counts(k_a, n_a, "a"), _counts(k_b, n_b, "b")
    level = _level(confidence)
    gap = k_b / n_b - k_a / n_a
    pooled = (k_a + k_b) / (n_a + n_b)
    error = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = gap / error if error > 0 else 0.0
    return StatResult(
        "two-proportion z",
        gap,
        z,
        min(1.0, 2 * norm_sf(abs(z))),
        _newcombe(k_a, n_a, k_b, n_b, level),
        level,
        n=(n_a, n_b),
    )


def fisher_exact(
    k_a: int, n_a: int, k_b: int, n_b: int, /, *, confidence: float = 0.95
) -> StatResult:
    """Fisher's exact test for two proportions, for counts too small for the z-test.

    The two-sided p-value sums the tables that are no more likely than the observed one.
    ``ci`` is Newcombe's score interval, as in :func:`two_proportions`.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.fisher_exact(1, 10, 6, 10)
    <Fisher exact: estimate=0.5, 95% CI [0.08159, 0.7459], p=0.0573, n=10/10>
    """
    (k_a, n_a), (k_b, n_b) = _counts(k_a, n_a, "a"), _counts(k_b, n_b, "b")
    level = _level(confidence)
    hits = k_a + k_b
    low, high = max(0, hits - n_b), min(n_a, hits)
    k = np.arange(low, high, dtype=np.float64)
    steps = np.log((n_a - k) * (hits - k)) - np.log((k + 1) * (n_b - hits + k + 1))
    logs = np.concatenate(([0.0], np.cumsum(steps)))
    weights = np.exp(logs - logs.max())
    extreme = weights <= weights[k_a - low] * (1 + 1e-7)
    pvalue = min(1.0, float(weights[extreme].sum() / weights.sum()))
    gap = k_b / n_b - k_a / n_a
    ci = _newcombe(k_a, n_a, k_b, n_b, level)
    return StatResult("Fisher exact", gap, None, pvalue, ci, level, n=(n_a, n_b))


def _contingency(table: ArrayLike) -> tuple[Floats, Floats]:
    observed = np.asarray(table)
    if observed.ndim != 2 or observed.dtype.kind not in "biuf":
        raise SchemaError(
            f"a contingency table is a two-dimensional array of counts, got shape {observed.shape}"
        )
    counts = observed.astype(np.float64)
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise SchemaError("counts must be finite and not negative")
    rows, columns = counts.sum(axis=1), counts.sum(axis=0)
    if (rows == 0).any():
        raise SchemaError("a row of the contingency table is empty: every arm needs cases")
    counts, columns = counts[:, columns > 0], columns[columns > 0]
    return counts, np.outer(rows, columns) / counts.sum()


def chi_square(table: ArrayLike, /) -> StatResult:
    """Pearson's chi-square test of independence on a contingency table.

    Parameters
    ----------
    table
        Counts of cases, arms in rows and categories in columns. Categories nobody has are
        ignored. The approximation wants expected counts of about 5 or more.

    Returns
    -------
    StatResult
        ``estimate`` is Cramér's V (0: no association, 1: complete).

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.chi_square([[30, 50, 20], [45, 40, 15]])
    <chi-square: estimate=0.1553, statistic=4.825, df=2, p=0.0896, n=100/100>
    """
    counts, expected = _contingency(table)
    return _table_result("chi-square", counts, float(((counts - expected) ** 2 / expected).sum()))


def g_test(table: ArrayLike, /) -> StatResult:
    """Likelihood-ratio (G) test of independence; reads like :func:`chi_square`.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.g_test([[30, 50, 20], [45, 40, 15]])
    <G-test: estimate=0.1557, statistic=4.85, df=2, p=0.0885, n=100/100>
    """
    counts, expected = _contingency(table)
    seen = counts > 0
    g = 2 * float((counts[seen] * np.log(counts[seen] / expected[seen])).sum())
    return _table_result("G-test", counts, max(g, 0.0))


def _table_result(method: str, counts: Floats, statistic: float) -> StatResult:
    side = min(counts.shape) - 1
    df = (counts.shape[0] - 1) * (counts.shape[1] - 1)
    return StatResult(
        method,
        math.sqrt(statistic / (counts.sum() * side)) if side else 0.0,
        statistic,
        chi2_sf(statistic, df) if df else 1.0,
        df=df,
        n=tuple(round(r) for r in counts.sum(axis=1).tolist()),
    )


def sample_ratio(sizes: ArrayLike, /, *, expected: ArrayLike | None = None) -> StatResult:
    """Check arm sizes against the planned split (sample ratio mismatch).

    A very small p-value (below 0.001 is the usual alarm) means that cases were not
    assigned, logged or filtered as planned. Find the cause before you read any result.

    Parameters
    ----------
    sizes
        Cases per arm.
    expected
        Planned split in any unit, such as ``[1, 1]`` or ``[0.9, 0.1]``; equal by default.

    Returns
    -------
    StatResult
        ``statistic`` of the chi-square goodness-of-fit test; ``estimate`` is the largest
        deviation of an arm's share from the plan.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.sample_ratio([5000, 5320])
    <sample ratio chi-square: estimate=0.0155, statistic=9.922, df=1, p=0.00163, n=5000/5320>
    """
    observed = _sample(sizes, "sizes", 2)
    plan = np.ones(observed.shape[0]) if expected is None else _sample(expected, "expected")
    if plan.shape != observed.shape or (plan <= 0).any():
        raise SchemaError("expected needs one positive share per arm")
    total = observed.sum()
    if total <= 0 or (observed < 0).any():
        raise SchemaError("sizes must not be negative and must contain at least one case")
    plan = plan / plan.sum()
    statistic = float(((observed - total * plan) ** 2 / (total * plan)).sum())
    df = observed.shape[0] - 1
    return StatResult(
        "sample ratio chi-square",
        float(np.abs(observed / total - plan).max()),
        statistic,
        chi2_sf(statistic, df),
        df=df,
        n=tuple(int(v) for v in observed.tolist()),
    )


# ---------------------------------------------------------------------- effect sizes


def difference(
    a: ArrayLike,
    b: ArrayLike,
    /,
    *,
    of: str = "mean",
    confidence: float = 0.95,
    seed: Seed = 0,
) -> StatResult:
    """Difference ``b - a`` of means, proportions (means of 0/1 values) or quantiles.

    Means get Welch's interval, 0/1 data under ``of="proportion"`` Newcombe's, and
    ``"median"`` or ``"p90"`` a percentile bootstrap interval drawn with ``seed``.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.difference([0, 0, 1, 0], [1, 1, 0, 1], of="proportion")
    <difference of proportions: estimate=0.5, 95% CI [-0.1355, 0.7891], n=4/4>
    """
    if of == "proportion":
        k_a, n_a, k_b, n_b = _binary(a, b)
        found = two_proportions(k_a, n_a, k_b, n_b, confidence=confidence)
    elif quantile_of(of) is None:
        found = welch_t(a, b, confidence=confidence)
    else:
        found = bootstrap_difference(
            a, b, statistic=of, method="percentile", confidence=confidence, seed=seed
        )
    return StatResult(
        f"difference of {of}s", found.estimate, ci=found.ci, confidence=confidence, n=found.n
    )


def _binary(a: ArrayLike, b: ArrayLike) -> tuple[int, int, int, int]:
    x, y = _sample(a, "a"), _sample(b, "b")
    for name, values in (("a", x), ("b", y)):
        if not np.isin(values, (0, 1)).all():
            raise SchemaError(f"a proportion needs 0/1 or boolean values, but {name} has others")
    return int(x.sum()), x.shape[0], int(y.sum()), y.shape[0]


def ratio(
    a: ArrayLike,
    b: ArrayLike,
    /,
    *,
    of: str = "mean",
    confidence: float = 0.95,
    seed: Seed = 0,
) -> StatResult:
    """Ratio ``b / a`` of means, proportions or quantiles.

    The interval for means and proportions uses the delta method on the log scale and needs
    positive values on both sides (otherwise ``ci`` is ``None``); quantiles are
    bootstrapped with ``seed``. The estimate is ``nan`` when the control is zero.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.ratio([2, 3, 4, 3], [4, 6, 5, 6])
    <ratio of means: estimate=1.75, 95% CI [1.269, 2.413], n=4/4>
    """
    return _ratio(a, b, of, confidence, seed, 0.0, "ratio")


def relative_lift(
    a: ArrayLike,
    b: ArrayLike,
    /,
    *,
    of: str = "mean",
    confidence: float = 0.95,
    seed: Seed = 0,
) -> StatResult:
    """Relative change ``b / a - 1``: 0.1 means "10% more than control". See :func:`ratio`.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.relative_lift([2, 3, 4, 3], [4, 6, 5, 6])
    <relative lift of means: estimate=0.75, 95% CI [0.2694, 1.413], n=4/4>
    """
    return _ratio(a, b, of, confidence, seed, 1.0, "relative lift")


def _ratio(
    a: ArrayLike, b: ArrayLike, of: str, confidence: float, seed: Seed, shift: float, name: str
) -> StatResult:
    x, y = _sample(a, "a"), _sample(b, "b")
    level = _level(confidence)
    ci: tuple[float, float] | None = None
    n = (x.shape[0], y.shape[0])
    if of == "proportion":
        _binary(a, b)
    if of == "proportion" or quantile_of(of) is None:
        base, other = float(x.mean()), float(y.mean())
        if base > 0 and other > 0 and min(n) > 1:
            error = math.sqrt(
                float(x.var(ddof=1)) / (n[0] * base**2) + float(y.var(ddof=1)) / (n[1] * other**2)
            )
            half = norm_ppf(0.5 + level / 2) * error
            ci = (
                other / base * math.exp(-half) - shift,
                other / base * math.exp(half) - shift,
            )
    else:
        found = bootstrap_difference(
            x, y, statistic=of, relative=True, method="percentile", confidence=level, seed=seed
        )
        base, other = evaluate(x, of), evaluate(y, of)
        assert found.ci is not None
        if all(map(math.isfinite, found.ci)):
            ci = (found.ci[0] + 1 - shift, found.ci[1] + 1 - shift)
    estimate = other / base - shift if base else math.nan
    return StatResult(f"{name} of {of}s", estimate, ci=ci, confidence=level if ci else None, n=n)


def cohens_d(a: ArrayLike, b: ArrayLike, /, *, confidence: float = 0.95) -> StatResult:
    """Cohen's d: difference of means in units of the pooled standard deviation.

    The interval is the usual large-sample approximation. ``nan`` when both samples are
    constant.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.cohens_d([1, 2, 3, 4, 5], [2, 3, 4, 5, 6])
    <Cohen's d: estimate=0.6325, 95% CI [-0.6377, 1.903], n=5/5>
    """
    x, y = _sample(a, "a", 2), _sample(b, "b", 2)
    level = _level(confidence)
    x, y = _centred(x, y)
    m, n = x.shape[0], y.shape[0]
    pooled = ((m - 1) * float(x.var(ddof=1)) + (n - 1) * float(y.var(ddof=1))) / (m + n - 2)
    if pooled <= 0:
        return StatResult("Cohen's d", 0.0 if x[0] == y[0] else math.nan, n=(m, n))
    d = float(y.mean() - x.mean()) / math.sqrt(pooled)
    half = norm_ppf(0.5 + level / 2) * math.sqrt((m + n) / (m * n) + d * d / (2 * (m + n)))
    return StatResult("Cohen's d", d, ci=(d - half, d + half), confidence=level, n=(m, n))


def cliffs_delta(a: ArrayLike, b: ArrayLike, /, *, confidence: float = 0.95) -> StatResult:
    """Cliff's delta: ``P(b > a) - P(b < a)`` for random cases, between -1 and 1.

    An effect size for skewed data and outliers, because only the order of values counts.
    The interval is a large-sample one, cut off at -1 and 1.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.cliffs_delta([1, 2, 3, 4, 5], [2, 3, 4, 5, 6])
    <Cliff's delta: estimate=0.36, 95% CI [-0.3499, 1], n=5/5>
    """
    x, y = _sample(a, "a"), _sample(b, "b")
    level = _level(confidence)
    m, n = x.shape[0], y.shape[0]
    of_b = 2 * _wins(x, y) / m - 1  # per treatment case: share of controls beaten minus lost
    of_a = 1 - 2 * _wins(y, x) / n
    delta = float(of_b.mean())
    if min(m, n) < 2:
        return StatResult("Cliff's delta", delta, n=(m, n))
    error = math.sqrt(float(of_b.var(ddof=1)) / n + float(of_a.var(ddof=1)) / m)
    half = norm_ppf(0.5 + level / 2) * error
    ci = (max(-1.0, delta - half), min(1.0, delta + half))
    return StatResult("Cliff's delta", delta, ci=ci, confidence=level, n=(m, n))


def _aligned(p: Distribution, q: Distribution) -> tuple[Floats, Floats]:
    if isinstance(p, Mapping) and isinstance(q, Mapping):
        keys = list(dict.fromkeys([*p, *q]))
        p, q = [p.get(k, 0) for k in keys], [q.get(k, 0) for k in keys]
    x, y = _sample(p, "p"), _sample(q, "q")
    if x.shape != y.shape:
        raise SchemaError(f"p and q must describe the same categories, got {x.shape} and {y.shape}")
    if (x < 0).any() or (y < 0).any() or x.sum() <= 0 or y.sum() <= 0:
        raise SchemaError("a distribution needs non-negative weights with a positive sum")
    return x / x.sum(), y / y.sum()


def js_divergence(p: Floats, q: Floats) -> Floats:
    """Jensen-Shannon divergence in bits between the rows of two arrays."""
    middle = (p + q) / 2
    total = np.zeros(np.broadcast_shapes(p.shape, q.shape))
    for part in (p, q):
        logs = np.zeros(total.shape)
        np.log2(np.divide(part, middle, out=np.ones(total.shape), where=part > 0), out=logs)
        total += part * logs
    out: Floats = np.maximum(total.sum(axis=-1) / 2, 0.0)
    return out


def jensen_shannon(p: Distribution, q: Distribution, /) -> StatResult:
    """Jensen-Shannon divergence between two distributions, in bits (0 to 1).

    Parameters
    ----------
    p, q
        ``{category: weight}`` mappings, or arrays over the same categories. Weights are
        normalized, so counts are fine.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.jensen_shannon({"abc": 30, "ac": 10}, {"abc": 10, "ab": 30})
    <Jensen-Shannon divergence: estimate=0.5944>
    """
    x, y = _aligned(p, q)
    return StatResult("Jensen-Shannon divergence", float(js_divergence(x, y)))


def total_variation(p: Distribution, q: Distribution, /) -> StatResult:
    """Total variation distance: the share of cases that would have to change category.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.total_variation({"abc": 30, "ac": 10}, {"abc": 10, "ab": 30})
    <total variation distance: estimate=0.75>
    """
    x, y = _aligned(p, q)
    return StatResult("total variation distance", float(np.abs(x - y).sum() / 2))


# ---------------------------------------------------------------------- multiple comparisons


def adjust(
    pvalues: ArrayLike, /, *, method: Correction = "holm", alpha: float = 0.05
) -> Adjustment:
    """Correct p-values for the number of hypotheses tested.

    Parameters
    ----------
    pvalues
        Raw p-values. ``nan`` (not testable) is passed through and does not count.
    method
        ``"bonferroni"`` and ``"holm"`` bound the chance of *any* false positive (Holm
        finds at least as much, so prefer it); ``"bh"`` (Benjamini-Hochberg) bounds the
        expected *share* of false positives among the findings; ``"none"`` does nothing.
    alpha
        Level for ``rejected``.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.adjust([0.01, 0.04, 0.03, 0.005])
    <holm: 2 of 4 rejected at alpha=0.05, adjusted p=[0.03, 0.06, 0.06, 0.02]>
    """
    raw = np.array(pvalues, dtype=np.float64)
    if raw.ndim != 1 or ((raw < 0) | (raw > 1)).any():
        raise SchemaError("p-values must be a one-dimensional array of numbers between 0 and 1")
    known = np.flatnonzero(~np.isnan(raw))
    p = raw[known]
    m = p.shape[0]
    order = np.argsort(p, kind="stable")
    ranks = np.arange(1, m + 1)
    if method == "bonferroni":
        out = p * m
    elif method == "holm":
        out = np.empty(m)
        out[order] = np.maximum.accumulate(p[order] * (m - ranks + 1))
    elif method == "bh":
        out = np.empty(m)
        out[order] = np.minimum.accumulate((p[order] * m / ranks)[::-1])[::-1]
    elif method == "none":
        out = p
    else:
        raise OptionError(f"method must be 'holm', 'bonferroni', 'bh' or 'none', got {method!r}")
    adjusted = np.full(raw.shape[0], np.nan)
    adjusted[known] = np.minimum(out, 1.0)
    raw.flags.writeable = adjusted.flags.writeable = False
    return Adjustment(method, raw, adjusted, alpha)


def bonferroni(pvalues: ArrayLike, /, *, alpha: float = 0.05) -> Adjustment:
    """Bonferroni correction; see :func:`adjust`.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.bonferroni([0.01, 0.04, 0.03])
    <bonferroni: 1 of 3 rejected at alpha=0.05, adjusted p=[0.03, 0.12, 0.09]>
    """
    return adjust(np.asarray(pvalues), method="bonferroni", alpha=alpha)


def holm(pvalues: ArrayLike, /, *, alpha: float = 0.05) -> Adjustment:
    """Holm's step-down correction; see :func:`adjust`.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.holm([0.01, 0.04, 0.03])
    <holm: 1 of 3 rejected at alpha=0.05, adjusted p=[0.03, 0.06, 0.06]>
    """
    return adjust(np.asarray(pvalues), method="holm", alpha=alpha)


def benjamini_hochberg(pvalues: ArrayLike, /, *, alpha: float = 0.05) -> Adjustment:
    """Benjamini-Hochberg false discovery rate control; see :func:`adjust`.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.benjamini_hochberg([0.01, 0.04, 0.03])
    <bh: 3 of 3 rejected at alpha=0.05, adjusted p=[0.03, 0.04, 0.04]>
    """
    return adjust(np.asarray(pvalues), method="bh", alpha=alpha)


# ---------------------------------------------------------------------- planning


def _unit(value: float, name: str) -> float:
    if not 0 < value < 1:
        raise OptionError(f"{name} must be between 0 and 1 (exclusive), got {value!r}")
    return float(value)


def _arms(n_a: int, n_b: int | None, at_least: int) -> tuple[int, int]:
    sizes = (int(n_a), int(n_a if n_b is None else n_b))
    if min(sizes) < at_least:
        raise OptionError(f"each arm needs at least {at_least} case(s), got {sizes}")
    return sizes


def _smallest(enough: Callable[[int], bool], start: int) -> int:
    """Smallest ``n >= start`` for which a monotone condition holds."""
    high = start
    while not enough(high):
        if high > 10**15:
            raise OptionError("no realistic sample size reaches this power for such an effect")
        high *= 2
    low = start - 1 if high == start else high // 2
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (low, mid) if enough(mid) else (mid, high)
    return high


def _bisect(function: Callable[[float], float], target: float, low: float, high: float) -> float:
    """Where an increasing function crosses ``target``."""
    for _ in range(200):
        mid = (low + high) / 2
        if mid in (low, high):
            break
        low, high = (mid, high) if function(mid) < target else (low, mid)
    return high


def power_proportions(
    p_a: float, p_b: float, /, *, n_a: int, n_b: int | None = None, alpha: float = 0.05
) -> Plan:
    """Power of the two-proportion z-test when the true rates are ``p_a`` and ``p_b``.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.power_proportions(0.10, 0.12, n_a=4000)
    <plan for two-proportion z: n=4000/4000, effect=0.02, power=0.816, alpha=0.05>
    """
    _unit(alpha, "alpha")
    for name, p in (("p_a", p_a), ("p_b", p_b)):
        if not 0 <= p <= 1:
            raise OptionError(f"{name} must be a proportion between 0 and 1, got {p!r}")
    m, n = _arms(n_a, n_b, 1)
    z = norm_ppf(1 - alpha / 2)
    pooled = (m * p_a + n * p_b) / (m + n)
    null = math.sqrt(pooled * (1 - pooled) * (1 / m + 1 / n))
    true = math.sqrt(p_a * (1 - p_a) / m + p_b * (1 - p_b) / n)
    gap = abs(p_b - p_a)
    if null == 0:
        power = alpha  # both rates are 0 or both are 1: nothing to detect
    elif true == 0:
        power = float(gap > z * null)
    else:
        power = norm_cdf((gap - z * null) / true) + norm_cdf((-gap - z * null) / true)
    return Plan("two-proportion z", m, n, p_b - p_a, power, alpha)


def sample_size_proportions(
    p_a: float, p_b: float, /, *, power: float = 0.8, alpha: float = 0.05, allocation: float = 1.0
) -> Plan:
    """Cases per arm needed to detect the change from ``p_a`` to ``p_b``.

    Parameters
    ----------
    p_a, p_b
        Control rate and the treatment rate worth detecting.
    power, alpha
        Wanted power and two-sided level.
    allocation
        Treatment cases per control case (``n_b / n_a``).

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.sample_size_proportions(0.10, 0.12)
    <plan for two-proportion z: n=3841/3841, effect=0.02, power=0.800, alpha=0.05>
    """
    _unit(power, "power")
    if p_a == p_b:
        raise OptionError("p_a and p_b are equal: there is no effect to detect")
    if allocation <= 0:
        raise OptionError(f"allocation must be positive, got {allocation!r}")

    def plan(n: int) -> Plan:
        return power_proportions(p_a, p_b, n_a=n, n_b=math.ceil(n * allocation), alpha=alpha)

    return plan(_smallest(lambda n: plan(n).power >= power, 1))


def mde_proportions(
    p_a: float,
    /,
    *,
    n_a: int,
    n_b: int | None = None,
    power: float = 0.8,
    alpha: float = 0.05,
    direction: Literal["increase", "decrease"] = "increase",
) -> Plan:
    """Smallest change of a rate that a test with these arm sizes would detect.

    Raises
    ------
    ValueError
        If not even a change to 100% (or to 0%) would be detected with that power.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.mde_proportions(0.10, n_a=3841)
    <plan for two-proportion z: n=3841/3841, effect=0.02, power=0.800, alpha=0.05>
    """
    _unit(power, "power")
    if direction not in ("increase", "decrease"):
        raise OptionError(f"direction must be 'increase' or 'decrease', got {direction!r}")
    sign, room = (1, 1 - p_a) if direction == "increase" else (-1, p_a)

    def plan(gap: float) -> Plan:
        other = min(1.0, max(0.0, p_a + sign * gap))
        return power_proportions(p_a, other, n_a=n_a, n_b=n_b, alpha=alpha)

    if plan(room).power < power:
        raise OptionError(f"no {direction} from {p_a} reaches power {power} with so few cases")
    return plan(_bisect(lambda gap: plan(gap).power, power, 0.0, room))


def power_means(
    effect: float, /, *, sd: float, n_a: int, n_b: int | None = None, alpha: float = 0.05
) -> Plan:
    """Power of the t-test for a true difference ``effect`` of two means.

    Parameters
    ----------
    effect
        True difference of the means.
    sd
        Standard deviation of the values within an arm.
    n_a, n_b
        Cases per arm; ``n_b`` defaults to ``n_a``.
    alpha
        Two-sided level.

    Notes
    -----
    Integrates the normal power over the distribution of the estimated standard deviation,
    which is exact for normal data with equal variances.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.power_means(5, sd=10, n_a=64)
    <plan for t-test: n=64/64, effect=5, power=0.801, alpha=0.05>
    """
    _unit(alpha, "alpha")
    if not sd > 0:
        raise OptionError(f"sd must be positive, got {sd!r}")
    m, n = _arms(n_a, n_b, 2)
    df = m + n - 2
    shift = abs(effect) / (sd * math.sqrt(1 / m + 1 / n))
    critical = t_ppf2(alpha, df)
    reach = 10 / math.sqrt(2 * df)
    low, high = max(0.0, 1 - reach), 1 + reach
    nodes, weights = np.polynomial.legendre.leggauss(200)
    s = low + (high - low) * (nodes + 1) / 2  # estimated over true standard deviation
    log_density = (df - 1) * np.log(s) - df * (s * s - 1) / 2
    density = weights * np.exp(log_density - log_density.max())
    hit = norm_cdf_array(shift - critical * s) + norm_cdf_array(-shift - critical * s)
    power = float((density * hit).sum() / density.sum())
    return Plan("t-test", m, n, float(effect), min(power, 1.0), alpha)


def sample_size_means(
    effect: float,
    /,
    *,
    sd: float,
    power: float = 0.8,
    alpha: float = 0.05,
    allocation: float = 1.0,
) -> Plan:
    """Cases per arm needed to detect a difference ``effect`` of two means.

    Parameters are those of :func:`power_means` and :func:`sample_size_proportions`.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.sample_size_means(5, sd=10)
    <plan for t-test: n=64/64, effect=5, power=0.801, alpha=0.05>
    """
    _unit(power, "power")
    if effect == 0:
        raise OptionError("effect is zero: there is nothing to detect")
    if allocation <= 0:
        raise OptionError(f"allocation must be positive, got {allocation!r}")

    def plan(n: int) -> Plan:
        other = max(2, math.ceil(n * allocation))
        return power_means(effect, sd=sd, n_a=n, n_b=other, alpha=alpha)

    return plan(_smallest(lambda n: plan(n).power >= power, 2))


def mde_means(
    *, sd: float, n_a: int, n_b: int | None = None, power: float = 0.8, alpha: float = 0.05
) -> Plan:
    """Smallest difference of two means that a test with these arm sizes would detect.

    Examples
    --------
    >>> from intarsia.experiment import stats
    >>> stats.mde_means(sd=10, n_a=64)
    <plan for t-test: n=64/64, effect=4.991, power=0.800, alpha=0.05>
    """
    _unit(power, "power")

    def plan(effect: float) -> Plan:
        return power_means(effect, sd=sd, n_a=n_a, n_b=n_b, alpha=alpha)

    high = sd
    while plan(high).power < power:
        high *= 2
    return plan(_bisect(lambda effect: plan(effect).power, power, 0.0, high))
