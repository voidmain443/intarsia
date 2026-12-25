"""A/B comparison of event logs, with the case as the unit of analysis."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from intarsia.core import (
    COUNT,
    PVALUE,
    SECONDS,
    SHARE,
    DurationLike,
    EmptyLogError,
    EventLog,
    OptionError,
    PieceError,
    Result,
    SchemaError,
    Seed,
    Table,
    as_rng,
    check_choice,
    check_range,
    count_noun,
    humanize_duration,
    ignore_missing_activities,
    piece,
    unit_from,
    warn_missing_activities,
)
from intarsia.experiment import stats as st
from intarsia.experiment._metrics import Metric, MetricLike, as_metrics, warn_unknown
from intarsia.experiment._parallel import run_tasks
from intarsia.experiment._special import norm_ppf, norm_sf

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from intarsia.core import UnitFrom

__all__ = [
    "ABResult",
    "Comparison",
    "ab_test",
    "compare_funnel",
    "compare_logs",
    "segment_test",
]

Floats: TypeAlias = NDArray[np.float64]
Logs: TypeAlias = EventLog | Sequence[EventLog] | Mapping[str, EventLog]
Method: TypeAlias = Literal["auto", "welch", "permutation", "bootstrap", "mannwhitney"]
Metrics: TypeAlias = MetricLike | Iterable[MetricLike] | Mapping[str, MetricLike] | None

_METHODS = ("auto", "welch", "permutation", "bootstrap", "mannwhitney")
_CONTROL_NAMES = ("control", "ctrl", "baseline")
_CONTROL_PAIRS = (
    ("a", "b"),
    ("false", "true"),
    ("0", "1"),
    ("off", "on"),
    ("before", "after"),
    ("old", "new"),
)
_SRM_ALARM = 0.001


# ---------------------------------------------------------------------- results


@dataclass(frozen=True, eq=False)
class Comparison:
    """One metric in one treatment arm against the control.

    Attributes
    ----------
    metric, unit
        What was measured, and its unit: ``"seconds"``, ``"share"`` (0 to 1), ``"events"``,
        ``"JSD"`` (a divergence from 0 to 1), ``""`` (unknown), or the text
        given to :func:`metric`.
    control, treatment
        Names of the two arms.
    n_control, n_treatment
        Cases the metric is defined for (pairs of cases in a paired comparison).
    control_value, treatment_value
        The estimate in each arm (``nan`` for distributions).
    difference
        Treatment minus control, or the divergence of two distributions.
    lift
        ``difference / control_value``, ``nan`` if the control value is not positive.
    ci
        Confidence interval of ``difference`` at level ``1 - alpha``. It is **not**
        widened for multiple comparisons.
    pvalue, p_adjusted, significant
        Raw p-value, p-value corrected over the whole result, and ``p_adjusted < alpha``.
    method
        The procedure used.
    effect_size
        Cohen's d for means of numbers, otherwise ``nan``.
    segment
        Segment of the cases, in a segment analysis.
    note
        Why something could not be computed, or a caveat.

    Examples
    --------
    Made by :func:`ab_test` and its relatives:

    >>> import intarsia as ia
    >>> from intarsia.experiment import compare_logs, reach
    >>> a, b = (ia.EventLog.from_text(t) for t in ("vp*100, v*900", "vp*150, v*850"))
    >>> found = compare_logs(a, b, metrics=reach("p"))["reach(p)"]
    >>> found.control_value, found.treatment_value, round(found.difference, 3)
    (0.1, 0.15, 0.05)
    >>> [round(end, 3) for end in found.ci], found.significant
    ([0.021, 0.079], True)
    """

    metric: str
    unit: str
    control: str
    treatment: str
    n_control: int
    n_treatment: int
    control_value: float
    treatment_value: float
    difference: float
    ci: tuple[float, float]
    pvalue: float
    method: str
    effect_size: float = math.nan
    p_adjusted: float = math.nan
    significant: bool = False
    segment: str | None = None
    note: str = ""

    def _key(self) -> tuple[Any, ...]:
        """All fields, with ``nan`` replaced by something that equals itself."""
        values = [getattr(self, f.name) for f in fields(self)]
        return tuple(None if isinstance(v, float) and math.isnan(v) else v for v in values)

    def __eq__(self, other: object) -> bool:
        # ``repr`` handles the interval, whose two ends may be ``nan`` as well.
        return repr(self._key()) == repr(other._key()) if isinstance(other, Comparison) else False

    def __hash__(self) -> int:
        return hash(repr(self._key()))

    @property
    def lift(self) -> float:
        """Relative change against the control value."""
        return self.difference / self.control_value if self.control_value > 0 else math.nan

    def describe(self) -> str:
        """Return one plain-language sentence.

        Examples
        --------
        >>> import intarsia as ia
        >>> from intarsia.experiment import compare_logs, reach
        >>> a, b = (ia.EventLog.from_text(t) for t in ("vp*100, v*900", "vp*150, v*850"))
        >>> print(compare_logs(a, b, metrics=reach("p"))["reach(p)"].describe())
        reach(p): 10.0% → 15.0% (+5.0 pp, 95% CI +2.1 pp to +7.9 pp; +50.0% relative), p = 0.00072
        """
        p = _p_text(self.p_adjusted if not math.isnan(self.p_adjusted) else self.pvalue)
        if math.isnan(self.pvalue):
            return f"{self.metric}: not tested ({self.note or 'too few cases'})"
        if self.unit == "JSD":
            return f"{self.metric}: divergence {self.difference:.3g} on a scale from 0 to 1, {p}"
        shown = [_amount(v, self.unit) for v in (self.control_value, self.treatment_value)]
        gap, low, high = (_signed(v, self.unit) for v in (self.difference, *self.ci))
        lift = "" if math.isnan(self.lift) else f"; {self.lift * 100:+.1f}% relative"
        level = f"{self._level * 100:g}% CI"
        return f"{self.metric}: {shown[0]} → {shown[1]} ({gap}, {level} {low} to {high}{lift}), {p}"

    _level: float = field(default=0.95, repr=False)


def _p_text(p: float) -> str:
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.2g}"


def _amount(value: float, unit: str) -> str:
    if unit == "share":
        return f"{value * 100:.1f}%"
    return humanize_duration(value) if unit == SECONDS else f"{value:,.4g}"


def _signed(value: float, unit: str) -> str:
    if unit == "share":
        return f"{value * 100:+.1f} pp"
    return ("+" if value >= 0 else "") + _amount(value, unit)


@dataclass(frozen=True, repr=False)
class ABResult(Result):
    """The outcome of an A/B comparison.

    In a notebook it shows its summary line and its table; :meth:`plot` draws it.

    Attributes
    ----------
    comparisons
        One :class:`Comparison` per metric, treatment arm (and segment).
    arms
        ``((name, number of cases), ...)``, the control first.
    alpha, correction
        Significance level and multiple-comparison correction over all comparisons.
    srm
        Sample-ratio check of the arm sizes, or ``None`` when no split was planned.
    seed
        Seed that reproduces this result, also when none was given.
    exploratory
        True for segment analyses: findings are hypotheses to confirm, not conclusions.
    skipped
        Segments that could not be compared.
    paired
        True if every case was compared with itself in the other arm.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import ab_test, reach
    >>> a = ia.EventLog.from_text("view cart*300, view*700")
    >>> b = ia.EventLog.from_text("view cart*360, view*640")
    >>> result = ab_test({"control": a, "new page": b}, metrics=reach("cart"))
    >>> result
    ABResult(control (n=1,000) vs new page (n=1,000) · 1 of 1 significant)
    >>> print(result.summary().splitlines()[1])
    Arm sizes fit the planned split (p = 1).
    >>> result["reach(cart)"].significant
    True
    """

    comparisons: tuple[Comparison, ...]
    arms: tuple[tuple[str, int], ...]
    alpha: float
    correction: str
    srm: st.StatResult | None
    seed: int
    exploratory: bool = False
    skipped: tuple[str, ...] = ()
    paired: bool = False

    def __len__(self) -> int:
        return len(self.comparisons)

    def __iter__(self) -> Iterator[Comparison]:
        return iter(self.comparisons)

    def __getitem__(self, metric: str) -> Comparison:
        """The comparison of a metric; use :meth:`get` with several arms or segments."""
        return self.get(metric)

    def get(self, metric: str, *, arm: str | None = None, segment: str | None = None) -> Comparison:
        """Return the details of one comparison."""
        found = [
            c
            for c in self.comparisons
            if c.metric == metric
            and arm in (None, c.treatment)
            and (segment is None or c.segment == segment)
        ]
        if len(found) == 1:
            return found[0]
        if not found:
            names = list(dict.fromkeys(c.metric for c in self.comparisons))
            raise KeyError(f"no such comparison of {metric!r}; metrics are {names}")
        raise KeyError(f"{metric!r} was compared {len(found)} times: give arm= and segment=")

    @property
    def srm_ok(self) -> bool:
        """False if the arm sizes contradict the planned split (p < 0.001)."""
        return self.srm is None or self.srm.pvalue is None or self.srm.pvalue >= _SRM_ALARM

    def table(self) -> Table:
        """Return one row per comparison.

        Columns: ``metric``, ``arm``, ``unit``, ``n_control``, ``n_treatment``,
        ``control``, ``treatment``, ``difference``, ``lift``, ``ci_low``, ``ci_high``,
        ``pvalue``, ``p_adjusted``, ``significant``, ``method``; segment analyses have
        ``segment`` in front. The values stay numbers and are displayed in the
        ``unit`` of their row: seconds as ``4m 7s``, shares as ``29.9%`` and differences of
        shares in percentage points (``+6.3 pp``); p-values below 0.001 as
        ``<0.001``. Keep ``unit`` when you select columns, or they print as plain numbers.
        ``table.meta["arms"]`` holds the names of the arms, the control first.
        """
        rows = self.comparisons
        data: dict[str, Any] = {}
        if self.exploratory:
            data["segment"] = [c.segment for c in rows]
        data |= {
            "metric": [c.metric for c in rows],
            "arm": [c.treatment for c in rows],
            "unit": [c.unit for c in rows],
            "n_control": np.array([c.n_control for c in rows], np.int64),
            "n_treatment": np.array([c.n_treatment for c in rows], np.int64),
            "control": np.array([c.control_value for c in rows], np.float64),
            "treatment": np.array([c.treatment_value for c in rows], np.float64),
            "difference": np.array([c.difference for c in rows], np.float64),
            "lift": np.array([c.lift for c in rows], np.float64),
            "ci_low": np.array([c.ci[0] for c in rows], np.float64),
            "ci_high": np.array([c.ci[1] for c in rows], np.float64),
            "pvalue": np.array([c.pvalue for c in rows], np.float64),
            "p_adjusted": np.array([c.p_adjusted for c in rows], np.float64),
            "significant": np.array([c.significant for c in rows], np.bool_),
            "method": [c.method for c in rows],
        }
        # A divergence has no direction, so a plus sign would say something wrong.
        change = unit_from("unit", difference=True, unsigned=("JSD",))
        units: dict[str, str | UnitFrom] = {
            "n_control": COUNT,
            "n_treatment": COUNT,
            "control": unit_from("unit"),
            "treatment": unit_from("unit"),
            "difference": change,
            "ci_low": change,
            "ci_high": change,
            "lift": SHARE,
            "pvalue": PVALUE,
            "p_adjusted": PVALUE,
        }
        return Table(data, units=units, meta={"arms": [name for name, _ in self.arms]})

    def plot(self, **options: Any) -> Axes:
        """Draw the differences with their confidence intervals.

        Short for ``intarsia.plot.forest_chart(result, **options)``; needs matplotlib.

        Examples
        --------
        >>> import intarsia as ia
        >>> log = ia.datasets.ab_test_example(n_cases=2000)
        >>> result = ia.experiment.ab_test(log, metrics=ia.experiment.reach("purchase"))
        >>> ax = result.plot(title="More purchases")  # doctest: +SKIP
        """
        from intarsia.plot import forest_chart

        return forest_chart(self, **options)

    def summary(self) -> str:
        """Return the result in plain language, ready to paste."""
        (control, n_control), *others = self.arms
        against = ", ".join(f"{name} ({n:,} cases)" for name, n in others)
        fix = (
            "no correction"
            if self.correction == "none"
            else f"{_FIXES[self.correction]} correction"
        )
        base = control if "control" in control.casefold() else f"control {control}"
        lines = [
            f"{against} compared with {base} ({n_control:,} cases): "
            f"{count_noun(len(self), 'comparison')}, alpha = {self.alpha:g}, {fix}."
        ]
        if self.exploratory:
            lines.append(
                "EXPLORATORY segment analysis: treat findings as hypotheses for a new experiment."
            )
        if self.paired:
            lines.append("Paired: every case is compared with itself in the other arm.")
        if self.srm is not None and self.srm.pvalue is not None:
            if self.srm_ok:
                lines.append(f"Arm sizes fit the planned split ({_p_text(self.srm.pvalue)}).")
            else:
                lines.append(
                    "WARNING: arm sizes do not fit the planned split "
                    f"({_p_text(self.srm.pvalue)}). Check assignment and logging before "
                    "trusting anything below."
                )
        many = len(others) > 1

        def line(c: Comparison) -> str:
            where = [f"[{c.segment}]"] if c.segment is not None else []
            where += [f"{c.treatment} vs {c.control},"] if many else []
            return "  - " + " ".join([*where, c.describe()])

        tested = [c for c in self.comparisons if not math.isnan(c.pvalue)]
        groups = (
            ("Significant differences:", [c for c in tested if c.significant]),
            (
                "No significant difference (which does not prove there is none; look at the "
                "intervals):",
                [c for c in tested if not c.significant],
            ),
            ("Not tested:", [c for c in self.comparisons if math.isnan(c.pvalue)]),
        )
        for title, members in groups:
            if members:
                lines += [title, *map(line, members)]
        if self.skipped:
            lines.append(f"Segments with too few cases: {', '.join(self.skipped)}.")
        return "\n".join(lines)

    def __repr__(self) -> str:
        arms = " vs ".join(f"{name} (n={n:,})" for name, n in self.arms)
        found = sum(c.significant for c in self.comparisons)
        flags = ("" if self.srm_ok else " · sample ratio mismatch") + (
            " · exploratory" if self.exploratory else ""
        )
        flags += " · paired" if self.paired else ""
        return f"ABResult({arms} · {found} of {len(self)} significant{flags})"


_FIXES = {"holm": "Holm", "bonferroni": "Bonferroni", "bh": "Benjamini-Hochberg"}


# ---------------------------------------------------------------------- arms


def _known_control(names: Sequence[str]) -> str | None:
    """The arm whose name says that it is the control, if there is exactly one."""
    folded = {name.casefold(): name for name in names}
    if len(folded) < len(names):
        return None
    explicit = [folded[n] for n in _CONTROL_NAMES if n in folded]
    if explicit:
        return explicit[0] if len(explicit) == 1 else None
    if len(names) > 2 and set(folded) == {chr(ord("a") + i) for i in range(len(names))}:
        return folded["a"]
    return next((folded[pair[0]] for pair in _CONTROL_PAIRS if set(folded) == set(pair)), None)


def split_arms(logs: Logs, by: str, control: Any) -> tuple[tuple[str, ...], list[EventLog]]:
    """Names and logs of the arms, the control first.

    Of several logs the first is the control. The arms of one log have no order, so there
    the names have to say it, or the caller does.
    """
    single = isinstance(logs, EventLog)
    if isinstance(logs, EventLog):
        if logs.n_cases == 0:
            raise EmptyLogError("the log is empty: there is nothing to compare")
        if by not in logs.case_columns and by in logs:
            logs = logs.lift_to_case(by)  # raises if a case is in several arms
        found = logs.split_by(by) if by in logs.case_columns else {}
        if not found:
            raise SchemaError(
                f"no case attribute or column {by!r} that names the arm of each case; case "
                f"attributes are {list(logs.case_columns)}. Pass by=..., or two logs"
            )
        if None in found:
            raise SchemaError(
                f"{found[None].n_cases} cases have no value in {by!r}; remove them or assign "
                "them to an arm first"
            )
    elif isinstance(logs, Mapping):
        found = dict(logs)
    else:
        parts = list(logs)
        found = {
            chr(ord("A") + i) if len(parts) <= 26 else f"arm {i + 1}": log
            for i, log in enumerate(parts)
        }
    arms = {str(name): log for name, log in found.items()}
    if len(arms) < 2:
        raise SchemaError(f"a comparison needs at least two arms, got {list(arms)}")
    for name, log in arms.items():
        if not isinstance(log, EventLog):
            raise PieceError(f"arm {name!r} is a {type(log).__name__}, not an EventLog")
        if log.n_cases == 0:
            raise EmptyLogError(f"arm {name!r} has no cases, so it cannot be compared")
    if control is None:
        known = _known_control(list(arms)) if single else next(iter(arms))
        if known is None:
            raise OptionError(
                f"the arms in {by!r} are called {', '.join(map(repr, arms))}, which does not say "
                "which one the others are compared with. Name it: "
                + " or ".join(f"control={name!r}" for name in list(arms)[:3])
            )
        first = known
    elif str(control) in arms:
        first = str(control)
    else:
        raise OptionError(f"control {control!r} is not an arm; arms are {list(arms)}")
    names = (first, *(name for name in arms if name != first))
    return names, [arms[name] for name in names]


# ---------------------------------------------------------------------- inference


@dataclass(frozen=True)
class Options:
    method: str
    confidence: float
    n_resamples: int
    seed: int
    paired: bool = False


def rng_for(root: int, *path: object) -> np.random.Generator:
    """A stream that depends on the seed and on names, never on the order of work."""
    digest = hashlib.blake2b(repr((root, path)).encode("utf-8", "surrogatepass"), digest_size=16)
    return np.random.default_rng(int.from_bytes(digest.digest(), "big"))


def root_seed(seed: Seed) -> int:
    """One plain integer that stands for any seed argument."""
    if isinstance(seed, int | np.integer) and not isinstance(seed, bool):
        return int(seed)
    return int(as_rng(seed).integers(2**62))


@dataclass(frozen=True)
class _Estimate:
    difference: float
    ci: tuple[float, float]
    pvalue: float
    method: str
    effect_size: float = math.nan
    note: str = ""


_UNKNOWN = (math.nan, math.nan)


def is_skewed(x: Floats, y: Floats) -> bool:
    """Whether skewness makes the t approximation for ``mean(y) - mean(x)`` doubtful.

    Looks at the skewness of the sampling distribution of the difference, which shrinks
    with the number of cases and cancels between equal arms. It is computed twice, with the
    shape of each arm and with the common shape of both: a small arm that happens to miss
    the long tail looks harmless on its own, and that is exactly when the t-test errs.
    """
    n_a, n_b = x.shape[0], y.shape[0]
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return True
    left, right = x - x.mean(), y - y.mean()
    both = np.concatenate((left, right))
    for u, v in ((left, right), (both, both)):
        third = float((v**3).mean()) / n_b**2 - float((u**3).mean()) / n_a**2
        second = float((u**2).mean()) / n_a + float((v**2).mean()) / n_b
        if abs(third) > 0.1 * second**1.5:
            return True
    return False


def shuffled_t(x: Floats, y: Floats, options: Options, rng: np.random.Generator) -> _Estimate:
    """Permutation test of Welch's t, and the interval that its null distribution implies."""
    found = st.welch_t(x, y)
    gap, t = found.estimate or 0.0, found.statistic or 0.0
    error = gap / t if t and math.isfinite(t) else 0.0
    x, y = np.sort(x), np.sort(y)
    pooled = np.concatenate((x, y))
    pooled = pooled - pooled[0]
    total, n_a = pooled.shape[0], x.shape[0]
    exact = total <= 60 and math.comb(total, n_a) <= options.n_resamples
    null = st._shuffled(
        pooled, n_a, st._welch_statistic, None if exact else options.n_resamples, rng
    )
    slack = 1e-10 * abs(t) if math.isfinite(t) else 0.0
    extra = 0 if exact else 1
    tails = [np.count_nonzero(null >= t - slack), np.count_nonzero(null <= t + slack)]
    pvalue = min(1.0, 2 * (int(min(tails)) + extra) / (null.shape[0] + extra))
    if error > 0:
        alpha = 1 - options.confidence
        low, high = np.quantile(null, [alpha / 2, 1 - alpha / 2], method="inverted_cdf")
        ci = (gap - float(high) * error, gap - float(low) * error)
    else:
        ci = _UNKNOWN
    return _Estimate(gap, ci, pvalue, "permutation t")


def shuffled_p(x: Floats, y: Floats, options: Options, rng: np.random.Generator) -> float:
    """The p-value of :func:`shuffled_t` alone, with fewer shuffles where they settle it.

    Shuffling stops once 50 shuffles have been more extreme than the data on both sides:
    the p-value is then large, and known well enough (Besag and Clifford, 1991). Small
    p-values get all the shuffles.
    """
    total = x.shape[0] + y.shape[0]
    if total <= 60 and math.comb(total, x.shape[0]) <= options.n_resamples:
        return shuffled_t(x, y, options, rng).pvalue
    t = st.welch_t(x, y).statistic or 0.0
    pooled = np.concatenate((np.sort(x), np.sort(y)))
    slack = 1e-10 * abs(t) if math.isfinite(t) else 0.0
    done, above, below, size = 0, 0, 0, 250
    while done < options.n_resamples and min(above, below) < 50:
        size = min(size, options.n_resamples - done)
        null = st._shuffled(pooled, x.shape[0], st._welch_statistic, size, rng)
        above += int(np.count_nonzero(null >= t - slack))
        below += int(np.count_nonzero(null <= t + slack))
        done, size = done + size, 2 * size
    return min(1.0, 2 * (min(above, below) + 1) / (done + 1))


def compare_values(
    x: Floats, y: Floats, *, binary: bool, stat: str, options: Options, rng: np.random.Generator
) -> _Estimate:
    """Compare per-case values of two arms (``y`` minus ``x``)."""
    n_a, n_b = x.shape[0], y.shape[0]
    if min(n_a, n_b) == 0:
        return _Estimate(math.nan, _UNKNOWN, math.nan, "none", note="undefined for a whole arm")
    if stat != "mean":
        found = st.bootstrap_difference(
            x,
            y,
            statistic=stat,
            method="percentile",
            confidence=options.confidence,
            n_resamples=max(options.n_resamples, 10_000),  # quantiles resample at no cost
            seed=rng,
        )
        return _finish(found, "bootstrap")
    if binary and options.method == "auto":
        k_a, k_b = round(x.sum()), round(y.sum())
        share = (k_a + k_b) / (n_a + n_b)
        rare = min(n_a, n_b) * min(share, 1 - share) < 5
        test = st.fisher_exact if rare else st.two_proportions
        return _finish(
            test(k_a, n_a, k_b, n_b, confidence=options.confidence),
            "Fisher exact" if rare else "two-proportion z",
        )
    if min(n_a, n_b) < 2:
        gap = float(y.mean() - x.mean())
        return _Estimate(gap, _UNKNOWN, math.nan, "none", note="an arm has a single value")
    effect = math.nan if binary else (st.cohens_d(x, y).estimate or 0.0)
    method = options.method
    if method == "auto":
        method = "permutation" if is_skewed(x, y) else "welch"
    if method == "permutation":
        return replace(shuffled_t(x, y, options, rng), effect_size=effect)
    if method == "bootstrap":
        boot = st.bootstrap_difference(
            x, y, confidence=options.confidence, n_resamples=options.n_resamples, seed=rng
        )
        return _finish(boot, "bootstrap (bca)", effect)
    welch = st.welch_t(x, y, confidence=options.confidence)
    if method == "mannwhitney":
        ranks = st.mann_whitney(x, y)
        return replace(
            _finish(welch, "Mann-Whitney U", effect),
            pvalue=ranks.pvalue or 0.0,
            note="p-value from ranks, interval from Welch's t",
        )
    return _finish(welch, "Welch t", effect)


def _finish(found: st.StatResult, method: str, effect: float = math.nan) -> _Estimate:
    pvalue = math.nan if found.pvalue is None else found.pvalue
    return _Estimate(found.estimate or 0.0, found.ci or _UNKNOWN, pvalue, method, effect)


def _compare_profiles(
    metric: Metric, a: EventLog, b: EventLog, options: Options, rng: np.random.Generator
) -> _Estimate:
    """Permutation test on the divergence of two category distributions.

    Cases with the same profile (the categories they contribute, with multiplicity) are
    interchangeable, so shuffling cases between arms amounts to drawing, per profile, how
    many of its cases land in the first arm.
    """
    codes: dict[Hashable, int] = {}
    profiles: dict[tuple[tuple[int, int], ...], list[int]] = {}
    for side, log in enumerate((a, b)):
        for variant, n in sorted(log.to_variants().items()):
            tally: dict[int, int] = {}
            for category in metric.func(variant, **dict(metric.params)):
                code = codes.setdefault(category, len(codes))
                tally[code] = tally.get(code, 0) + 1
            profiles.setdefault(tuple(sorted(tally.items())), [0, 0])[side] += n
    if not codes:
        return _Estimate(math.nan, _UNKNOWN, math.nan, "none", note="undefined for a whole arm")
    cases = np.array(list(profiles.values()), dtype=np.int64).T
    size = len(codes)
    rows = np.repeat(np.arange(len(profiles)), [len(p) for p in profiles])
    entries = np.array([entry for p in profiles for entry in p], dtype=np.int64).reshape(-1, 2)
    totals = _Totals(rows, entries[:, 0], entries[:, 1], len(profiles), size)
    both = totals(cases)
    sums = both.sum(axis=1)
    if (sums == 0).any():
        return _Estimate(math.nan, _UNKNOWN, math.nan, "none", note="undefined for a whole arm")
    observed = float(st.js_divergence(both[0] / sums[0], both[1] / sums[1]))

    # A profile of one case that alone contributes one category, once, adds 1/total to its
    # arm and nothing to the other. Only the number of such cases per arm matters, so they
    # collapse into one pool. In logs where most cases are unique this is most of the work.
    pooled = cases.sum(axis=0)
    users = np.bincount(entries[:, 0], minlength=size)
    width = np.bincount(rows, minlength=len(profiles))
    lonely = np.zeros(len(profiles), dtype=bool)
    lonely[rows] = (users[entries[:, 0]] == 1) & (entries[:, 1] == 1)
    lonely &= (width == 1) & (pooled == 1)
    kept = ~lonely[rows]
    used, column = np.unique(entries[kept, 0], return_inverse=True)
    row = (np.cumsum(~lonely) - 1)[rows[kept]]
    groups = np.append(pooled[~lonely], np.count_nonzero(lonely))
    rest = _Totals(row, column, entries[kept, 1], len(groups), len(used))
    everything = rest(groups[None, :])

    n_a, n = int(cases[0].sum()), int(cases.sum())
    hits, left_over = 0, options.n_resamples
    shuffle = len(groups) * 8 > n  # hardly any repetition: shuffle the cases themselves
    while left_over:
        chunk = min(left_over, max(1, (1 << 22) // max(n if shuffle else 0, len(groups), size)))
        left_over -= chunk
        if shuffle:
            # The cases of a group lie side by side: count the chosen ones between its ends.
            chosen = np.cumsum(st.subsets(rng, n, n_a, chunk), axis=1, dtype=np.int32)
            ends = np.cumsum(groups)
            upto = np.where(ends > 0, chosen[:, np.maximum(ends, 1) - 1], 0)
            drawn = np.diff(upto, axis=1, prepend=0)
        else:
            drawn = rng.multivariate_hypergeometric(groups, n_a, size=chunk, method="marginals")
        alone = drawn[:, -1:].astype(np.float64)
        nothing = np.zeros_like(alone)
        first = rest(drawn)
        second = np.hstack((everything - first, nothing, groups[-1] - alone))
        first = np.hstack((first, alone, nothing))
        sums_a, sums_b = first.sum(axis=1, keepdims=True), second.sum(axis=1, keepdims=True)
        ok = ((sums_a > 0) & (sums_b > 0)).ravel()
        null = st.js_divergence(first[ok] / sums_a[ok], second[ok] / sums_b[ok])
        hits += int(np.count_nonzero(null >= observed - 1e-12)) + int((~ok).sum())
    pvalue = (1 + hits) / (1 + options.n_resamples)
    return _Estimate(observed, _UNKNOWN, pvalue, "permutation of cases")


class _Totals:
    """Category totals from numbers of cases per profile: a product with a sparse matrix."""

    def __init__(
        self, rows: NDArray[Any], columns: NDArray[Any], weights: NDArray[Any], n: int, size: int
    ) -> None:
        order = np.lexsort((rows, columns))
        self.rows, self.columns = rows[order], columns[order]
        self.weights = weights[order].astype(np.float64)
        self.n, self.size = n, size
        self.dense: Floats | None = None
        if n * size <= 1 << 24:
            self.dense = np.zeros((n, size))
            self.dense[self.rows, self.columns] = self.weights

    def __call__(self, drawn: NDArray[Any]) -> Floats:
        out: Floats
        if self.dense is not None:
            with np.errstate(all="ignore"):  # some BLAS builds raise spurious flags
                out = drawn.astype(np.float64) @ self.dense
            return out
        out = np.zeros((drawn.shape[0], self.size))
        present, starts = np.unique(self.columns, return_index=True)
        step = max(1, (1 << 23) // max(1, self.rows.shape[0]))
        for i in range(0, drawn.shape[0], step):
            part = drawn[i : i + step][:, self.rows] * self.weights
            out[i : i + step, present] = np.add.reduceat(part, starts, axis=1)
        return out


def _bootstrap_cases(
    metric: Metric, log: EventLog, value: float, rng: np.random.Generator
) -> tuple[float, int]:
    """Standard error of a per-log number, and how many resamples had none."""
    draws = []
    for _ in range(metric.resamples):
        again = log.take_cases(rng.integers(0, log.n_cases, size=log.n_cases), reindex=True)
        draws.append(metric.measure(again)[0])
    known = np.array([float(np.asarray(d)) for d in draws])
    usable = known[np.isfinite(known)]
    lost = known.shape[0] - usable.shape[0]
    return (float(usable.std(ddof=1)) if usable.shape[0] > 1 else math.nan), lost


def _run_metric(
    shared: tuple[tuple[str, ...], list[EventLog], Options], metric: Metric
) -> list[Comparison]:
    """All treatments against the control for one metric (one task)."""
    # The names were checked against the whole data; an arm may well lack an activity.
    # Entered here because worker processes do not inherit it.
    with ignore_missing_activities():
        return _compare_arms(metric, *shared)


def _compare_arms(
    metric: Metric, names: tuple[str, ...], logs: list[EventLog], options: Options
) -> list[Comparison]:
    if options.paired:
        return [
            _run_pair(metric, names[0], name, logs[0], log, options)
            for name, log in zip(names[1:], logs[1:], strict=True)
        ]
    if metric.kind == "distribution":
        for step in metric.before:
            logs = [step(log) for log in logs]
        out = []
        for name, log in zip(names[1:], logs[1:], strict=True):
            sizes = (logs[0].n_cases, log.n_cases)
            if min(sizes) == 0:
                found = _Estimate(math.nan, _UNKNOWN, math.nan, "none", note="an arm is empty")
            else:
                rng = rng_for(options.seed, metric.name, name)
                found = _compare_profiles(metric, logs[0], log, options, rng)
            out.append(_row(metric, "JSD", names[0], name, sizes, _UNKNOWN, found))
        return out
    measured = [metric.measure(log) for log in logs]
    if any(isinstance(v, float) for v, _ in measured):
        # An array here is the empty one of an arm that lost all its cases to a filter.
        numbers = [v if isinstance(v, float) else math.nan for v, _ in measured]
        return _compare_numbers(metric, names, logs, numbers, options)
    # Sorted, so that not even rounding depends on the order of the cases.
    values = [np.sort(v[~np.isnan(v)]) for v, _ in measured if isinstance(v, np.ndarray)]
    for name, v in zip(names, values, strict=True):
        if not np.isfinite(v).all():
            raise PieceError(f"metric {metric.name!r} is infinite for some cases of arm {name!r}")
    binary = all(flag for (_, flag), v in zip(measured, values, strict=True) if v.shape[0])
    unit = metric.unit or ("share" if binary else "")
    level = [st.evaluate(v, metric.stat) if v.shape[0] else math.nan for v in values]
    out = []
    for i, name in enumerate(names[1:], start=1):
        found = compare_values(
            values[0],
            values[i],
            binary=binary,
            stat=metric.stat,
            options=options,
            rng=rng_for(options.seed, metric.name, name),
        )
        sizes = (values[0].shape[0], values[i].shape[0])
        out.append(_row(metric, unit, names[0], name, sizes, (level[0], level[i]), found))
    return out


def _match(a: EventLog, b: EventLog) -> tuple[EventLog, EventLog, int]:
    """The cases with the same id in both logs, aligned, and how many have no partner."""
    if np.array_equal(a.case_ids, b.case_ids):
        return a, b, 0
    place = {case: i for i, case in enumerate(b.case_ids.tolist())}
    found = [(i, place[c]) for i, c in enumerate(a.case_ids.tolist()) if c in place]
    left, right = np.array(found, dtype=np.int64).reshape(-1, 2).T
    lost = a.n_cases + b.n_cases - 2 * len(found)
    return a.take_cases(left), b.take_cases(right), lost


def _run_pair(
    metric: Metric, control: str, treatment: str, a: EventLog, b: EventLog, options: Options
) -> Comparison:
    """One metric on the same cases in two logs."""
    for step in metric.before:
        a, b = step(a), step(b)
    metric = replace(metric, before=())
    a, b, lost = _match(a, b)
    rng = rng_for(options.seed, metric.name, treatment, "paired")
    values, sizes, unit = _UNKNOWN, (a.n_cases, a.n_cases), metric.unit
    if a.n_cases == 0:
        found = _Estimate(math.nan, _UNKNOWN, math.nan, "none", note="no case is in both arms")
    elif metric.kind == "distribution":
        found = _swap_profiles(metric, a, b, options, rng)
    else:
        (x, yes_a), (y, yes_b) = metric.measure(a), metric.measure(b)
        if isinstance(x, float) or isinstance(y, float):
            values = (float(x), float(y))  # one number per log
            found = _resample_pairs(metric, a, b, values, options, rng)
        else:
            known = ~(np.isnan(x) | np.isnan(y))
            x, y = x[known], y[known]
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise PieceError(f"metric {metric.name!r} is infinite for some cases")
            order = np.lexsort((y, x))  # results must not depend on the order of the cases
            x, y = x[order], y[order]
            binary = yes_a and yes_b
            unit = unit or ("share" if binary else "")
            sizes = (x.shape[0], x.shape[0])
            if x.shape[0]:
                values = (st.evaluate(x, metric.stat), st.evaluate(y, metric.stat))
            found = _compare_pairs(x, y, binary, metric.stat, options, rng)
    if lost and not found.note:
        found = replace(found, note=f"{lost} cases without a partner left out")
    return _row(metric, unit, control, treatment, sizes, values, found)


def _compare_pairs(
    x: Floats, y: Floats, binary: bool, stat: str, options: Options, rng: np.random.Generator
) -> _Estimate:
    n = x.shape[0]
    if n == 0:
        return _Estimate(math.nan, _UNKNOWN, math.nan, "none", note="undefined for all pairs")
    if stat != "mean":
        observed = st.evaluate(y, stat) - st.evaluate(x, stat)
        q = 0.5 if (level := st.quantile_of(stat)) is None else level
        drawn: list[Floats] = []
        for size in st._chunks(options.n_resamples, 2 * n):
            rows = rng.integers(0, n, size=(size, n))
            drawn.append(np.quantile(y[rows], q, axis=1) - np.quantile(x[rows], q, axis=1))
        null = np.concatenate(drawn)
        tail = (1 - options.confidence) / 2
        low, high = np.quantile(null, [tail, 1 - tail])
        extreme = np.abs(null - observed) >= abs(observed) - 1e-12 * max(1.0, abs(observed))
        pvalue = (1 + int(np.count_nonzero(extreme))) / (1 + null.shape[0])
        return _Estimate(observed, (float(low), float(high)), pvalue, "paired bootstrap")
    if binary:
        return _finish(st.mcnemar(x, y, confidence=options.confidence), "McNemar exact")
    if n < 2:
        gap = float(y[0] - x[0])
        return _Estimate(gap, _UNKNOWN, math.nan, "none", note="there is a single pair")
    effect = st.cohens_d(x, y).estimate or 0.0
    found = _finish(st.paired_t(x, y, confidence=options.confidence), "paired t", effect)
    if found.pvalue == 0 and found.ci[0] == found.ci[1]:
        # The same shift in every case leaves no variance to test against. That all signs
        # agree still has this probability by chance.
        found = replace(found, pvalue=2.0 ** (1 - n))
    return found


def _resample_pairs(
    metric: Metric,
    a: EventLog,
    b: EventLog,
    values: tuple[float, float],
    options: Options,
    rng: np.random.Generator,
) -> _Estimate:
    """Compare one number per log by resampling cases, the same ones in both logs."""
    gap = values[1] - values[0]
    draws = []
    for _ in range(metric.resamples):
        rows = rng.integers(0, a.n_cases, size=a.n_cases)
        x, y = (metric.measure(log.take_cases(rows, reindex=True))[0] for log in (a, b))
        draws.append(float(y) - float(x))
    known = np.array(draws)[np.isfinite(draws)]
    lost = len(draws) - known.shape[0]
    error = float(known.std(ddof=1)) if known.shape[0] > 1 else math.nan
    return _from_error(gap, error, options, "paired case bootstrap", lost)


def _swap_profiles(
    metric: Metric, a: EventLog, b: EventLog, options: Options, rng: np.random.Generator
) -> _Estimate:
    """Permutation test on the divergence of two distributions that swaps within pairs."""
    pairs = Counter(zip(a.to_traces(), b.to_traces(), strict=True))
    codes: dict[Hashable, int] = {}
    totals = (Counter[int](), Counter[int]())
    entries: list[tuple[int, int, int]] = []
    groups: list[int] = []
    for variants, n in sorted(pairs.items()):
        tallies = []
        for total, variant in zip(totals, variants, strict=True):
            made = metric.func(variant, **dict(metric.params))
            tally = Counter(codes.setdefault(c, len(codes)) for c in made)
            tallies.append(tally)
            for code, k in tally.items():
                total[code] += k * n
        moved = {c: tallies[1][c] - tallies[0][c] for c in {**tallies[0], **tallies[1]}}
        if any(moved.values()):
            entries += [(len(groups), c, k) for c, k in moved.items() if k]
            groups.append(n)
    if not all(totals):
        return _Estimate(math.nan, _UNKNOWN, math.nan, "none", note="undefined for a whole arm")
    size = len(codes)
    left, right = (np.array([t[c] for c in range(size)], np.float64) for t in totals)
    observed = float(st.js_divergence(left / left.sum(), right / right.sum()))
    method = "permutation within pairs"
    if not groups:
        return _Estimate(observed, _UNKNOWN, 1.0, method)
    rows, columns, weights = np.array(entries, dtype=np.int64).T
    change = _Totals(rows, columns, weights, len(groups), size)
    hits = 0
    for chunk in st._chunks(options.n_resamples, max(len(groups), size)):
        moves = change(rng.binomial(groups, 0.5, size=(chunk, len(groups))))
        first, second = left + moves, right - moves
        sums_a, sums_b = first.sum(axis=1, keepdims=True), second.sum(axis=1, keepdims=True)
        ok = ((sums_a > 0) & (sums_b > 0)).ravel()
        null = st.js_divergence(first[ok] / sums_a[ok], second[ok] / sums_b[ok])
        hits += int(np.count_nonzero(null >= observed - 1e-12)) + int((~ok).sum())
    return _Estimate(observed, _UNKNOWN, (1 + hits) / (1 + options.n_resamples), method)


def _from_error(gap: float, error: float, options: Options, method: str, lost: int) -> _Estimate:
    """A z test and interval from a bootstrap standard error."""
    if math.isnan(gap) or math.isnan(error):
        return _Estimate(gap, _UNKNOWN, math.nan, "none", note="undefined for an arm")
    if error == 0:
        pvalue = 1.0 if gap == 0 else math.nan
        return _Estimate(gap, (gap, gap), pvalue, method, note="does not vary")
    z = norm_ppf(0.5 + options.confidence / 2)
    note = f"undefined in {lost} resamples" if lost else ""
    pvalue = min(1.0, 2 * norm_sf(abs(gap) / error))
    return _Estimate(gap, (gap - z * error, gap + z * error), pvalue, method, note=note)


def _compare_numbers(
    metric: Metric,
    names: tuple[str, ...],
    logs: list[EventLog],
    values: list[float],
    options: Options,
) -> list[Comparison]:
    errors = [
        _bootstrap_cases(metric, log, value, rng_for(options.seed, metric.name, "arm", name))
        for name, log, value in zip(names, logs, values, strict=True)
    ]
    out = []
    for i, name in enumerate(names[1:], start=1):
        gap = values[i] - values[0]
        error = math.hypot(errors[0][0], errors[i][0])
        lost = errors[0][1] + errors[i][1]
        found = _from_error(gap, error, options, "case bootstrap", lost)
        sizes = (logs[0].n_cases, logs[i].n_cases)
        out.append(_row(metric, metric.unit, names[0], name, sizes, (values[0], values[i]), found))
    return out


def _row(
    metric: Metric,
    unit: str,
    control: str,
    treatment: str,
    sizes: tuple[int, int],
    values: tuple[float, float],
    found: _Estimate,
) -> Comparison:
    return Comparison(
        metric.name,
        unit,
        control,
        treatment,
        *sizes,
        *values,
        found.difference,
        found.ci,
        found.pvalue,
        found.method,
        found.effect_size,
        note=found.note,
    )


def _corrected(
    rows: Sequence[Comparison], alpha: float, correction: st.Correction
) -> tuple[Comparison, ...]:
    adjusted = st.adjust([c.pvalue for c in rows], method=correction, alpha=alpha)
    return tuple(
        replace(c, p_adjusted=p, significant=hit, _level=1 - alpha)
        for c, p, hit in zip(
            rows, adjusted.adjusted.tolist(), adjusted.rejected.tolist(), strict=True
        )
    )


def _options(alpha: float, method: str, n_resamples: int, seed: Seed) -> Options:
    check_range(alpha, "alpha", low=0, high=1, low_open=True, high_open=True)
    check_choice(method, _METHODS, "method")
    check_range(n_resamples, "n_resamples", low=100, integer=True)
    return Options(method, 1 - alpha, int(n_resamples), root_seed(seed))


def _whole(logs: Logs, parts: Iterable[EventLog]) -> EventLog | tuple[str, ...]:
    """What activity names are checked against: the log, or the names in all logs."""
    if isinstance(logs, EventLog):
        return logs
    return tuple(dict.fromkeys(a for log in parts for a in log.activities))


def _ratio_check(names: tuple[str, ...], logs: list[EventLog], split: Any) -> st.StatResult | None:
    if split is None:
        return None
    if isinstance(split, Mapping):
        shares = {str(k): v for k, v in split.items()}
        if set(shares) != set(names):
            raise SchemaError(f"split must name every arm {list(names)}, got {list(shares)}")
        split = [shares[name] for name in names]
    elif split is not None and not isinstance(split, str):
        raise SchemaError(
            f"split must be a mapping such as {{'control': 0.9, 'treatment': 0.1}}, got {split!r}"
        )
    elif isinstance(split, str) and split != "equal":
        raise OptionError(f"split must be 'equal', a mapping or None, got {split!r}")
    else:
        split = None
    return st.sample_ratio([log.n_cases for log in logs], expected=split)


# ---------------------------------------------------------------------- public functions


@piece
def ab_test(
    logs: EventLog | Sequence[EventLog] | Mapping[str, EventLog],
    /,
    *,
    by: str = "arm",
    control: Any = None,
    metrics: Metrics = None,
    alpha: float = 0.05,
    method: Method = "auto",
    n_resamples: int = 2000,
    correction: st.Correction = "holm",
    split: Mapping[Any, float] | Literal["equal"] | None = "equal",
    paired: bool = False,
    n_jobs: int = 1,
    seed: Seed = None,
) -> ABResult:
    """Test whether the arms of an experiment differ, metric by metric.

    **The case is the unit of analysis.** Every metric is first reduced to one value per
    case, and tests, intervals and resampling treat cases, never events, as the independent
    observations. Events of one case depend on each other; counting them separately would
    make noise look significant. For the same reason the case must be what was randomized:
    if users were assigned to arms but have several sessions each, use the user as case.

    Parameters
    ----------
    logs
        One log whose cases carry their arm (see ``by``), or one log per arm: a sequence
        (then named ``A``, ``B``, ...) or a ``{name: log}`` mapping.
    by
        Case attribute, or event column constant within each case, that holds the arm.
    control
        The arm the others are compared with. Of several logs it is the first one by
        default. The arms of a single log have no order, so their names decide, in any
        capitalization: an arm called ``control``, ``ctrl`` or ``baseline``; ``A`` of ``A``,
        ``B`` (``C``, ...); or the first of exactly these pairs: ``False``/``True``,
        ``0``/``1``, ``off``/``on``, ``before``/``after``, ``old``/``new``. With any other
        names you have to say it.
    metrics
        A metric, a list, or a ``{name: metric}`` mapping. Items are :class:`Metric`
        objects such as ``reach("pay")``, the names ``"duration"``, ``"case_length"``,
        ``"variants"``, ``"activities"``, ``"directly_follows"``, or any function or piece
        of a log (see :func:`metric`). Those five names are the default (without
        ``"duration"`` for order-only logs).
    alpha
        Level of the tests; intervals have confidence ``1 - alpha``.
    method
        How means are compared. ``"auto"`` uses a two-proportion z-test for yes/no metrics
        (Fisher's exact test when fewer than 5 cases are expected in a cell), Welch's t for
        numbers, and a permutation test of Welch's t when skewed values and few cases make
        the t approximation doubtful. ``"welch"``, ``"permutation"``, ``"bootstrap"``
        (BCa) and ``"mannwhitney"`` (p-value only) force one procedure. Medians and other
        quantiles always use a percentile bootstrap, per-log numbers a case bootstrap, and
        distributions a permutation test.
    n_resamples
        Shuffles or resamples. A permutation p-value cannot be smaller than
        ``2 / (n_resamples + 1)``: raise it if you test many metrics.
    correction
        ``"holm"``, ``"bonferroni"``, ``"bh"`` or ``"none"``, over all comparisons of the
        result.
    split
        Planned allocation for the sample-ratio check: ``"equal"``, a mapping such as
        ``{"control": 0.9, "treatment": 0.1}``, or ``None`` to skip the check.
    paired
        The logs hold **the same cases** (equal case ids) under different conditions, as
        :func:`intarsia.simulate.scenarios` returns them. Each case is then compared with
        itself, which removes the differences between cases from the noise: a paired t-test
        for numbers, McNemar's exact test for yes/no metrics, resampling of pairs for
        quantiles and per-log numbers, and swaps within pairs for distributions. ``method``
        and ``split`` do not apply. Cases that are missing, or for which a metric is
        undefined, in one of the two logs are left out. Never use it for a real experiment,
        where the arms hold different cases.
    n_jobs
        Worker processes (one task per metric); ``-1`` for all CPUs. Never changes results.
    seed
        Seed of all resampling. ``result.seed`` records the one used.

    Returns
    -------
    ABResult
        With ``.table()``, ``.summary()``, ``.srm`` and ``result["metric name"]``.

    Raises
    ------
    EmptyLogError
        If an arm has no cases.
    OptionError
        If the names of the arms do not tell which one is the control.
    MissingRoleError
        If a time metric is used on an order-only log.

    Notes
    -----
    A metric that is undefined for a case (``time_to("pay")`` when nobody paid) leaves the
    case out; ``n_control`` and ``n_treatment`` say how many cases remain.

    Results depend on the cases of each arm, not on their order.

    Activities that a metric names are checked once against all the data: a name that
    occurs nowhere gives one :class:`intarsia.MissingActivityWarning`, a name that is absent
    from one arm none.

    Cases are taken to be independent of each other. In a simulation with queues they are
    not, paired or not: one long service delays everybody behind it. There, run the
    simulation with several seeds, and compare one number per run with
    :func:`intarsia.experiment.stats.paired_t`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import ab_test, count, reach
    >>> a = ia.EventLog.from_text("view cart pay*100, view cart*200, view*700")
    >>> b = ia.EventLog.from_text("view cart pay*150, view cart*200, view*650")
    >>> result = ab_test({"control": a, "new page": b}, metrics=[reach("pay"), count("view")])
    >>> result
    ABResult(control (n=1,000) vs new page (n=1,000) · 1 of 2 significant)
    >>> result.table().select("metric", "unit", "control", "treatment", "p_adjusted", "significant")
    metric       unit    control  treatment  p_adjusted  significant
    reach(pay)   share     10.0%      15.0%       0.001  True
    count(view)  events        1          1       1.000  False
    [2 rows × 6 columns]
    """
    options = replace(_options(alpha, method, n_resamples, seed), paired=bool(paired))
    if paired and isinstance(logs, EventLog):
        raise SchemaError(
            "paired=True needs one log per arm that share their case ids, such as the result "
            "of intarsia.simulate.scenarios(); the arms of a single log hold different cases"
        )
    names, parts = split_arms(logs, by, control)
    if paired:
        if method != "auto":
            raise PieceError(f"method={method!r} does not apply to a paired comparison")
        for name, part in zip(names[1:], parts[1:], strict=True):
            if _match(parts[0], part)[0].n_cases == 0:
                raise SchemaError(f"arms {names[0]!r} and {name!r} have no case id in common")
    chosen = as_metrics(metrics, parts)
    warn_unknown(chosen, _whole(logs, parts), "ab_test()")
    check = None if paired else _ratio_check(names, parts, split)
    found = run_tasks(_run_metric, (names, parts, options), chosen, n_jobs)
    return ABResult(
        _corrected([c for rows in found for c in rows], alpha, correction),
        tuple((name, log.n_cases) for name, log in zip(names, parts, strict=True)),
        alpha,
        correction,
        check,
        options.seed,
        paired=options.paired,
    )


def compare_logs(
    a: EventLog,
    b: EventLog,
    /,
    *,
    names: tuple[str, str] = ("A", "B"),
    metrics: Metrics = None,
    alpha: float = 0.05,
    method: Method = "auto",
    n_resamples: int = 2000,
    correction: st.Correction = "holm",
    paired: bool = False,
    n_jobs: int = 1,
    seed: Seed = None,
) -> ABResult:
    """Compare log ``b`` with log ``a``: :func:`ab_test` for two logs of any origin.

    The same as ``ab_test({"A": a, "B": b}, split=None)``. It is meant for logs that were
    not split by a random assignment (before and after, two branches), so there is no
    planned split to check the numbers of cases against. Statistics cannot tell you *why*
    such logs differ: without randomization a difference is not proof of an effect.

    Parameters
    ----------
    a, b
        The baseline and the log to compare with it.
    names
        How to call them.
    metrics, alpha, method, n_resamples, correction, paired, n_jobs, seed
        See :func:`ab_test`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import compare_logs, reach
    >>> before = ia.EventLog.from_text("order check ship*80, order ship*20")
    >>> after = ia.EventLog.from_text("order check ship*50, order ship*50")
    >>> compare_logs(before, after, metrics=reach("check"), names=("2023", "2024"))
    ABResult(2023 (n=100) vs 2024 (n=100) · 1 of 1 significant)
    """
    if names[0] == names[1]:
        raise OptionError(f"names must be two different names, got {names!r}")
    return ab_test(
        {names[0]: a, names[1]: b},
        control=names[0],
        metrics=metrics,
        alpha=alpha,
        method=method,
        n_resamples=n_resamples,
        correction=correction,
        split=None,
        paired=paired,
        n_jobs=n_jobs,
        seed=seed,
    )


@piece
def compare_funnel(
    logs: EventLog | Sequence[EventLog] | Mapping[str, EventLog],
    /,
    *,
    steps: Iterable[str | Iterable[str]],
    strict: bool = False,
    within: DurationLike | None = None,
    by: str = "arm",
    control: Any = None,
    alpha: float = 0.05,
    correction: st.Correction = "holm",
    split: Mapping[Any, float] | Literal["equal"] | None = "equal",
) -> ABResult:
    """Compare the arms at every step of a funnel.

    Counts come from :func:`intarsia.stats.funnel`, so all numbers agree with it.

    Parameters
    ----------
    logs, by, control, alpha, correction
        See :func:`ab_test`.
    steps, strict, within
        The funnel; see :func:`intarsia.stats.funnel`.
    split
        Planned allocation for the sample-ratio check, as in :func:`ab_test`. ``None``
        skips it, for logs that were not assigned at random (before and after).

    Returns
    -------
    ABResult
        ``"view → cart"`` compares the conversion from one step to the next among the
        cases that reached the first; ``"view ⇒ pay (overall)"`` the conversion since the
        start of the funnel. Step conversions after the first condition on reaching a step,
        which the treatment may have changed: rely on the overall conversion for the
        verdict and on the steps to locate it.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import compare_funnel
    >>> a = ia.EventLog.from_text("view cart pay*100, view cart*200, view*700")
    >>> b = ia.EventLog.from_text("view cart pay*160, view cart*140, view*700")
    >>> found = compare_funnel([a, b], steps=["view", "cart", "pay"])
    >>> found.table().select("metric", "unit", "control", "treatment", "difference", "significant")
    metric                unit   control  treatment  difference  significant
    view → cart           share    30.0%      30.0%      0.0 pp  False
    cart → pay            share    33.3%      53.3%    +20.0 pp  True
    view ⇒ pay (overall)  share    10.0%      16.0%     +6.0 pp  True
    [3 rows × 6 columns]
    """
    from intarsia import stats as log_stats

    options = _options(alpha, "auto", 100, 0)
    names, parts = split_arms(logs, by, control)
    parsed = [s if isinstance(s, str) else tuple(s) for s in steps]
    if len(parsed) < 2:
        raise OptionError(f"steps must name at least two steps of the funnel, got {parsed!r}")
    wanted = [name for s in parsed for name in ((s,) if isinstance(s, str) else s)]
    warn_missing_activities(_whole(logs, parts), wanted, where="compare_funnel()")
    with ignore_missing_activities():
        tables = [
            log_stats.funnel(log, steps=parsed, strict=strict, within=within) for log in parts
        ]
    reached = [t["cases"] for t in tables]
    labels = [str(a) for a in tables[0]["activity"]]
    pairs = [(f"{labels[k - 1]} → {labels[k]}", k - 1, k) for k in range(1, len(labels))]
    pairs += [(f"{labels[0]} ⇒ {labels[k]} (overall)", 0, k) for k in range(2, len(labels))]
    rows = []
    for title, base, goal in pairs:
        measure = Metric(title, len, unit="share")
        values = [
            np.repeat([1.0, 0.0], [r[goal], r[base] - r[goal]]) if r[base] else np.empty(0)
            for r in reached
        ]
        level = [float(v.mean()) if v.shape[0] else math.nan for v in values]
        for i, name in enumerate(names[1:], start=1):
            found = compare_values(
                values[0], values[i], binary=True, stat="mean", options=options, rng=as_rng(0)
            )
            sizes = (values[0].shape[0], values[i].shape[0])
            rows.append(_row(measure, "share", names[0], name, sizes, (level[0], level[i]), found))
    return ABResult(
        _corrected(rows, alpha, correction),
        tuple((name, log.n_cases) for name, log in zip(names, parts, strict=True)),
        alpha,
        correction,
        _ratio_check(names, parts, split),
        options.seed,
    )


@piece
def segment_test(
    logs: EventLog | Sequence[EventLog] | Mapping[str, EventLog],
    /,
    *,
    segment: str,
    by: str = "arm",
    control: Any = None,
    metrics: Metrics = None,
    alpha: float = 0.05,
    method: Method = "auto",
    n_resamples: int = 2000,
    correction: st.Correction = "holm",
    min_cases: int = 20,
    seed: Seed = None,
) -> ABResult:
    """Repeat an A/B test inside every segment of a case attribute. **Exploratory.**

    Looking into many segments finds differences by chance, so p-values are corrected over
    all segments and metrics together, and the result is labeled exploratory. A difference
    that is significant in one segment and not in another does not show that the segments
    differ from each other.

    Parameters
    ----------
    logs
        One log whose cases carry their arm, or one log per arm, as in :func:`ab_test`.
    segment
        Case attribute whose values define the segments. It must have been known before the
        treatment.
    min_cases
        Segments in which an arm has fewer cases are listed in ``result.skipped``.
    by, control, metrics, alpha, method, n_resamples, correction, seed
        See :func:`ab_test`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia.experiment import reach, segment_test
    >>> log = ia.EventLog.from_traces(
    ...     ["vp", "v", "vp", "vp"] * 50,
    ...     case_attributes={
    ...         "arm": ["A", "A", "B", "B"] * 50,
    ...         "device": ["phone", "phone", "phone", "phone"] * 25 + ["web"] * 100,
    ...     },
    ... )
    >>> segment_test(log, segment="device", metrics=reach("p"))
    ABResult(A (n=100) vs B (n=100) · 2 of 2 significant · exploratory)
    """
    options = _options(alpha, method, n_resamples, seed)
    names, parts = split_arms(logs, by, control)
    chosen = as_metrics(metrics, parts)
    parts = [
        p.lift_to_case(segment) if segment not in p.case_columns and segment in p else p
        for p in parts
    ]
    for part in parts:
        part.case_attr(segment)  # raises if there is no such attribute
    warn_unknown(chosen, _whole(logs, parts), "segment_test()")
    pieces = [part.split_by(segment) for part in parts]
    values = {value for found in pieces for value in found}
    order = sorted(values, key=lambda v: (v is None, type(v).__name__, v if v is not None else 0))
    rows: list[Comparison] = []
    skipped = []
    for value in order:
        label = "(missing)" if value is None else str(value)
        sub = [p.get(value) for p in pieces]
        present = [s for s in sub if s is not None and s.n_cases >= min_cases]
        if len(present) < len(names):
            skipped.append(label)
            continue
        inner = replace(options, seed=int(rng_for(options.seed, "segment", label).integers(2**62)))
        for m in chosen:
            rows += [replace(c, segment=label) for c in _run_metric((names, present, inner), m)]
    return ABResult(
        _corrected(rows, alpha, correction),
        tuple((name, part.n_cases) for name, part in zip(names, parts, strict=True)),
        alpha,
        correction,
        None,
        options.seed,
        exploratory=True,
        skipped=tuple(skipped),
    )
