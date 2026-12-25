"""Probability distributions as small immutable value objects.

Every distribution of durations works in **float seconds** and offers

* ``mean()`` and ``std()``,
* ``quantile(u)``: the inverse distribution function, vectorized, and
* ``sample(rng, size)``: random draws (``quantile`` of uniform numbers).

The simulator samples through ``quantile`` with keyed uniform numbers, which is what makes
scenarios comparable (see :mod:`intarsia.simulate._keys`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from intarsia.core.errors import OptionError, ParseError, PieceError
from intarsia.core.rng import Seed, as_rng
from intarsia.core.time import DurationLike, humanize_duration, parse_duration

__all__ = [
    "Categorical",
    "Constant",
    "Distribution",
    "Empirical",
    "Exponential",
    "Gamma",
    "LogNormal",
    "Mixture",
    "Normal",
    "Shifted",
    "Uniform",
    "as_distribution",
    "bernoulli",
    "categorical",
    "constant",
    "empirical",
    "exponential",
    "gamma",
    "lognormal",
    "mixture",
    "normal",
    "parse_rate",
    "uniform",
]

Floats = NDArray[np.float64]
_TINY = 2.0**-54


# ---------------------------------------------------------------------- special functions


def _polynomial(coefficients: tuple[float, ...], x: Floats) -> Floats:
    out = np.full_like(x, coefficients[0])
    for c in coefficients[1:]:
        out = out * x + c
    return out


_A = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
      1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)  # fmt: skip
_B = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
      6.680131188771972e01, -1.328068155288572e01, 1.0)  # fmt: skip
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
      -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)  # fmt: skip
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
      3.754408661907416e00, 1.0)  # fmt: skip


def normal_quantile(u: ArrayLike, /) -> Floats:
    """Inverse of the standard normal distribution function (Acklam's rational
    approximation, relative error below 1.2e-9). ``u`` is clipped into ``(0, 1)``.
    """
    p = np.clip(np.asarray(u, dtype=np.float64), _TINY, 1.0 - 2.0**-53)
    out = np.empty_like(p)
    low = p < 0.02425
    high = p > 1.0 - 0.02425
    mid = ~(low | high)
    if mid.any():
        q = p[mid] - 0.5
        r = q * q
        out[mid] = _polynomial(_A, r) * q / _polynomial(_B, r)
    if low.any():
        q = np.sqrt(-2.0 * np.log(p[low]))
        out[low] = _polynomial(_C, q) / _polynomial(_D, q)
    if high.any():
        q = np.sqrt(-2.0 * np.log1p(-p[high]))
        out[high] = -_polynomial(_C, q) / _polynomial(_D, q)
    return out


def _normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _normal_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def gamma_p(shape: float, x: ArrayLike, /) -> Floats:
    """Regularized lower incomplete gamma function ``P(shape, x)`` for an array ``x``.

    Series expansion below ``shape + 1``, continued fraction (modified Lentz) above.
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    positive = x > 0
    series = positive & (x < shape + 1.0)
    fraction = positive & ~series
    log_gamma = math.lgamma(shape)
    if series.any():
        xs = x[series]
        term = np.full_like(xs, 1.0 / shape)
        total = term.copy()
        n = shape
        for _ in range(2000):
            n += 1.0
            term = term * xs / n
            total += term
            if float(np.max(term / total)) < 1e-16:
                break
        out[series] = total * np.exp(-xs + shape * np.log(xs) - log_gamma)
    if fraction.any():
        xf = x[fraction]
        tiny = 1e-300
        b = xf + 1.0 - shape
        c = np.full_like(xf, 1.0 / tiny)
        d = 1.0 / b
        h = d.copy()
        for i in range(1, 2000):
            an = -i * (i - shape)
            b = b + 2.0
            d = an * d + b
            d[np.abs(d) < tiny] = tiny
            c = b + an / c
            c[np.abs(c) < tiny] = tiny
            d = 1.0 / d
            delta = d * c
            h *= delta
            if float(np.max(np.abs(delta - 1.0))) < 1e-15:
                break
        out[fraction] = 1.0 - np.exp(-xf + shape * np.log(xf) - log_gamma) * h
    return out


def gamma_quantile(shape: float, u: ArrayLike, /) -> Floats:
    """Inverse of :func:`gamma_p` in ``x`` (unit scale): Halley iterations from a
    Wilson-Hilferty starting point.
    """
    p = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0 - 2.0**-53)
    a1 = shape - 1.0
    log_gamma = math.lgamma(shape)
    if shape > 1.0:
        z = normal_quantile(p)
        x = shape * (1.0 - 1.0 / (9.0 * shape) + z / (3.0 * math.sqrt(shape))) ** 3
        x = np.maximum(x, 1e-3)
    else:
        t = 1.0 - shape * (0.253 + shape * 0.12)
        with np.errstate(divide="ignore"):
            x = np.where(
                p < t,
                (p / t) ** (1.0 / shape),
                1.0 - np.log(np.maximum(1.0 - (p - t) / (1.0 - t), 1e-300)),
            )
        x = np.maximum(x, 1e-300)
    live = p > 0
    for _ in range(40):
        if not live.any():
            break
        xl = x[live]
        err = gamma_p(shape, xl) - p[live]
        density = np.exp(-xl + a1 * np.log(xl) - log_gamma)
        density = np.maximum(density, 1e-300)
        step = err / density
        step = step / (1.0 - 0.5 * np.minimum(1.0, step * (a1 / xl - 1.0)))
        new = xl - step
        new = np.where(new <= 0, 0.5 * xl, new)
        x[live] = new
        done = np.abs(new - xl) <= 1e-12 * np.maximum(new, 1e-300)
        index = np.flatnonzero(live)
        live[index[done]] = False
    x[p <= 0] = 0.0
    out: Floats = x
    return out


# ---------------------------------------------------------------------- helpers


def _seconds(value: DurationLike, what: str, *, negative: bool = False) -> float:
    seconds = parse_duration(value)
    if not math.isfinite(seconds) or (seconds < 0 and not negative):
        raise OptionError(f"{what} must be a finite, non-negative duration, got {value!r}")
    return seconds


def _show(seconds: float) -> str:
    return repr(humanize_duration(seconds))


def parse_rate(value: float | str, /) -> float:
    """Convert a rate to events per second.

    Parameters
    ----------
    value
        A number (already per second) or a string ``"<count>/<duration>"`` such as
        ``"200/day"``, ``"3/h"``, ``"1/15min"`` or ``"0.5/s"``.

    Raises
    ------
    ParseError
        If a string cannot be understood.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.parse_rate("3600/h"), sim.parse_rate("1/2s"), sim.parse_rate(4)
    (1.0, 0.5, 4.0)
    """
    if isinstance(value, bool):
        raise PieceError("a rate cannot be a bool")
    if isinstance(value, int | float | np.integer | np.floating):
        rate = float(value)
    elif isinstance(value, str):
        count, found, per = value.partition("/")
        per = per.strip()
        if not found:
            count, found, per = value.partition(" per ")
        try:
            if not found or not per:
                raise ValueError
            unit = per if (per[0].isdigit() or per[0] == ".") else "1" + per
            rate = float(count) / parse_duration(unit)
        except (ValueError, ParseError, ZeroDivisionError):
            raise ParseError(
                f"cannot parse rate {value!r}: expected '<count>/<duration>' such as "
                "'200/day', '3/h' or '1/15min', or a number per second"
            ) from None
    else:
        raise PieceError(f"cannot interpret {type(value).__name__} as a rate")
    if not math.isfinite(rate) or rate <= 0:
        raise OptionError(f"a rate must be positive and finite, got {value!r}")
    return rate


# ---------------------------------------------------------------------- distributions


class Distribution:
    """Base class of the duration distributions; values are float seconds.

    Subclasses implement :meth:`mean`, :meth:`std` and :meth:`quantile`. All of them are
    immutable, comparable with ``==`` and picklable.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> service = sim.lognormal(median="2min", sigma=0.6)
    >>> service
    lognormal(median='2m', sigma=0.6)
    >>> round(service.mean(), 1), service.sample(1, 3).round(1)
    (143.7, array([122.2, 322.8,  63.5]))
    >>> service.scaled(0.5).mean() == service.mean() / 2
    True
    """

    __slots__ = ()

    def mean(self) -> float:
        """Expected value in seconds."""
        raise NotImplementedError

    def std(self) -> float:
        """Standard deviation in seconds."""
        raise NotImplementedError

    def quantile(self, u: ArrayLike, /) -> Floats:
        """Inverse distribution function: the value below which a share ``u`` falls.

        ``u`` is an array of numbers in ``[0, 1)``; the result has the same shape.
        """
        raise NotImplementedError

    def sample(self, rng: Seed = None, size: int | None = None) -> Any:
        """Draw random values.

        Parameters
        ----------
        rng
            A seed or a ``numpy.random.Generator`` (anything ``ia.as_rng`` accepts).
        size
            Number of values; ``None`` returns one ``float``.

        Returns
        -------
        float or numpy.ndarray
            Seconds.
        """
        generator = as_rng(rng)
        if size is None:
            return float(self.quantile(generator.random(1))[0])
        return self.quantile(generator.random(size))

    def scaled(self, factor: float, /) -> Distribution:
        """Return the distribution of ``factor * X`` (``factor >= 0``)."""
        raise NotImplementedError

    def shifted(self, offset: DurationLike, /) -> Distribution:
        """Return the distribution of ``X + offset``."""
        seconds = _seconds(offset, "offset", negative=True)
        return self if seconds == 0 else Shifted(self, seconds)

    @staticmethod
    def _factor(factor: float) -> float:
        value = float(factor)
        if not math.isfinite(value) or value < 0:
            raise OptionError(f"a scale factor must be finite and non-negative, got {factor!r}")
        return value


@dataclass(frozen=True, slots=True, repr=False)
class Constant(Distribution):
    """Always the same value. Build with :func:`constant`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> sim.constant("5min")
    constant('5m')
    >>> sim.constant("5min").mean()
    300.0
    """

    value: float

    def mean(self) -> float:
        return self.value

    def std(self) -> float:
        return 0.0

    def quantile(self, u: ArrayLike, /) -> Floats:
        return np.full(np.shape(u), self.value, dtype=np.float64)

    def scaled(self, factor: float, /) -> Distribution:
        return Constant(self.value * self._factor(factor))

    def __repr__(self) -> str:
        return f"constant({_show(self.value)})"


@dataclass(frozen=True, slots=True, repr=False)
class Uniform(Distribution):
    """Uniform between ``low`` and ``high``. Build with :func:`uniform`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> d = sim.uniform("1min", "3min")
    >>> d
    uniform('1m', '3m')
    >>> d.mean(), float(d.quantile(0.25))
    (120.0, 90.0)
    """

    low: float
    high: float

    def mean(self) -> float:
        return 0.5 * (self.low + self.high)

    def std(self) -> float:
        return (self.high - self.low) / math.sqrt(12.0)

    def quantile(self, u: ArrayLike, /) -> Floats:
        out: Floats = self.low + (self.high - self.low) * np.asarray(u, dtype=np.float64)
        return out

    def scaled(self, factor: float, /) -> Distribution:
        f = self._factor(factor)
        return Uniform(self.low * f, self.high * f)

    def __repr__(self) -> str:
        return f"uniform({_show(self.low)}, {_show(self.high)})"


@dataclass(frozen=True, slots=True, repr=False)
class Exponential(Distribution):
    """Exponential with the given mean. Build with :func:`exponential`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> d = sim.exponential("10min")
    >>> d
    exponential(mean='10m')
    >>> d.mean(), d.scaled(0.5).mean()
    (600.0, 300.0)
    """

    scale: float

    def mean(self) -> float:
        return self.scale

    def std(self) -> float:
        return self.scale

    def quantile(self, u: ArrayLike, /) -> Floats:
        out: Floats = -self.scale * np.log1p(-np.asarray(u, dtype=np.float64))
        return out

    def scaled(self, factor: float, /) -> Distribution:
        return Exponential(self.scale * self._factor(factor))

    def __repr__(self) -> str:
        return f"exponential(mean={_show(self.scale)})"


@dataclass(frozen=True, slots=True, repr=False)
class Normal(Distribution):
    """Normal distribution truncated at zero (no negative durations).

    ``loc`` and ``scale`` are the mean and standard deviation *before* truncation;
    :meth:`mean` and :meth:`std` describe the truncated distribution. Build with
    :func:`normal`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> d = sim.normal("10min", "2min")
    >>> d
    normal(mean='10m', std='2m')
    >>> round(d.mean()), round(float(d.quantile(0.5)))
    (600, 600)
    """

    loc: float
    scale: float

    def _cut(self) -> tuple[float, float, float]:
        alpha = -self.loc / self.scale
        return alpha, _normal_cdf(alpha), _normal_pdf(alpha)

    def mean(self) -> float:
        if self.scale == 0:
            return max(self.loc, 0.0)
        _, below, density = self._cut()
        return self.loc + self.scale * density / (1.0 - below)

    def std(self) -> float:
        if self.scale == 0:
            return 0.0
        alpha, below, density = self._cut()
        hazard = density / (1.0 - below)
        return self.scale * math.sqrt(max(1.0 + alpha * hazard - hazard * hazard, 0.0))

    def quantile(self, u: ArrayLike, /) -> Floats:
        u = np.asarray(u, dtype=np.float64)
        if self.scale == 0:
            return np.full(u.shape, max(self.loc, 0.0))
        _, below, _ = self._cut()
        values = self.loc + self.scale * normal_quantile(below + u * (1.0 - below))
        out: Floats = np.maximum(values, 0.0)
        return out

    def scaled(self, factor: float, /) -> Distribution:
        f = self._factor(factor)
        return Constant(0.0) if f == 0 else Normal(self.loc * f, self.scale * f)

    def __repr__(self) -> str:
        return f"normal(mean={_show(self.loc)}, std={_show(self.scale)})"


@dataclass(frozen=True, slots=True, repr=False)
class LogNormal(Distribution):
    """Log-normal: ``exp`` of a normal with mean ``mu`` and standard deviation ``sigma``.

    Build with :func:`lognormal`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> d = sim.lognormal("10min", 0.5)
    >>> d
    lognormal(median='10m', sigma=0.5)
    >>> round(float(d.quantile(0.5)), 6), ia.humanize_duration(d.mean())
    (600.0, '11m 20s')
    """

    mu: float
    sigma: float

    def mean(self) -> float:
        return math.exp(self.mu + 0.5 * self.sigma**2)

    def std(self) -> float:
        return self.mean() * math.sqrt(math.expm1(self.sigma**2))

    def quantile(self, u: ArrayLike, /) -> Floats:
        out: Floats = np.exp(self.mu + self.sigma * normal_quantile(u))
        return out

    def scaled(self, factor: float, /) -> Distribution:
        f = self._factor(factor)
        return Constant(0.0) if f == 0 else LogNormal(self.mu + math.log(f), self.sigma)

    def __repr__(self) -> str:
        return f"lognormal(median={_show(math.exp(self.mu))}, sigma={self.sigma:g})"


@dataclass(frozen=True, slots=True, repr=False)
class Gamma(Distribution):
    """Gamma with ``shape`` and ``scale`` (mean ``shape * scale``). Build with :func:`gamma`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> d = sim.gamma(2.0, "5min")
    >>> d
    gamma(shape=2, scale='5m')
    >>> d.mean()
    600.0
    """

    shape: float
    scale: float

    def mean(self) -> float:
        return self.shape * self.scale

    def std(self) -> float:
        return math.sqrt(self.shape) * self.scale

    def quantile(self, u: ArrayLike, /) -> Floats:
        u = np.asarray(u, dtype=np.float64)
        out: Floats = self.scale * gamma_quantile(self.shape, u.ravel()).reshape(u.shape)
        return out

    def sample(self, rng: Seed = None, size: int | None = None) -> Any:
        generator = as_rng(rng)  # the direct sampler is much faster than the quantile
        if size is None:
            return float(generator.gamma(self.shape, self.scale))
        return generator.gamma(self.shape, self.scale, size)

    def scaled(self, factor: float, /) -> Distribution:
        f = self._factor(factor)
        return Constant(0.0) if f == 0 else Gamma(self.shape, self.scale * f)

    def __repr__(self) -> str:
        return f"gamma(shape={self.shape:g}, scale={_show(self.scale)})"


class Empirical(Distribution):
    """Resampling from observed values. Build with :func:`empirical`.

    ``quantile(u)`` returns the observed value of rank ``floor(u * n)``, so samples are
    always values that were observed; with ``smooth=True`` it interpolates linearly
    between neighbouring observations.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> d = sim.empirical([60, 120, 180])
    >>> d
    empirical(3 values, median='2m')
    >>> [float(d.quantile(u)) for u in (0.0, 0.5, 0.99)]
    [60.0, 120.0, 180.0]
    """

    __slots__ = ("_values", "smooth")

    def __init__(self, values: ArrayLike | Iterable[float], /, *, smooth: bool = False) -> None:
        given: Any = values
        raw = given if hasattr(given, "__len__") else list(given)
        data = np.sort(np.asarray(raw, dtype=np.float64).ravel())
        if data.size == 0:
            raise OptionError("an empirical distribution needs at least one value")
        if not np.isfinite(data).all():
            raise OptionError("an empirical distribution cannot hold nan or infinite values")
        data.flags.writeable = False
        self._values = data
        self.smooth = bool(smooth)

    @property
    def values(self) -> Floats:
        """The observed values, sorted (read-only)."""
        return self._values

    def mean(self) -> float:
        return float(self._values.mean())

    def std(self) -> float:
        return float(self._values.std())

    def quantile(self, u: ArrayLike, /) -> Floats:
        u = np.asarray(u, dtype=np.float64)
        n = self._values.shape[0]
        if self.smooth and n > 1:
            out: Floats = np.interp(u * (n - 1), np.arange(n), self._values)
            return out
        picked: Floats = self._values[np.minimum((u * n).astype(np.int64), n - 1)]
        return picked

    def scaled(self, factor: float, /) -> Distribution:
        return Empirical(self._values * self._factor(factor), smooth=self.smooth)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Empirical):
            return NotImplemented
        return self.smooth == other.smooth and np.array_equal(self._values, other._values)

    def __hash__(self) -> int:
        return hash((self._values.tobytes(), self.smooth))

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild_empirical, (np.array(self._values), self.smooth))

    def __repr__(self) -> str:
        n = self._values.shape[0]
        middle = _show(float(np.median(self._values)))
        return f"empirical({n} values, median={middle}{', smooth=True' if self.smooth else ''})"


def _rebuild_empirical(values: Floats, smooth: bool) -> Empirical:
    return Empirical(values, smooth=smooth)


@dataclass(frozen=True, slots=True, repr=False)
class Mixture(Distribution):
    """A weighted mixture of distributions. Build with :func:`mixture`.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> d = sim.mixture((0.9, "1min"), (0.1, sim.exponential("1h")))
    >>> d
    mixture((0.9, constant('1m')), (0.1, exponential(mean='1h')))
    >>> d.mean()
    414.0
    """

    components: tuple[Distribution, ...]
    weights: tuple[float, ...]

    def mean(self) -> float:
        return math.fsum(w * c.mean() for c, w in zip(self.components, self.weights, strict=True))

    def std(self) -> float:
        second = math.fsum(
            w * (c.std() ** 2 + c.mean() ** 2)
            for c, w in zip(self.components, self.weights, strict=True)
        )
        return math.sqrt(max(second - self.mean() ** 2, 0.0))

    def quantile(self, u: ArrayLike, /) -> Floats:
        # Not the quantile function of the mixture, but an equally valid transform of a
        # uniform number: its leading part picks the component, the rest is rescaled.
        u = np.asarray(u, dtype=np.float64)
        edges = np.concatenate(([0.0], np.cumsum(self.weights)))
        pick = np.minimum(np.searchsorted(edges, u, side="right") - 1, len(self.weights) - 1)
        out = np.empty(u.shape, dtype=np.float64)
        for k, component in enumerate(self.components):
            mask = pick == k
            if mask.any():
                inner = (u[mask] - edges[k]) / self.weights[k]
                out[mask] = component.quantile(np.clip(inner, 0.0, 1.0 - 2.0**-53))
        return out

    def scaled(self, factor: float, /) -> Distribution:
        return Mixture(tuple(c.scaled(factor) for c in self.components), self.weights)

    def __repr__(self) -> str:
        parts = ", ".join(
            f"({w:g}, {c!r})" for c, w in zip(self.components, self.weights, strict=True)
        )
        return f"mixture({parts})"


@dataclass(frozen=True, slots=True, repr=False)
class Shifted(Distribution):
    """A distribution moved by a constant offset. Build with ``dist.shifted(offset)``.

    Examples
    --------
    >>> import intarsia as ia
    >>> from intarsia import simulate as sim
    >>> d = sim.exponential("10min").shifted("1min")
    >>> d
    exponential(mean='10m').shifted('1m')
    >>> d.mean()
    660.0
    """

    base: Distribution
    offset: float

    def mean(self) -> float:
        return self.base.mean() + self.offset

    def std(self) -> float:
        return self.base.std()

    def quantile(self, u: ArrayLike, /) -> Floats:
        out: Floats = self.base.quantile(u) + self.offset
        return out

    def scaled(self, factor: float, /) -> Distribution:
        f = self._factor(factor)
        return Shifted(self.base.scaled(f), self.offset * f)

    def shifted(self, offset: DurationLike, /) -> Distribution:
        return self.base.shifted(self.offset + _seconds(offset, "offset", negative=True))

    def __repr__(self) -> str:
        return f"{self.base!r}.shifted({_show(self.offset)})"


@dataclass(frozen=True, slots=True, repr=False)
class Categorical:
    """A distribution over arbitrary values (labels, numbers, booleans).

    Used for case attributes. Build with :func:`categorical` or :func:`bernoulli`.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> device = sim.categorical({"mobile": 0.7, "desktop": 0.3})
    >>> device
    categorical({'mobile': 0.7, 'desktop': 0.3})
    >>> device.sample(0, 4)
    array(['mobile', 'mobile', 'mobile', 'mobile'], dtype='<U7')
    """

    values: tuple[Any, ...]
    probabilities: tuple[float, ...]

    def mean(self) -> float:
        """Expected value; only defined when the values are numbers."""
        try:
            return float(math.fsum(float(v) * p for v, p in zip(self.values, self.probabilities,
                                                             strict=True)))  # fmt: skip
        except (TypeError, ValueError):
            raise PieceError("a categorical distribution over labels has no mean") from None

    def quantile(self, u: ArrayLike, /) -> NDArray[Any]:
        """Map uniform numbers to values, in the order the values were given."""
        edges = np.cumsum(self.probabilities)
        pick = np.minimum(np.searchsorted(edges, np.asarray(u), side="right"), len(edges) - 1)
        return _value_array(self.values)[pick]

    def sample(self, rng: Seed = None, size: int | None = None) -> Any:
        """Draw random values (one value if ``size`` is ``None``, else an array)."""
        generator = as_rng(rng)
        if size is None:
            return self.quantile(generator.random(1))[0].item()
        return self.quantile(generator.random(size))

    def __repr__(self) -> str:
        table = dict(zip(self.values, (round(p, 6) for p in self.probabilities), strict=True))
        return f"categorical({table!r})"


def _value_array(values: Sequence[Any]) -> NDArray[Any]:
    kinds = set(map(type, values))
    if kinds == {str} or kinds == {bool} or kinds <= {int, float}:
        return np.asarray(values)
    return np.fromiter(values, dtype=object, count=len(values))


# ---------------------------------------------------------------------- factories


def constant(value: DurationLike, /) -> Constant:
    """A fixed duration.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.constant("90s"), sim.constant("90s").mean()
    (constant('1m 30s'), 90.0)
    """
    return Constant(_seconds(value, "a constant duration"))


def uniform(low: DurationLike, high: DurationLike, /) -> Uniform:
    """A duration uniformly distributed between ``low`` and ``high``.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.uniform("1min", "3min").mean()
    120.0
    """
    lo, hi = _seconds(low, "low"), _seconds(high, "high")
    if hi < lo:
        raise OptionError(f"uniform needs low <= high, got {low!r} and {high!r}")
    return Uniform(lo, hi)


def exponential(
    mean: DurationLike | None = None, /, *, rate: float | str | None = None
) -> Exponential:
    """An exponentially distributed duration, given its mean or its rate.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.exponential("5min") == sim.exponential(rate="12/h")
    True
    """
    if (mean is None) == (rate is None):
        raise OptionError("give exactly one of mean or rate")
    scale = _seconds(mean, "mean") if mean is not None else 1.0 / parse_rate(rate)  # type: ignore[arg-type]
    return Exponential(scale)


def normal(mean: DurationLike, std: DurationLike, /) -> Normal:
    """A normally distributed duration, truncated at zero.

    ``mean`` and ``std`` describe the normal curve before truncation; when a noticeable
    part of it lies below zero, the mean of the result is larger (see ``.mean()``).

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> round(sim.normal("10min", "2min").mean(), 3), round(sim.normal(0, 60).mean(), 3)
    (600.0, 47.873)
    """
    return Normal(_seconds(mean, "mean", negative=True), _seconds(std, "std"))


def lognormal(
    median: DurationLike | None = None,
    sigma: float | None = None,
    *,
    mean: DurationLike | None = None,
    std: DurationLike | None = None,
) -> LogNormal:
    """A log-normally distributed duration: right-skewed, as most service times are.

    Parameters
    ----------
    median, sigma
        The median and the shape: ``sigma`` is the standard deviation of the logarithm
        (0.25 is narrow, 0.5 moderate, 1.0 heavy-tailed).
    mean, std
        Alternatively, the mean and the standard deviation of the duration itself; or
        ``mean`` together with ``sigma``.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.lognormal("2min", 0.6)
    lognormal(median='2m', sigma=0.6)
    >>> d = sim.lognormal(mean="10min", std="5min")
    >>> round(d.mean(), 6), round(d.std(), 6)
    (600.0, 300.0)
    """
    if median is not None and sigma is not None and mean is None and std is None:
        middle = _seconds(median, "median")
        if middle <= 0 or sigma < 0:
            raise OptionError("lognormal needs median > 0 and sigma >= 0")
        return LogNormal(math.log(middle), float(sigma))
    if mean is not None and median is None and (sigma is None) != (std is None):
        m = _seconds(mean, "mean")
        if m <= 0:
            raise OptionError("lognormal needs mean > 0")
        if sigma is None:
            sigma = math.sqrt(math.log1p((_seconds(std, "std") / m) ** 2))  # type: ignore[arg-type]
        if sigma < 0:
            raise OptionError("lognormal needs sigma >= 0")
        return LogNormal(math.log(m) - 0.5 * sigma**2, float(sigma))
    raise OptionError(
        "lognormal takes (median, sigma), or mean= with std=, or mean= with sigma: for example "
        "lognormal('2min', 0.6) or lognormal(mean='10min', std='5min')"
    )


def gamma(
    shape: float | None = None,
    scale: DurationLike | None = None,
    *,
    mean: DurationLike | None = None,
    std: DurationLike | None = None,
) -> Gamma:
    """A gamma distributed duration.

    Parameters
    ----------
    shape, scale
        Shape ``k`` and scale; the mean is ``k * scale``. ``shape=1`` is the exponential,
        an integer ``k`` the sum of ``k`` exponential phases (Erlang).
    mean, std
        Alternatively the mean with the standard deviation, or ``shape`` with ``mean=``.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.gamma(4, "30s").mean(), sim.gamma(mean="2min", std="1min")
    (120.0, gamma(shape=4, scale='30s'))
    """
    if shape is not None and scale is not None and mean is None and std is None:
        k, theta = float(shape), _seconds(scale, "scale")
    elif mean is not None and std is not None and shape is None and scale is None:
        m, s = _seconds(mean, "mean"), _seconds(std, "std")
        if m <= 0 or s <= 0:
            raise OptionError("gamma needs mean > 0 and std > 0")
        k, theta = (m / s) ** 2, s * s / m
    elif mean is not None and shape is not None and scale is None and std is None:
        k = float(shape)
        theta = _seconds(mean, "mean") / k if k > 0 else 0.0
    else:
        raise OptionError(
            "gamma takes (shape, scale), or mean= with std=, or shape with mean=: for example "
            "gamma(4, '30s') or gamma(mean='2min', std='1min')"
        )
    if not (math.isfinite(k) and k > 0 and theta > 0):
        raise OptionError(f"gamma needs shape > 0 and scale > 0, got shape={k!r}, scale={theta!r}")
    return Gamma(k, theta)


def empirical(values: ArrayLike | Iterable[DurationLike], /, *, smooth: bool = False) -> Empirical:
    """A distribution that resamples observed durations.

    Parameters
    ----------
    values
        The observations: numbers (seconds) or duration strings.
    smooth
        Interpolate between neighbouring observations instead of repeating them.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> d = sim.empirical(["1min", "2min", "6min"])
    >>> d, d.mean(), d.quantile([0.0, 0.5, 0.99])
    (empirical(3 values, median='2m'), 180.0, array([ 60., 120., 360.]))
    """
    if isinstance(values, np.ndarray):
        return Empirical(values, smooth=smooth)
    items: Any = values
    return Empirical([parse_duration(v) for v in items], smooth=smooth)


def as_distribution(value: Distribution | DurationLike, /) -> Distribution:
    """Return ``value`` as a distribution; a plain duration becomes a constant."""
    if isinstance(value, Distribution):
        return value
    if isinstance(value, Categorical):
        raise PieceError("a categorical distribution cannot be used as a duration")
    return constant(value)


def mixture(
    *parts: tuple[float, Distribution | DurationLike] | Distribution,
    weights: Sequence[float] | None = None,
) -> Mixture:
    """A mixture: each draw comes from one of several distributions.

    Parameters
    ----------
    *parts
        Either ``(weight, distribution)`` pairs, or distributions together with
        ``weights=``. Weights are normalized.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> quick_or_stuck = sim.mixture((0.9, sim.exponential("2min")), (0.1, sim.constant("1h")))
    >>> quick_or_stuck.mean()
    468.0
    """
    if weights is None:
        if not parts or any(not (isinstance(p, tuple) and len(p) == 2) for p in parts):
            raise OptionError(
                "mixture takes (weight, distribution) pairs, or distributions with weights=[...]"
            )
        raw = [float(p[0]) for p in parts]  # type: ignore[index]
        items = [as_distribution(p[1]) for p in parts]  # type: ignore[index]
    else:
        raw = [float(w) for w in weights]
        items = [as_distribution(p) for p in parts]  # type: ignore[arg-type]
        if len(raw) != len(items):
            raise OptionError(f"got {len(items)} distributions and {len(raw)} weights")
    return Mixture(tuple(items), _normalized(raw, "mixture weights"))


def _normalized(weights: Sequence[float], what: str) -> tuple[float, ...]:
    total = float(math.fsum(weights))
    if not weights or any(not math.isfinite(w) or w < 0 for w in weights) or total <= 0:
        raise OptionError(f"{what} must be non-negative numbers with a positive sum")
    return tuple(w / total for w in weights)


def categorical(
    values: Mapping[Any, float] | Sequence[Any], /, weights: Sequence[float] | None = None
) -> Categorical:
    """A distribution over labels or other values, for case attributes.

    Parameters
    ----------
    values
        ``{value: weight}``, or a sequence of values (equally likely unless ``weights``
        is given). Weights are normalized.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.categorical(["web", "phone", "email"]).probabilities
    (0.3333333333333333, 0.3333333333333333, 0.3333333333333333)
    """
    if isinstance(values, Mapping):
        if weights is not None:
            raise OptionError("give weights either in the mapping or as weights=, not both")
        items, raw = list(values), [float(w) for w in values.values()]
    else:
        if isinstance(values, str) or not isinstance(values, Iterable):
            raise PieceError(
                "categorical expects a mapping of values to weights such as {'web': 0.7, "
                "'phone': 0.3} or a sequence of values such as ['web', 'phone'], got "
                f"{type(values).__name__} {values!r}"
            )
        items = list(values)
        raw = [1.0] * len(items) if weights is None else [float(w) for w in weights]
        if len(raw) != len(items):
            raise OptionError(f"got {len(items)} values and {len(raw)} weights")
    if len(set(items)) != len(items):
        raise OptionError("the values of a categorical distribution must be distinct")
    return Categorical(tuple(items), _normalized(raw, "categorical weights"))


def bernoulli(p: float, /) -> Categorical:
    """A boolean attribute that is ``True`` with probability ``p``.

    Examples
    --------
    >>> from intarsia import simulate as sim
    >>> sim.bernoulli(0.2)
    categorical({True: 0.2, False: 0.8})
    """
    if not 0.0 <= p <= 1.0:
        raise OptionError(f"a probability must lie in [0, 1], got {p!r}")
    return Categorical((True, False), (float(p), 1.0 - float(p)))
