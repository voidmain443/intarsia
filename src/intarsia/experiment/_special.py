"""Distribution functions the statistics toolkit needs, on top of ``math`` (internal).

Tail probabilities are computed directly, never as ``1 - cdf``, so tiny p-values keep
their relative precision.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

_EPS = 1e-16
_TINY = 1e-300
_NORMAL = NormalDist()


def norm_cdf(z: float) -> float:
    """Standard normal distribution function."""
    return 0.5 * math.erfc(-z / math.sqrt(2))


def norm_sf(z: float) -> float:
    """Standard normal upper tail."""
    return 0.5 * math.erfc(z / math.sqrt(2))


def norm_ppf(p: float) -> float:
    """Standard normal quantile, with the limits ``-inf`` and ``inf``."""
    if p <= 0:
        return -math.inf
    if p >= 1:
        return math.inf
    return _NORMAL.inv_cdf(p)


def norm_cdf_array(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Elementwise :func:`norm_cdf`."""
    flat = np.fromiter((norm_cdf(v) for v in z.ravel().tolist()), np.float64, z.size)
    return flat.reshape(z.shape)


def gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma function ``Q(a, x)``.

    The power series of ``P`` below ``a + 1`` and Lentz's continued fraction above, the
    regions in which each converges quickly.
    """
    if x <= 0:
        return 1.0
    if math.isinf(x):
        return 0.0
    front = math.exp(a * math.log(x) - x - math.lgamma(a))
    if x < a + 1:
        term = total = 1 / a
        k = a
        while abs(term) > abs(total) * _EPS:
            k += 1
            term *= x / k
            total += term
        return max(0.0, 1 - front * total)
    b = x + 1 - a
    c = 1 / _TINY
    d = 1 / b
    h = d
    for i in range(1, 100_000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / (d if abs(d) > _TINY else _TINY)
        c = b + an / c
        c = c if abs(c) > _TINY else _TINY
        step = c * d
        h *= step
        if abs(step - 1) < 1e-15:
            break
    return min(1.0, front * h)


def chi2_sf(x: float, df: float) -> float:
    """Upper tail of the chi-square distribution."""
    return gamma_q(df / 2, x / 2)


def _log_beta(a: float, b: float) -> float:
    """``log B(a, b)``; for a large ``a`` and ``b = 1/2`` without cancellation."""
    if b == 0.5 and a > 100:
        ratio = 0.5 * math.log(a) - 1 / (8 * a) + 1 / (192 * a**3) - 1 / (640 * a**5)
        return math.lgamma(0.5) - ratio
    if a == 0.5 and b > 100:
        return _log_beta(b, a)
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def beta_i(a: float, b: float, x: float, y: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)``; pass ``y = 1 - x`` precisely."""
    if x <= 0:
        return 0.0
    if y <= 0:
        return 1.0
    if x > (a + 1) / (a + b + 2):
        return 1 - beta_i(b, a, y, x)
    log_x = math.log(x) if x < 0.5 else math.log1p(-y)
    log_y = math.log(y) if y < 0.5 else math.log1p(-x)
    front = math.exp(a * log_x + b * log_y - _log_beta(a, b)) / a
    c = 1.0
    d = 1 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > _TINY else _TINY)
    h = d
    for m in range(1, 100_000):
        for num in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1 + num * d
            d = 1 / (d if abs(d) > _TINY else _TINY)
            c = 1 + num / c
            c = c if abs(c) > _TINY else _TINY
            step = c * d
            h *= step
        if abs(step - 1) < 1e-15:
            break
    return front * h


def t_sf2(t: float, df: float) -> float:
    """Two-sided tail ``P(|T| >= |t|)`` of Student's t distribution."""
    if math.isinf(t):
        return 0.0
    if math.isinf(df):
        return 2 * norm_sf(abs(t))
    square = t * t
    total = df + square
    return beta_i(df / 2, 0.5, df / total, square / total)


def t_ppf2(alpha: float, df: float) -> float:
    """Critical value ``t`` with ``P(|T| >= t) = alpha``."""
    if math.isinf(df):
        return norm_ppf(1 - alpha / 2)
    low, high = 0.0, 2.0
    while t_sf2(high, df) > alpha:
        low, high = high, high * 4
    for _ in range(200):
        mid = (low + high) / 2
        if mid in (low, high):
            break
        if t_sf2(mid, df) > alpha:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def kolmogorov_sf(x: float) -> float:
    """Upper tail of the limiting Kolmogorov distribution."""
    if x <= 0:
        return 1.0
    if x < 1:  # the theta-function dual converges fast here
        total = sum(math.exp(-((2 * k - 1) ** 2) * math.pi**2 / (8 * x * x)) for k in range(1, 8))
        return max(0.0, 1 - math.sqrt(2 * math.pi) / x * total)
    return 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * x * x) for k in range(1, 12))


def log_comb(n: float, k: float) -> float:
    """``log C(n, k)``."""
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
