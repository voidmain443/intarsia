"""Scales: functions from data values to colors and widths."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from typing import Literal, Self

from intarsia.viz._color import mix, to_hex
from intarsia.viz._errors import RenderError
from intarsia.viz._theme import get_theme

__all__ = [
    "CategoricalScale",
    "DivergingScale",
    "SequentialScale",
    "Transform",
    "WidthScale",
    "format_number",
]

Transform = Literal["linear", "sqrt", "log"]


def _signed_sqrt(value: float) -> float:
    return math.copysign(math.sqrt(abs(value)), value)


_TRANSFORMS: dict[str, Callable[[float], float]] = {
    "linear": float,
    "sqrt": _signed_sqrt,
    "log": math.log,
}


def format_number(value: float, /) -> str:
    """Short label for a number: thousands separators below 10,000, then K, M, B.

    Examples
    --------
    >>> from intarsia.viz import format_number
    >>> [format_number(v) for v in (0.25, 7, 1234, 12_900, 4_200_000)]
    ['0.25', '7', '1,234', '12.9K', '4.2M']
    """
    size = abs(value)
    if not math.isfinite(value):
        return str(value)
    if size < 10_000:
        if float(value).is_integer():
            return f"{value:,.0f}"
        return f"{value:,.1f}" if size >= 1000 else f"{value:.3g}"
    for limit, unit in ((1e3, "K"), (1e6, "M"), (1e9, "B")):
        text = f"{value / limit:.3g}"
        if abs(float(text)) < 1000:
            return text + unit
    return f"{value:.3g}"


def _interpolate(colors: tuple[str, ...], position: float) -> str:
    scaled = min(1.0, max(0.0, position)) * (len(colors) - 1)
    index = min(int(scaled), len(colors) - 2)
    return mix(colors[index], colors[index + 1], scaled - index)


def _linear_ticks(lo: float, hi: float, count: int, integer: bool) -> list[float]:
    """Multiples of 1, 2 or 5 times a power of ten: the step whose count is closest."""
    exponent = math.floor(math.log10((hi - lo) / count))
    best: list[float] = []
    for step in (
        float(f"{f}e{e}") for e in range(exponent + 2, exponent - 2, -1) for f in (5, 2, 1)
    ):
        if integer and step < 1:
            break
        first, last = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
        digits = max(0, -math.floor(math.log10(step)))
        ticks = [round(i * step, digits) + 0.0 for i in range(first, last + 1)]
        if not best or abs(len(ticks) - count) < abs(len(best) - count):
            best = ticks
    return best


def _log_ticks(lo: float, hi: float, count: int) -> list[float]:
    decades = range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
    best: list[float] = []
    for factors in ((1,), (1, 3), (1, 2, 5)):
        ticks = [
            tick
            for e in decades
            for f in factors
            if lo * (1 - 1e-9) <= (tick := float(f"{f}e{e}")) <= hi * (1 + 1e-9)
        ]
        if len(ticks) > count and best:
            break
        best = ticks
        if len(ticks) >= count - 1:
            break
    stride = math.ceil(len(best) / count) if best else 1
    return best[::stride]


@dataclass(frozen=True)
class _Continuous:
    """A clamped mapping of an interval onto ``0..1``."""

    domain: tuple[float, float]
    transform: Transform = field(default="linear", kw_only=True)

    def __post_init__(self) -> None:
        try:
            lo, hi = (float(v) for v in self.domain)
        except (TypeError, ValueError):
            raise RenderError(f"domain must be a (low, high) pair, got {self.domain!r}.") from None
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise RenderError(f"domain needs finite numbers with low <= high, got {(lo, hi)}.")
        if self.transform not in _TRANSFORMS:
            raise RenderError(
                f"transform must be 'linear', 'sqrt' or 'log', got {self.transform!r}."
            )
        if self.transform == "log" and lo <= 0:
            raise RenderError(
                f"A log scale needs a domain above 0, got {(lo, hi)}. Use transform='sqrt' or "
                "start the domain at the smallest positive value."
            )
        object.__setattr__(self, "domain", (lo, hi))

    @staticmethod
    def _range(values: Iterable[float]) -> tuple[float, float]:
        finite = [v for v in (float(v) for v in values) if math.isfinite(v)]
        if not finite:
            raise RenderError("Cannot build a scale: there are no finite values.")
        return min(finite), max(finite)

    def _apply(self, value: float) -> float:
        lo, hi = self.domain
        return _TRANSFORMS[self.transform](min(hi, max(lo, value)))

    def position(self, value: float, /) -> float:
        """Where ``value`` falls in the domain, from 0 to 1 (clamped).

        A domain of a single value maps to 0.5.
        """
        lo, hi = (self._apply(v) for v in self.domain)
        return (self._apply(value) - lo) / (hi - lo) if hi > lo else 0.5

    def ticks(self, count: int = 5, *, integer: bool = False) -> list[float]:
        """About ``count`` round values inside the domain.

        Parameters
        ----------
        count
            How many ticks to aim for.
        integer
            Never place ticks between whole numbers (for counts).
        """
        lo, hi = self.domain
        if count < 1:
            raise RenderError(f"count must be at least 1, got {count!r}.")
        if lo == hi:
            return [lo]
        ticks: list[float] = []
        if self.transform == "log":
            ticks = _log_ticks(lo, hi, count)
            if integer:
                ticks = [t for t in ticks if t.is_integer()]
        if len(ticks) < 2:
            ticks = _linear_ticks(lo, hi, count, integer)
        return ticks or [lo, hi]


@dataclass(frozen=True)
class SequentialScale(_Continuous):
    """Magnitudes to colors: one hue, from quiet to strong.

    Parameters
    ----------
    domain
        ``(low, high)``; values outside are clamped.
    transform
        ``"linear"``, ``"sqrt"`` or ``"log"``. The last two spread out skewed values such
        as frequencies.
    colors
        Color stops from low to high. Defaults to the current theme's sequential palette.
    missing
        Color for NaN. Defaults to the theme's ``other``.

    Examples
    --------
    >>> from intarsia.viz import SequentialScale
    >>> scale = SequentialScale((0, 100), colors=("#ffffff", "#000000"))
    >>> scale(0), scale(250), scale.ticks(3)
    ('#ffffff', '#000000', [0.0, 50.0, 100.0])
    """

    colors: tuple[str, ...] = field(default=(), kw_only=True)
    missing: str = field(default="", kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        theme = get_theme()
        colors = tuple(self.colors) or self._default_colors()
        if len(colors) < 2:
            raise RenderError(f"A color scale needs at least 2 colors, got {colors!r}.")
        object.__setattr__(self, "colors", tuple(to_hex(c) for c in colors))
        object.__setattr__(self, "missing", to_hex(self.missing or theme.other))

    def _default_colors(self) -> tuple[str, ...]:
        return get_theme().sequential

    @classmethod
    def from_values(
        cls,
        values: Iterable[float],
        /,
        *,
        transform: Transform = "linear",
        colors: tuple[str, ...] = (),
        missing: str = "",
    ) -> Self:
        """A scale spanning the finite values in ``values``."""
        return cls(cls._range(values), transform=transform, colors=colors, missing=missing)

    def __call__(self, value: float, /) -> str:
        """The color of ``value`` as a hex string."""
        if math.isnan(value):
            return self.missing
        return _interpolate(self.colors, self.position(value))


@dataclass(frozen=True)
class DivergingScale(SequentialScale):
    """Deviations from a center to colors: two hues around a neutral middle.

    Both sides use the same yardstick, so equally large deviations look equally strong
    even when the domain is lopsided.

    Parameters
    ----------
    domain, transform, missing
        As for `SequentialScale`. ``"log"`` compares ratios: use it with a positive center
        such as 1.
    colors
        An odd number of stops works best. Defaults to the theme's diverging palette.
    center
        The value that gets the neutral color; must lie inside the domain.

    Examples
    --------
    >>> from intarsia.viz import DivergingScale
    >>> scale = DivergingScale((-1, 4), colors=("#0000ff", "#ffffff", "#ff0000"))
    >>> scale(0), scale(4)
    ('#ffffff', '#ff0000')
    """

    center: float = field(default=0.0, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        lo, hi = self.domain
        if not lo <= self.center <= hi:
            raise RenderError(f"center must lie inside the domain {(lo, hi)}, got {self.center!r}.")
        object.__setattr__(self, "center", float(self.center))

    def _default_colors(self) -> tuple[str, ...]:
        return get_theme().diverging

    def _shade(self, value: float) -> float:
        """Position on the palette, where 0.5 is the center."""
        middle = self._offset(self.center)
        reach = max(abs(self._offset(v) - middle) for v in self.domain)
        return 0.5 + (self._offset(value) - middle) / (2 * reach) if reach else 0.5

    def _offset(self, value: float) -> float:
        if self.transform == "sqrt":  # measured from the center, not from zero
            lo, hi = self.domain
            return _signed_sqrt(min(hi, max(lo, value)) - self.center)
        return self._apply(value)

    def position(self, value: float, /) -> float:
        """Where ``value`` falls in the domain, from 0 to 1 (clamped)."""
        lo, hi = (self._offset(v) for v in self.domain)
        return (self._offset(value) - lo) / (hi - lo) if hi > lo else 0.5

    def __call__(self, value: float, /) -> str:
        """The color of ``value`` as a hex string."""
        if math.isnan(value):
            return self.missing
        return _interpolate(self.colors, self._shade(value))


@dataclass(frozen=True)
class WidthScale(_Continuous):
    """Magnitudes to stroke widths.

    Parameters
    ----------
    domain, transform
        As for `SequentialScale`.
    widths
        Width at the low and at the high end. Defaults to the theme's ``edge_width_range``.

    Examples
    --------
    >>> from intarsia.viz import WidthScale
    >>> scale = WidthScale((0, 100), widths=(1, 5))
    >>> scale(50), scale(1000)
    (3.0, 5.0)
    """

    widths: tuple[float, float] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        thin, thick = self.widths or get_theme().edge_width_range
        if not 0 <= thin <= thick < math.inf:
            raise RenderError(
                f"widths must be (thin, thick) with 0 <= thin <= thick, got {self.widths!r}."
            )
        object.__setattr__(self, "widths", (float(thin), float(thick)))

    @classmethod
    def from_values(
        cls,
        values: Iterable[float],
        /,
        *,
        transform: Transform = "linear",
        widths: tuple[float, float] | None = None,
    ) -> Self:
        """A scale spanning the finite values in ``values``."""
        return cls(cls._range(values), transform=transform, widths=widths)

    def __call__(self, value: float, /) -> float:
        """The stroke width for ``value`` (the thin end for NaN)."""
        assert self.widths is not None
        thin, thick = self.widths
        return thin if math.isnan(value) else thin + (thick - thin) * self.position(value)


@dataclass(frozen=True)
class CategoricalScale:
    """Identities to colors, in the fixed order of the palette.

    Colors are never reused: categories beyond the palette, and values that were not
    listed, get the neutral ``other`` color. List the important categories first, and keep
    the list the same across related figures so that colors keep their meaning.

    Parameters
    ----------
    categories
        The distinct values, in the order in which they claim colors.
    colors
        The palette. Defaults to the current theme's categorical palette.
    other
        Color for everything else. Defaults to the theme's ``other``.

    Examples
    --------
    >>> from intarsia.viz import CategoricalScale
    >>> scale = CategoricalScale(["web", "phone"], colors=("#257de0", "#f47230"))
    >>> scale("phone"), scale("fax")
    ('#f47230', '#c2c2c2')
    """

    categories: tuple[Hashable, ...]
    colors: tuple[str, ...] = field(default=(), kw_only=True)
    other: str = field(default="", kw_only=True)

    def __post_init__(self) -> None:
        theme = get_theme()
        categories = tuple(dict.fromkeys(self.categories))
        object.__setattr__(self, "categories", categories)
        object.__setattr__(
            self, "colors", tuple(to_hex(c) for c in self.colors or theme.categorical)
        )
        object.__setattr__(self, "other", to_hex(self.other or theme.other))

    def __call__(self, value: Hashable, /) -> str:
        """The color of a category as a hex string."""
        for category, color in zip(self.categories, self.colors, strict=False):
            if category == value:
                return color
        return self.other
