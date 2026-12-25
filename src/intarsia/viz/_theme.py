"""Themes: the design tokens every diagram and chart is drawn with."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields
from typing import Any

from intarsia.core import OptionError, check_choice, import_optional
from intarsia.viz._color import normalize_paint, to_hex
from intarsia.viz._errors import RenderError
from intarsia.viz._scene import DEFAULT_FONT, Shadow

__all__ = [
    "Theme",
    "available_themes",
    "get_theme",
    "mpl_rcparams",
    "mpl_style",
    "set_theme",
    "theme",
]


@dataclass(frozen=True, kw_only=True)
class Theme:
    """An immutable set of design tokens. Customize one with `Theme.replace`.

    Parameters
    ----------
    name
        Label shown in the repr.
    background, surface
        Page color, and a slightly different color for panels and quiet fills.
    ink, muted
        Primary text, and secondary text such as counts, ticks and edge labels.
    grid
        Hairlines and legend tracks.
    accent
        The one color that asks for attention.
    node_fill, node_stroke
        Activity boxes that carry no metric.
    edge
        Arcs and arrows.
    start, end
        Markers for the start and the end of a process.
    silent
        Silent (tau) transitions.
    sequential
        Colors from low to high, for magnitudes. Low values recede toward the background.
    node_sequential
        A gentler version of ``sequential`` for fills behind labels: ``ink`` stays readable on
        every step.
    diverging
        Colors from low over a neutral middle to high, for deviations.
    categorical
        Colors for identities, in a fixed order that keeps neighbors distinguishable with
        color vision deficiency. Do not reorder or cycle them.
    other
        Color for categories beyond the palette and for missing values.
    font
        Font family names, tried in order.
    font_size, small_font_size, title_font_size
        Text sizes in pixels.
    radius
        Corner radius of boxes.
    node_stroke_width, edge_stroke_width
        Default stroke widths.
    edge_width_range
        Thinnest and thickest edge when thickness encodes a value.
    spacing
        Base unit for padding and gaps.
    shadow
        Shadow under nodes, or ``None``.

    Examples
    --------
    >>> from intarsia.viz import get_theme
    >>> get_theme().replace(accent="crimson").accent
    '#dc143c'
    """

    name: str
    background: str
    surface: str
    ink: str
    muted: str
    grid: str
    accent: str
    node_fill: str
    node_stroke: str
    edge: str
    start: str
    end: str
    silent: str
    sequential: tuple[str, ...]
    node_sequential: tuple[str, ...]
    diverging: tuple[str, ...]
    categorical: tuple[str, ...]
    other: str
    font: tuple[str, ...] = DEFAULT_FONT
    font_size: float = 13.0
    small_font_size: float = 11.0
    title_font_size: float = 15.0
    radius: float = 8.0
    node_stroke_width: float = 1.0
    edge_stroke_width: float = 1.25
    edge_width_range: tuple[float, float] = (1.0, 5.0)
    spacing: float = 8.0
    shadow: Shadow | None = field(default=None)

    def __post_init__(self) -> None:
        for name in _COLOR_TOKENS:
            if normalize_paint(getattr(self, name)) is None:
                raise RenderError(f"Theme.{name} must be a visible color.")
            object.__setattr__(self, name, to_hex(getattr(self, name)))
        for name in ("sequential", "node_sequential", "diverging", "categorical"):
            colors = getattr(self, name)
            if isinstance(colors, str) or len(colors) < 2:
                raise RenderError(f"Theme.{name} needs at least 2 colors, got {colors!r}.")
            object.__setattr__(self, name, tuple(to_hex(c) for c in colors))
        font = (self.font,) if isinstance(self.font, str) else tuple(self.font)
        object.__setattr__(self, "font", font)
        object.__setattr__(self, "edge_width_range", tuple(self.edge_width_range))

    def __repr__(self) -> str:
        return f"Theme({self.name!r})"

    def replace(self, **changes: Any) -> Theme:
        """A copy with some tokens changed.

        Raises
        ------
        RenderError
            If a token does not exist.
        """
        known = [f.name for f in fields(self)]
        unknown = sorted(set(changes) - set(known))
        if unknown:
            raise RenderError(
                f"Theme has no token {', '.join(map(repr, unknown))}. Tokens: {', '.join(known)}."
            )
        return dataclasses.replace(self, **changes)


_COLOR_TOKENS = (
    "background",
    "surface",
    "ink",
    "muted",
    "grid",
    "accent",
    "node_fill",
    "node_stroke",
    "edge",
    "start",
    "end",
    "silent",
    "other",
)

_LIGHT = Theme(
    name="light",
    background="#ffffff",
    surface="#f9f9f9",
    ink="#191919",
    muted="#666666",
    grid="#e7e7e7",
    accent="#257de0",
    node_fill="#ffffff",
    node_stroke="#c2c2c2",
    edge="#949494",
    start="#1f9d66",
    end="#d4555a",
    silent="#474747",
    node_sequential=("#f1f7fe", "#cce3fd", "#9dc8f7"),
    sequential=("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"),
    diverging=("#1b64be", "#519ced", "#b6d5f8", "#efefef", "#f9c4c0", "#ec7470", "#c02f33"),
    categorical=(
        "#257de0",
        "#f47230",
        "#00b894",
        "#f2a600",
        "#ee7fac",
        "#008a17",
        "#6a4ce2",
        "#ec4647",
    ),
    other="#c2c2c2",
    shadow=Shadow(0.0, 1.0, 3.0, "#0000001f"),
)

_DARK = Theme(
    name="dark",
    background="#191919",
    surface="#222222",
    ink="#efefef",
    muted="#9c9c9c",
    grid="#303030",
    accent="#338ced",
    node_fill="#262626",
    node_stroke="#4d4d4d",
    edge="#707070",
    start="#3fb983",
    end="#e8787a",
    silent="#b0b0b0",
    node_sequential=("#212a35", "#1b3b63", "#1757ac"),
    sequential=("#1b3556", "#0f4a96", "#1b64be", "#257de0", "#519ced", "#84b9f3", "#b6d5f8"),
    diverging=("#84b9f3", "#338ced", "#1f4f8a", "#383838", "#7d3536", "#dc5a5b", "#f5a3a1"),
    categorical=(
        "#338ced",
        "#e76624",
        "#00a888",
        "#d28e05",
        "#e24d8b",
        "#0aac23",
        "#9887ef",
        "#eb6263",
    ),
    other="#5a5a5a",
)

_PAPER = Theme(
    name="paper",
    background="#ffffff",
    surface="#f5f5f5",
    ink="#000000",
    muted="#4d4d4d",
    grid="#d9d9d9",
    accent="#000000",
    node_fill="#ffffff",
    node_stroke="#333333",
    edge="#555555",
    start="#000000",
    end="#000000",
    silent="#000000",
    node_sequential=("#ffffff", "#e6e6e6", "#c2c2c2"),
    sequential=("#f5f5f5", "#dedede", "#c2c2c2", "#a0a0a0", "#7a7a7a", "#555555", "#333333"),
    diverging=("#0f4a96", "#5d8fcb", "#bcd0e8", "#f2f2f2", "#efc4ab", "#c97a4a", "#8a3c0c"),
    categorical=("#191919", "#8f8f8f", "#0f4a96", "#c97a4a", "#8a3c0c"),
    other="#bdbdbd",
    radius=4.0,
    node_stroke_width=0.9,
    edge_stroke_width=1.0,
    edge_width_range=(0.75, 4.5),
)

_BUILT_IN = {t.name: t for t in (_LIGHT, _DARK, _PAPER)}

# `set_theme` changes the default of the process; `theme(...)` overrides it only for the
# current thread or task, so concurrent work cannot leak a theme.
_default: Theme = _LIGHT
_override: ContextVar[Theme | None] = ContextVar("intarsia_theme", default=None)


def available_themes() -> tuple[str, ...]:
    """Names of the built-in themes.

    Examples
    --------
    >>> from intarsia.viz import available_themes
    >>> available_themes()
    ('light', 'dark', 'paper')
    """
    return tuple(_BUILT_IN)


def _resolve(name_or_theme: str | Theme) -> Theme:
    if isinstance(name_or_theme, Theme):
        return name_or_theme
    try:
        check_choice(name_or_theme, tuple(_BUILT_IN), "theme")
    except OptionError as error:
        text = str(error)
        raise OptionError(
            f"{text}{'' if text.endswith('?') else '.'} For your own, pass a Theme, for "
            "example get_theme('light').replace(accent='crimson')."
        ) from None
    return _BUILT_IN[name_or_theme]


def get_theme(name_or_theme: str | Theme | None = None, /) -> Theme:
    """The current theme, or the one asked for.

    Accepting a name, a `Theme` or ``None`` makes this the one call a plotting function
    needs to resolve its ``theme=`` argument.

    Examples
    --------
    >>> from intarsia.viz import get_theme
    >>> get_theme(), get_theme("dark")
    (Theme('light'), Theme('dark'))
    """
    if name_or_theme is not None:
        return _resolve(name_or_theme)
    return _override.get() or _default


def set_theme(name_or_theme: str | Theme, /) -> None:
    """Make a theme the current one.

    Inside a ``with theme(...)`` block the change lasts until the block ends.

    Examples
    --------
    >>> from intarsia.viz import get_theme, set_theme
    >>> set_theme("dark")
    >>> get_theme().name
    'dark'
    >>> set_theme("light")
    """
    global _default
    chosen = _resolve(name_or_theme)
    if _override.get() is not None:
        _override.set(chosen)
    else:
        _default = chosen


@contextmanager
def theme(name_or_theme: str | Theme | None = None, /, **changes: Any) -> Iterator[Theme]:
    """Use a theme inside a ``with`` block, optionally with some tokens changed.

    Examples
    --------
    >>> from intarsia.viz import get_theme, theme
    >>> with theme("dark", accent="gold") as current:
    ...     get_theme().accent
    '#ffd700'
    >>> get_theme()
    Theme('light')
    """
    chosen = get_theme(name_or_theme)
    if changes:
        chosen = chosen.replace(**changes)
    token = _override.set(chosen)
    try:
        yield chosen
    finally:
        _override.reset(token)


def mpl_rcparams(name_or_theme: str | Theme | None = None, /) -> dict[str, Any]:
    """matplotlib rcParams that make ordinary charts match the diagrams.

    Font sizes and line widths are converted from pixels to points. Only installed fonts
    are listed, so that matplotlib does not complain about the others: those of the theme,
    then the ones that diagrams use for Korean, Japanese and Chinese.

    Examples
    --------
    >>> from intarsia.viz import mpl_rcparams
    >>> params = mpl_rcparams("light")
    >>> "axes.facecolor" in params
    True
    """
    import_optional("matplotlib", purpose="mpl_rcparams()")
    from intarsia.viz._mpl import chart_fonts

    t = get_theme(name_or_theme)
    colors = ", ".join(repr(c) for c in t.categorical)
    small, normal = t.small_font_size * 0.75, t.font_size * 0.75
    return {
        "figure.facecolor": t.background,
        "savefig.facecolor": t.background,
        "axes.facecolor": t.background,
        "axes.edgecolor": t.other,
        "axes.labelcolor": t.muted,
        "axes.titlecolor": t.ink,
        "axes.titlesize": t.title_font_size * 0.75,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": t.spacing * 1.25,
        "axes.labelsize": small,
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "axes.prop_cycle": f"cycler('color', [{colors}])",
        "axes.unicode_minus": True,
        "grid.color": t.grid,
        "grid.linewidth": 0.75,
        "grid.linestyle": "-",
        "text.color": t.ink,
        "xtick.color": t.other,
        "ytick.color": t.other,
        "xtick.labelcolor": t.muted,
        "ytick.labelcolor": t.muted,
        "xtick.labelsize": small,
        "ytick.labelsize": small,
        "xtick.major.size": 0.0,
        "ytick.major.size": 0.0,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "lines.linewidth": 1.5,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "lines.markersize": 6.0,
        "patch.linewidth": 0.0,
        "patch.facecolor": t.categorical[0],
        "legend.frameon": False,
        "legend.fontsize": small,
        "legend.labelcolor": t.muted,
        "font.family": chart_fonts(t.font),
        "font.size": normal,
    }


@contextmanager
def mpl_style(name_or_theme: str | Theme | None = None, /) -> Iterator[dict[str, Any]]:
    """Draw matplotlib charts in the look of a theme inside a ``with`` block.

    Create the figure inside the block; matplotlib reads most settings at that moment.

    Examples
    --------
    >>> import matplotlib as mpl
    >>> from intarsia.viz import mpl_style
    >>> with mpl_style("dark"):
    ...     mpl.rcParams["axes.facecolor"]
    '#191919'
    """
    mpl = import_optional("matplotlib", purpose="mpl_style()")
    params = mpl_rcparams(name_or_theme)
    with mpl.rc_context(params):
        yield params
