"""Colors, themes, scales and legends."""

from __future__ import annotations

import itertools
import pickle
import threading

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from intarsia.core import OptionError
from intarsia.viz import (
    CategoricalScale,
    Color,
    DivergingScale,
    RenderError,
    SequentialScale,
    Text,
    Theme,
    WidthScale,
    available_themes,
    bounds,
    categorical_legend,
    color_legend,
    contrast_ratio,
    darken,
    format_number,
    get_theme,
    lighten,
    luminance,
    mix,
    mpl_rcparams,
    mpl_style,
    parse_color,
    readable_text_color,
    set_theme,
    theme,
    to_hex,
    width_legend,
    with_alpha,
)
from intarsia.viz._color import _linear, to_oklab

hexes = st.integers(0, 0xFFFFFF).map(lambda n: f"#{n:06x}")

# ---------------------------------------------------------------------------- colors


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("#abc", "#aabbcc"),
        ("#ABCDEF", "#abcdef"),
        ("#11223344", "#11223344"),
        ("#1234", "#11223344"),
        ("rgb(255, 0, 128)", "#ff0080"),
        ("rgb(100% 0% 0% / 50%)", "#ff000080"),
        ("rgba(0,0,0,0.5)", "#00000080"),
        (" SteelBlue ", "#4682b4"),
        ((1, 1, 1), "#ffffff"),
        (Color(0, 0, 0, 0.5), "#00000080"),
    ],
)
def test_color_notations(text, expected) -> None:
    assert to_hex(text) == expected


@pytest.mark.parametrize(
    "bad", ["", "#12", "#12345", "rgb(1,2)", "rgb(300,0,0)", "nope", (1, 2, 3), (1,), 5, None]
)
def test_bad_colors(bad) -> None:
    with pytest.raises(RenderError, match="not a color"):
        parse_color(bad)


@given(hexes, hexes)
def test_mix_ends_are_exact_and_contrast_is_symmetric(a: str, b: str) -> None:
    assert mix(a, b, 0) == a
    assert mix(a, b, 1) == b
    assert contrast_ratio(a, b) == contrast_ratio(b, a) >= 1
    assert luminance(darken(a, 0.3)) <= luminance(a) + 1e-9
    assert luminance(lighten(a, 0.3)) >= luminance(a) - 1e-9


@given(hexes)
def test_readable_text_reaches_wcag_aa(background: str) -> None:
    assert contrast_ratio(background, readable_text_color(background)) >= 4.5


def test_with_alpha() -> None:
    assert with_alpha("red", 1) == "#ff0000"
    with pytest.raises(RenderError, match="alpha"):
        with_alpha("red", 2)


# ---------------------------------------------------------------------------- themes

# Machado, Oliveira & Fernandes (2009), severity 1.0, in linear RGB.
_PROTAN = np.array(
    [
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ]
)
_DEUTAN = np.array(
    [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ]
)


def _difference(a: str, b: str, matrix: np.ndarray | None = None) -> float:
    """OKLab distance times 100, optionally as seen with a color vision deficiency."""

    def seen(color: str) -> np.ndarray:
        if matrix is None:
            return np.array(to_oklab(color))
        linear = np.clip(matrix @ [_linear(c) for c in parse_color(color)[:3]], 0, 1)
        gamma = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
        return np.array(to_oklab(tuple(np.clip(gamma, 0, 1))))

    return float(np.linalg.norm(seen(a) - seen(b)) * 100)


@pytest.fixture(params=available_themes())
def built_in(request) -> Theme:
    return get_theme(request.param)


def test_text_contrast(built_in: Theme) -> None:
    t = built_in
    for background in (t.background, t.surface, t.node_fill, *t.node_sequential):
        assert contrast_ratio(t.ink, background) >= 4.5
    for background in (t.background, t.surface, t.node_fill):
        assert contrast_ratio(t.muted, background) >= 4.5


def test_mark_contrast(built_in: Theme) -> None:
    t = built_in
    for color in (t.accent, t.edge, t.start, t.end, t.silent):
        assert contrast_ratio(color, t.background) >= 3
    assert contrast_ratio(t.node_stroke, t.background) >= 1.5
    for color in (t.diverging[0], t.diverging[-1], t.sequential[-1]):
        assert contrast_ratio(color, t.background) >= 3


def test_categorical_neighbors_are_distinguishable(built_in: Theme) -> None:
    for a, b in itertools.pairwise(built_in.categorical):
        assert _difference(a, b) >= 15, (a, b)
        assert min(_difference(a, b, _PROTAN), _difference(a, b, _DEUTAN)) >= 8, (a, b)
    minimum = 2.0 if built_in.name == "light" else 3.0  # light relies on labels next to marks
    for color in built_in.categorical:
        assert contrast_ratio(color, built_in.background) >= minimum


def test_paper_survives_grayscale() -> None:
    lightness = [to_oklab(c)[0] for c in get_theme("paper").categorical]
    assert min(abs(a - b) for a, b in itertools.pairwise(lightness)) >= 0.15


def test_ramps_are_ordered_by_lightness(built_in: Theme) -> None:
    for ramp in (built_in.sequential, built_in.node_sequential):
        steps = np.diff([to_oklab(c)[0] for c in ramp])
        assert np.all(steps > 0) or np.all(steps < 0)
        assert contrast_ratio(ramp[0], built_in.background) < contrast_ratio(
            ramp[-1], built_in.background
        )
    lightness = np.array([to_oklab(c)[0] for c in built_in.diverging])
    middle = len(lightness) // 2
    assert np.all(np.diff(lightness[: middle + 1]) * np.diff(lightness[middle:])[::-1] < 0)
    np.testing.assert_allclose(lightness, lightness[::-1], atol=0.04)
    assert np.hypot(*to_oklab(built_in.diverging[middle])[1:]) < 0.01  # neutral


def test_themes_are_values(built_in: Theme) -> None:
    assert pickle.loads(pickle.dumps(built_in)) == built_in
    assert built_in.replace() == built_in
    assert built_in.replace(radius=3) != built_in
    assert hash(built_in.replace()) == hash(built_in)
    assert built_in.replace(sequential=["white", "black"]).sequential == ("#ffffff", "#000000")


def test_theme_errors() -> None:
    with pytest.raises(RenderError, match="no token 'colour'"):
        get_theme().replace(colour="red")
    with pytest.raises(OptionError, match="must be one of 'light', 'dark', 'paper'"):
        get_theme("solarized")
    with pytest.raises(OptionError, match=r"Did you mean 'dark'\? For your own, pass a Theme"):
        get_theme("drak")
    with pytest.raises(RenderError, match=r"Theme\.ink"):
        get_theme().replace(ink="none")
    with pytest.raises(RenderError, match="sequential"):
        get_theme().replace(sequential=("red",))


def test_set_theme_and_context_restore_state() -> None:
    assert get_theme().name == "light"
    try:
        set_theme("paper")
        with theme("dark") as outer:
            assert get_theme() is outer
            with theme(accent="red"):
                assert (get_theme().name, get_theme().accent) == ("dark", "#ff0000")
            assert get_theme() is outer
            set_theme("light")  # inside a block: only until the block ends
            assert get_theme().name == "light"
        assert get_theme().name == "paper"
        with pytest.raises(KeyError), theme("dark"):
            raise KeyError
        assert get_theme().name == "paper"
    finally:
        set_theme("light")


def test_context_does_not_leak_into_other_threads_but_set_theme_reaches_them() -> None:
    seen: list[str] = []

    def look() -> None:
        thread = threading.Thread(target=lambda: seen.append(get_theme().name))
        thread.start()
        thread.join()

    try:
        set_theme("paper")
        look()
    finally:
        set_theme("light")
    assert seen == ["paper"]


def test_mpl_style_applies_and_restores() -> None:
    mpl = pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    before = mpl.rcParams.copy()
    with mpl_style("dark") as params:
        assert mpl.rcParams["axes.facecolor"] == "#191919"
        assert mpl.rcParams["axes.prop_cycle"].by_key()["color"] == list(
            get_theme("dark").categorical
        )
        assert params["font.family"][-1] == "DejaVu Sans"
        figure = Figure()
        ax = figure.add_subplot()
        ax.plot([1, 2])
        ax.set_title("ok")
        figure.canvas.draw()
    assert dict(mpl.rcParams) == dict(before)
    assert mpl_rcparams("paper")["figure.facecolor"] == "#ffffff"


# ---------------------------------------------------------------------------- scales

domains = st.tuples(st.floats(0.01, 1e6), st.floats(0.01, 1e6)).map(lambda d: (min(d), max(d)))
transforms = st.sampled_from(["linear", "sqrt", "log"])


@given(domains, transforms, st.floats(-1e7, 1e7), st.floats(-1e7, 1e7))
def test_positions_are_monotone_and_clamped(domain, transform, a, b) -> None:
    scale = SequentialScale(domain, transform=transform)
    low, high = sorted((a, b))
    assert 0 <= scale.position(low) <= scale.position(high) <= 1
    assert scale(domain[0] - 1) == scale(domain[0])
    assert scale(domain[1] + 1) == scale(domain[1])


@given(domains, transforms, st.integers(1, 8), st.booleans())
def test_ticks_are_sorted_inside_the_domain(domain, transform, count, integer) -> None:
    ticks = SequentialScale(domain, transform=transform).ticks(count, integer=integer)
    assert ticks
    assert ticks == sorted(set(ticks))
    assert len(ticks) <= 2 * count + 3
    margin = 1e-6 * max(1.0, domain[1])
    assert domain[0] - margin <= ticks[0]
    assert ticks[-1] <= domain[1] + margin


def test_tick_values_are_round() -> None:
    assert SequentialScale((0, 100)).ticks() == [0, 20, 40, 60, 80, 100]
    assert SequentialScale((0, 1)).ticks(3) == [0, 0.5, 1]
    assert SequentialScale((0, 3)).ticks(5, integer=True) == [0, 1, 2, 3]
    assert SequentialScale((1, 20000), transform="log").ticks(5) == [1, 10, 100, 1000, 10000]
    assert SequentialScale((7, 7)).ticks() == [7]
    assert WidthScale((100, 1300)).ticks(3) == [500, 1000]


def test_transforms_spread_small_values() -> None:
    linear, root, log = (
        SequentialScale((1, 100), transform=t).position(10) for t in ("linear", "sqrt", "log")
    )
    assert linear < root < log == pytest.approx(0.5)


def test_scale_ends_follow_the_theme_at_creation() -> None:
    with theme("dark") as dark:
        scale = SequentialScale((0, 1))
    assert (scale(0), scale(1)) == (dark.sequential[0], dark.sequential[-1])
    assert scale(float("nan")) == dark.other


def test_degenerate_domain_uses_the_middle() -> None:
    assert WidthScale((5, 5), widths=(1, 3))(5) == 2


def test_diverging_scale_is_symmetric_around_its_center() -> None:
    colors = ("#0000ff", "#ffffff", "#ff0000")
    scale = DivergingScale((-1, 4), colors=colors)
    assert scale(0) == "#ffffff"
    assert contrast_ratio(scale(-1), "white") < contrast_ratio(scale(4), "white")
    ratio = DivergingScale((0.25, 4), center=1, transform="log", colors=colors)
    assert (ratio(0.25), ratio(1), ratio(4)) == colors
    assert DivergingScale((-9, 9), transform="sqrt", colors=colors)(0) == "#ffffff"
    with pytest.raises(RenderError, match="center"):
        DivergingScale((1, 2))


def test_categorical_colors_are_never_reused() -> None:
    names = [f"r{i}" for i in range(12)]
    scale = CategoricalScale(names)
    palette = get_theme().categorical
    assert [scale(n) for n in names[: len(palette)]] == list(palette)
    assert {scale(n) for n in names[len(palette) :]} == {scale.other}
    assert CategoricalScale(names[:3])("r1") == scale("r1")


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: SequentialScale((2, 1)), "low <= high"),
        (lambda: SequentialScale((0, 1), transform="log"), "above 0"),
        (lambda: SequentialScale((0, 1), transform="cube"), "'linear', 'sqrt' or 'log'"),
        (lambda: SequentialScale(5), "pair"),
        (lambda: SequentialScale((0, 1), colors=("red",)), "at least 2"),
        (lambda: SequentialScale.from_values([float("nan")]), "no finite"),
        (lambda: SequentialScale((0, 1)).ticks(0), "count"),
        (lambda: WidthScale((0, 1), widths=(3, 1)), "thin"),
    ],
)
def test_scale_errors(build, message) -> None:
    with pytest.raises(RenderError, match=message):
        build()


def test_from_values_ignores_missing_values() -> None:
    assert SequentialScale.from_values([3, float("nan"), 1]).domain == (1, 3)
    assert WidthScale.from_values(np.array([3, 1])).domain == (1, 3)


def test_format_number() -> None:
    assert [format_number(v) for v in (0, 1.5, 9999, 10_000, 999_999, 1e6, -25_000, 1234.56)] == [
        "0", "1.5", "9,999", "10K", "1M", "1M", "-25K", "1,234.6",
    ]  # fmt: skip


# --------------------------------------------------------------------------- legends


def texts(group) -> list[str]:
    inner = [t for c in group.children if hasattr(c, "children") for t in texts(c)]
    return [c.text for c in group.children if isinstance(c, Text)] + inner


@pytest.mark.parametrize(
    "legend",
    [
        color_legend(SequentialScale((0, 1300)), title="Frequency"),
        color_legend(DivergingScale((-1, 3)), ticks=9),
        color_legend(SequentialScale((4, 4))),
        width_legend(WidthScale((1, 900)), title="두께", integer=True),
        categorical_legend(CategoricalScale(["a", "b"]), title="Who"),
    ],
)
def test_legends_start_at_the_origin(legend) -> None:
    box = bounds(legend)
    assert box is not None
    assert box[:2] == pytest.approx((0, 0))
    assert box[2] > 0


def test_color_legend_labels_never_touch() -> None:
    legend = color_legend(
        SequentialScale((0, 1_000_000)), length=90, ticks=9, format=lambda v: f"{v:,.0f}"
    )
    boxes = [bounds(c) for c in legend.children if isinstance(c, Text)]
    assert len(boxes) >= 1
    for left, right in itertools.pairwise(boxes):
        assert left is not None
        assert right is not None
        assert left[2] < right[0]


def test_legend_labels() -> None:
    scale = SequentialScale((0, 1300))
    assert texts(color_legend(scale, title="n", format=lambda v: f"{v:g}!")) == [
        "n",
        "0!",
        "500!",
        "1000!",
    ]
    assert texts(width_legend(WidthScale((1, 900)))) == ["200", "400", "600", "800"]
    many = CategoricalScale([f"r{i}" for i in range(9)])
    assert texts(categorical_legend(many))[-1] == "Other"
    assert texts(categorical_legend(CategoricalScale(["a"]), other="rest")) == ["a", "rest"]
    assert categorical_legend(CategoricalScale([])).children == ()


def test_legends_take_an_explicit_theme() -> None:
    legend = width_legend(WidthScale((0, 1)), theme="dark")
    label = next(c for c in legend.children if isinstance(c, Text))
    assert label.fill == get_theme("dark").muted
