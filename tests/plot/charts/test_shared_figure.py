"""Charts inside figures of other people: each stays in the place its axes were given."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import pytest

pytest.importorskip("matplotlib")

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox
from matplotlib.text import Text
from matplotlib.transforms import Bbox

import intarsia as ia
from intarsia.plot import charts as c

from .test_charts import ALL as LOG_CHARTS
from .test_charts import OF_LOG
from .test_results import DRAWN

TOY = ia.datasets.request_handling()
ALL = {**LOG_CHARTS, **{f"result_{name}": chart for name, chart in DRAWN.items()}}
GRIDS: dict[str, dict[str, Any]] = {
    "plain": {},
    "constrained": {"layout": "constrained"},
    "tight": {"layout": "tight"},
    "compressed": {"layout": "compressed"},
}


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    c.reset_colors()
    yield
    plt.close("all")


def drawn(ax: Any) -> list[tuple[str, Bbox]]:
    """Everything a chart draws around and on its axes, with its place in pixels."""
    renderer = ax.figure.canvas.get_renderer()
    out = [("axes", ax.get_window_extent())]
    for artist in ax.findobj():
        if not artist.get_visible() or artist is ax.patch:
            continue
        if isinstance(artist, Text) and artist.get_text():
            out.append((repr(artist.get_text()), artist.get_window_extent(renderer)))
        elif isinstance(artist, AnnotationBbox):
            out.append(("legend", artist.get_window_extent(renderer)))
    # Tick labels outside the limits exist but are not drawn; the tight box knows.
    whole = ax.get_tightbbox(renderer)
    inside = [(name, box) for name, box in out if box.width and overlap(box, whole) > 1]
    return [*inside, ("tight box", whole)]


def overlap(a: Bbox, b: Bbox) -> float:
    """Common area in square pixels."""
    both = Bbox.intersection(a, b)
    return 0.0 if both is None else both.width * both.height


def place(ax: Any) -> Bbox:
    """What was assigned to the axes, in pixels."""
    return ax.get_position(original=True).transformed(ax.figure.transSubfigure)


def check(ax: Any, slack: float = 1.5) -> None:
    room = place(ax)
    for name, box in drawn(ax):
        sides = (room.x0 - box.x0, room.y0 - box.y0, box.x1 - room.x1, box.y1 - room.y1)
        assert max(sides) <= slack, f"{name} sticks out by {max(sides):.1f} px"


def header(ax: Any) -> list[tuple[str, Bbox]]:
    """Title, subtitle, unit and legend."""
    renderer = ax.figure.canvas.get_renderer()
    top = ax.get_window_extent().y1
    parts = [a for a in ax.texts if a.get_text() and getattr(a, "xycoords", "") == "axes fraction"]
    parts += [a for a in ax.artists if isinstance(a, AnnotationBbox)]
    parts += [ax.title, ax._left_title] if ax._left_title.get_text() else []
    found = [(str(a), a.get_window_extent(renderer)) for a in parts]
    return [(name, box) for name, box in found if box.width and box.y0 >= top]


@pytest.mark.parametrize("layout", GRIDS)
@pytest.mark.parametrize("name", ALL)
def test_chart_stays_in_its_place(name: str, layout: str) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(9, 6), **GRIDS[layout])
    title = figure.suptitle("Weekly review")
    engine = figure.get_layout_engine()
    others = [axes[0, 1], axes[1, 1]]
    for ax in others:
        ax.plot([1, 2, 3], [3, 1, 2])
        ax.set_title("A neighbor")
        ax.set_ylabel("Its unit")
    before = [(ax.get_position().bounds, ax.get_xlim(), ax.get_ylim()) for ax in others]
    ALL[name](ax=axes[0, 0])
    ALL[name](ax=axes[1, 0])
    assert figure.get_size_inches().tolist() == [9, 6]
    assert figure.get_layout_engine() is engine
    assert before == [(ax.get_position().bounds, ax.get_xlim(), ax.get_ylim()) for ax in others]
    figure.canvas.draw()
    for ax in axes[:, 0]:
        check(ax)
        mine = ax.get_tightbbox()
        for other in others:
            assert overlap(mine, other.get_tightbbox()) < 1
        assert overlap(mine, title.get_window_extent()) < 1
        parts = header(ax)
        assert any("Text" in name or "text" in name for name, _ in parts), "there is a title"
        for i, (first, a) in enumerate(parts):
            for second, b in parts[:i]:
                assert overlap(a, b) < 2, f"{first} on {second}"
    assert overlap(axes[0, 0].get_tightbbox(), axes[1, 0].get_tightbbox()) < 1


@pytest.mark.parametrize("size", [(4.5, 3), (6, 4), (13, 3)])
@pytest.mark.parametrize("name", ALL)
def test_small_figures(name: str, size: tuple[float, float]) -> None:
    figure, axes = plt.subplots(2, 2, figsize=size)
    ALL[name](ax=axes[0, 0])
    figure.canvas.draw()
    check(axes[0, 0])
    assert axes[0, 0].get_window_extent().height > 0.25 * place(axes[0, 0]).height


def test_the_title_beside_a_map_is_not_cut() -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 6.2))
    left.axis("off")
    c.variants_chart(TOY, ax=right, title="Variants")
    figure.canvas.draw()
    title = right._left_title.get_window_extent()
    assert title.y1 <= figure.bbox.y1
    assert title.y1 <= place(right).y1 + 1.5


def test_colors_are_explained_in_a_grid() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(9, 6))
    charts = (c.variants_chart, c.dotted_chart, c.performance_spectrum, c.timeline_chart)
    for ax, chart in zip(axes.flat, charts, strict=True):
        chart(TOY, ax=ax)
    figure.canvas.draw()
    for ax in axes.flat:
        assert any(isinstance(a, AnnotationBbox) for a in ax.artists)


@pytest.mark.parametrize("call", ["tight_layout", "subplots_adjust", "resize", "dpi", "move"])
def test_later_layout_changes(call: str) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, chart in zip(axes.flat, ("variants", "events", "forest", "histogram_by"), strict=True):
        ALL[chart](ax=ax)
    change: dict[str, Callable[[], object]] = {
        "tight_layout": figure.tight_layout,
        "subplots_adjust": lambda: figure.subplots_adjust(left=0.02, right=0.98, hspace=0.1),
        "resize": lambda: figure.set_size_inches(14, 9),
        "dpi": lambda: figure.set_dpi(170),
        "move": lambda: axes[0, 0].set_position((0.02, 0.52, 0.45, 0.4)),
    }
    change[call]()
    figure.canvas.draw()
    for ax in axes.flat:
        check(ax, slack=2.5)


def test_text_has_room_at_every_resolution() -> None:
    """Glyphs are fitted to the pixels, so a text is not equally wide in points at each."""
    figure, axes = plt.subplots(2, 2, figsize=(9, 6))
    names = ("histogram_by", "variants", "forest", "duration")
    for ax, chart in zip(axes.flat, names, strict=True):
        ALL[chart](ax=ax)
    figure.canvas.draw()
    before = [ax.get_position().bounds for ax in axes.flat]
    for dpi in (72, 110, 120, 144, 150, 170, 192, 200, 300, 100):
        figure.set_dpi(dpi)
        figure.canvas.draw()
        for ax in axes.flat:
            check(ax, slack=1.0 + dpi / 72)  # a point, and a pixel of rounding
    assert [ax.get_position().bounds for ax in axes.flat] == before


def test_other_ways_to_make_axes() -> None:
    figure = plt.figure(figsize=(12, 7))
    left, right = figure.subfigures(1, 2)
    axes = [
        left.subplots(2, 1)[0],
        right.add_axes((0.1, 0.1, 0.8, 0.35)),
        right.add_axes((0.1, 0.55, 0.8, 0.4)).inset_axes((0.5, 0.0, 0.5, 1.0)),
    ]
    for ax in axes:
        c.activity_chart(TOY, ax=ax)
    figure.canvas.draw()
    for ax in axes[:2]:
        check(ax)
    outer = right.axes[1]
    room, box = outer.get_window_extent(), axes[2].get_tightbbox()
    assert box.x0 >= room.x0 + room.width / 2 - 2
    assert box.x1 <= room.x1 + 2
    assert box.y1 <= room.y1 + 2


def test_drawing_twice_does_not_shrink_the_axes() -> None:
    _, ax = plt.subplots()
    sizes = []
    for _ in range(3):
        ax.clear()
        c.activity_chart(TOY, ax=ax)
        sizes.append(ax.get_position().bounds)
    assert sizes[1] == pytest.approx(sizes[0])
    assert sizes[2] == pytest.approx(sizes[0])


def test_user_settings_do_not_break_own_figures() -> None:
    for setting in ("figure.constrained_layout.use", "figure.autolayout"):
        with plt.rc_context({setting: True}):
            for name in ("variants", "matrix"):
                ax = OF_LOG[name][0](TOY)
                ax.figure.canvas.draw()
                assert ax.get_tightbbox().y1 <= ax.figure.bbox.y1
            c.summary_figure(TOY).canvas.draw()


def test_long_texts_are_kept_inside() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(9, 6))
    log = TOY.map_activities({a: a + " with a very long explanation" for a in TOY.activities})
    for ax, chart in zip(
        axes.flat,
        (c.variants_chart, c.bottleneck_chart, c.matrix_chart, c.dotted_chart),
        strict=True,
    ):
        chart(log, ax=ax, title="A title that says more than there is room for in one line")
    figure.canvas.draw()
    for ax in axes.flat:
        check(ax)


def test_summary_writes_the_names_into_the_chevrons() -> None:
    names = ["receive order", "check credit", "approve order", "reserve stock", "pick items"]
    names += ["pack parcel", "hand to carrier", "deliver", "send invoice", "receive payment"]
    traces = [names[: 10 - i] for i in range(6)]
    log = ia.EventLog.from_traces(traces, start="2024-01-01", step="3h", case_step="1d")
    panel = c.summary_figure(log).axes[0]
    assert not any(isinstance(a, AnnotationBbox) for a in panel.artists), "no legend needed"
    assert "carrier" in " ".join(t.get_text() for t in panel.texts)
