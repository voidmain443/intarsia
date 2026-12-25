"""Shapes are validated, immutable value objects with exact bounds."""

from __future__ import annotations

import dataclasses
import pickle

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from intarsia.core import IntarsiaError
from intarsia.viz import (
    Arrow,
    Circle,
    Ellipse,
    Group,
    Path,
    Polygon,
    Rect,
    RenderError,
    Scene,
    Shadow,
    Text,
    bounds,
    measure_text,
)
from intarsia.viz._geometry import outline, resolve_arrows

coordinate = st.floats(-500, 500)
points = st.tuples(coordinate, coordinate)


def test_shapes_are_frozen_hashable_comparable_and_picklable() -> None:
    def build() -> Scene:
        return Scene(
            100,
            50,
            [
                Group(
                    [Rect(0, 0, 10, 5, 2, fill="red", shadow=Shadow()), Text(1, 2, "주문")],
                    data={"b": 2, "a": 1},
                    classes="node hot",
                ),
                Path.bezier([(0, 0), (1, 1), (2, 2), (3, 3)], end_arrow="vee", stroke="black"),
            ],
        )

    scene = build()
    assert scene == build()
    assert hash(scene) == hash(build())
    assert pickle.loads(pickle.dumps(scene)) == scene
    group = scene.elements[0]
    assert isinstance(group, Group)
    assert group.data == (("a", "1"), ("b", "2"))
    assert group.classes == ("node", "hot")
    with pytest.raises(dataclasses.FrozenInstanceError):
        scene.width = 3  # type: ignore[misc]


def test_equivalent_colors_make_equal_shapes() -> None:
    assert Circle(0, 0, 1, fill="#F00") == Circle(0, 0, 1, fill="rgb(255, 0, 0)")
    assert Circle(0, 0, 1, fill="none").fill is None
    assert Circle(0, 0, 1, fill="transparent").fill is None


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda: Rect(0, 0, -1, 5), "Rect.width"),
        (lambda: Rect(0, float("nan"), 1, 5), "Rect.y"),
        (lambda: Circle("a", 0, 1), "must be a number"),
        (lambda: Circle(0, 0, 1, fill="blurple"), "not a color"),
        (lambda: Circle(0, 0, 1, opacity=2), "between 0 and 1"),
        (lambda: Circle(0, 0, 1, cap="flat"), "'butt', 'round', 'square'"),
        (lambda: Circle(0, 0, 1, dash=(0, 0)), "dash"),
        (lambda: Polygon([(0, 0), (1, 1)]), "at least 3"),
        (lambda: Polygon([(0, 0), (1, 1), (1, 2, 3)]), "pairs"),
        (lambda: Path.bezier([(0, 0)] * 5), "3n [+] 1"),
        (lambda: Path.line([(0, 0)]), "at least 2"),
        (lambda: Path((0, 0), (((1, 1), (2, 2)),)), "1 point .* or 3"),
        (lambda: Path((0, 0), ()), "at least one segment"),
        (lambda: Path.line([(0, 0), (1, 1)], closed=True, end_arrow="dot"), "no ends"),
        (lambda: Arrow("star"), "Arrow.kind"),
        (lambda: Text(0, 0, "a", 0), "Text.size"),
        (lambda: Text(0, 0, "a", max_width=0), "max_width"),
        (lambda: Text(0, 0, "a", anchor="left"), "Text.anchor"),
        (lambda: Text(0, 0, "a", font=()), "font"),
        (lambda: Group(["a"]), "Group.children"),
        (lambda: Group([], data={"Bad key": 1}), "data-"),
        (lambda: Scene(0, 10), "positive size"),
        (lambda: Scene(10, 10, [1]), "Scene.elements"),
        (lambda: Scene.fit([]), "non-empty"),
    ],
)
def test_invalid_input_is_explained(build, message) -> None:
    with pytest.raises(RenderError, match=message) as info:
        build()
    assert isinstance(info.value, IntarsiaError)
    assert isinstance(info.value, ValueError)


def test_corner_radius_is_limited_to_half_the_side() -> None:
    assert Rect(0, 0, 100, 20, 50).radius == 10


def test_bezier_accepts_arrays() -> None:
    control = np.array([[0, 0], [0, 5], [10, 5], [10, 10], [10, 15], [20, 15], [20, 20]])
    path = Path.bezier(control, stroke="black")
    assert len(path.segments) == 2
    assert path.end == (20.0, 20.0)
    assert all(type(v) is float for segment in path.segments for p in segment for v in p)


@given(st.lists(points, min_size=4, max_size=4))
def test_curve_bounds_are_tight(control: list[tuple[float, float]]) -> None:
    box = bounds(Path.bezier(control))
    assert box is not None
    t = np.linspace(0, 1, 400)[:, None]
    p = np.array(control)
    curve = (
        (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t**2 * p[2] + t**3 * p[3]
    )
    low, high = curve.min(axis=0), curve.max(axis=0)
    assert np.all(np.array(box[:2]) <= low + 1e-6)
    assert np.all(np.array(box[2:]) >= high - 1e-6)
    np.testing.assert_allclose([*box[:2], *box[2:]], [*low, *high], atol=0.05)


def test_bounds_of_every_element() -> None:
    assert bounds(Rect(1, 2, 3, 4)) == (1, 2, 4, 6)
    assert bounds(Ellipse(0, 0, 3, 4)) == (-3, -4, 3, 4)
    assert bounds(Polygon([(0, 0), (4, 1), (2, 5)])) == (0, 0, 4, 5)
    assert bounds([Circle(0, 0, 1), Circle(9, 0, 1)]) == (-1, -1, 10, 1)
    assert bounds(Group([Group([Circle(0, 0, 1)], translate=(5, 5))], translate=(1, 1))) == (
        5,
        5,
        7,
        7,
    )
    assert bounds([]) is None
    assert bounds(Text(0, 0, " ")) is None
    size = measure_text("two\nlines", size=10)
    box = bounds(Text(50, 50, "two\nlines", 10, anchor="middle", baseline="middle"))
    np.testing.assert_allclose(
        box, (50 - size.width / 2, 50 - size.height / 2, 50 + size.width / 2, 50 + size.height / 2)
    )


@pytest.mark.parametrize(("baseline", "top"), [("top", 50), ("middle", 37.5), ("bottom", 25)])
def test_baseline_places_the_whole_block(baseline, top) -> None:
    box = bounds(Text(0, 50, "a\nb", 10, baseline=baseline))
    assert box is not None
    assert box[1] == pytest.approx(top)
    assert box[3] == pytest.approx(top + 25)


def test_scene_fit_contains_everything() -> None:
    scene = Scene.fit([Circle(-50, 10, 5), Text(0, 0, "label")], padding=8)
    box = bounds(scene.elements)
    assert box is not None
    np.testing.assert_allclose(box, (8, 8, scene.width - 8, scene.height - 8))


def test_max_width_shrinks_the_font_only_when_needed() -> None:
    natural = measure_text("Approve order", size=13).width
    assert Text(0, 0, "Approve order", 13, max_width=natural + 1).drawn_size == 13
    small = Text(0, 0, "Approve order", 13, max_width=natural / 2)
    assert small.drawn_size == pytest.approx(6.5)
    assert small.lines()[0].width == pytest.approx(natural / 2)


# ------------------------------------------------------------------------- arrowheads

kinds = st.sampled_from(["triangle", "vee", "dot"])


@given(st.lists(points, min_size=4, max_size=4), kinds, st.floats(0.5, 12))
def test_arrow_tips_touch_the_end_of_the_path(control, kind, width) -> None:
    path = Path.bezier(control, stroke="black", stroke_width=width, end_arrow=kind)
    line, heads = resolve_arrows(path)
    if not heads:  # all control points coincide
        assert len(set(control)) == 1
        return
    (head,) = heads
    tip = np.array(path.end)
    if isinstance(head, Polygon):
        assert head.points[0] == path.end
    elif isinstance(head, Circle):
        assert np.hypot(*(np.array([head.cx, head.cy]) - tip)) == pytest.approx(head.r, abs=1e-6)
    else:  # the round join of the chevron reaches the tip exactly
        vertex = np.array(head.segments[0][0])
        assert np.hypot(*(vertex - tip)) == pytest.approx(width / 2, abs=1e-6)
    assert line.start == pytest.approx(path.start)


def test_both_ends_can_carry_heads_and_the_line_stops_below_them() -> None:
    path = Path.line(
        [(0, 0), (100, 0)], stroke="black", stroke_width=2, start_arrow="dot", end_arrow="triangle"
    )
    line, heads = resolve_arrows(path)
    assert [type(h) for h in heads] == [Polygon, Circle]
    length = Arrow().length(2)
    assert line.end[0] == pytest.approx(100 - 0.9 * length)
    assert 0 < line.start[0] < length


def test_heads_shrink_on_very_short_paths() -> None:
    path = Path.line([(0, 0), (4, 0)], stroke="black", stroke_width=5, end_arrow="triangle")
    box = bounds(resolve_arrows(path)[1])
    assert box is not None
    assert box[0] >= 0


def test_arrow_size_grows_with_stroke_width_and_multiplier() -> None:
    assert Arrow().length(1) < Arrow().length(5)
    assert Arrow(size=2).length(1) == 2 * Arrow().length(1)


def test_no_head_without_a_stroke() -> None:
    assert resolve_arrows(Path.line([(0, 0), (9, 0)], end_arrow="triangle"))[1] == []


@pytest.mark.parametrize("kind", ["vee", "triangle"])
def test_a_curve_that_returns_to_its_end_takes_the_direction_of_its_control_points(
    kind: str,
) -> None:
    path = Path.bezier(
        [(-1, 0), (0, 0), (0, 0), (-1, 0)], end_arrow=kind, stroke="black", stroke_width=2.0
    )
    (head,) = resolve_arrows(path)[1]
    left, top, right, bottom = bounds([head])
    assert right - left > 0.3  # not collapsed into the end point
    assert bottom - top > 0.3
    assert right > -0.5  # it looks back along the curve, toward (0, 0)


def test_a_path_of_one_point_gets_no_head() -> None:
    path = Path.bezier([(3, 3)] * 4, end_arrow="vee", start_arrow="vee", stroke="black")
    assert resolve_arrows(path)[1] == []


@pytest.mark.parametrize(
    "shape", [Rect(1, 2, 30, 20), Rect(1, 2, 30, 20, 6), Circle(3, 4, 5), Ellipse(1, 2, 3, 4)]
)
def test_outlines_keep_the_bounds(shape) -> None:
    np.testing.assert_allclose(bounds(outline(shape)), bounds(shape), atol=1e-9)
