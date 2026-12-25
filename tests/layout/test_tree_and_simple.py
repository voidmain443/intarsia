"""The tidy tree layout and the two small extras, circular and force."""

from __future__ import annotations

import itertools
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from intarsia.layout import EdgeSpec, Layout, LayoutError, NodeSpec, circular, force, tree

TOL = 1e-6


@st.composite
def forests(draw: st.DrawFn, max_nodes: int = 14) -> tuple[list[NodeSpec], list[EdgeSpec]]:
    n = draw(st.integers(0, max_nodes))
    sizes = st.sampled_from([6.0, 20.0, 33.0, 80.0])
    nodes = [
        NodeSpec(f"n{i}", draw(sizes), draw(sizes), draw(st.sampled_from(["rect", "ellipse"])))
        for i in range(n)
    ]
    edges = []
    for i in range(1, n):
        parent = draw(st.integers(-1, i - 1))
        if parent >= 0:
            labelled = draw(st.booleans())
            edges.append(
                EdgeSpec(
                    f"n{parent}", f"n{i}", label_width=10.0 * labelled, label_height=6.0 * labelled
                )
            )
    return nodes, edges


def overlap(a, b) -> bool:  # type: ignore[no-untyped-def]
    return (
        min(a.right, b.right) - max(a.left, b.left) > TOL
        and min(a.bottom, b.bottom) - max(a.top, b.top) > TOL
    )


def on_border(shape: str, box, point) -> bool:  # type: ignore[no-untyped-def]
    a, b = box.width / 2, box.height / 2
    dx, dy = point[0] - box.x, point[1] - box.y
    if shape == "ellipse":
        return abs(math.hypot(dx / a, dy / b) - 1.0) < 1e-6
    return (
        abs(dx) <= a + TOL
        and abs(dy) <= b + TOL
        and (abs(abs(dx) - a) < TOL or abs(abs(dy) - b) < TOL)
    )


def check_common(nodes: list[NodeSpec], edges: list[EdgeSpec], layout: Layout) -> None:
    shape = {v.id: v.shape for v in nodes}
    assert list(layout.nodes) == [v.id for v in nodes]
    assert len(layout.edges) == len(edges)
    for a, b in itertools.combinations(layout.nodes.values(), 2):
        assert not overlap(a, b)
    for box in layout.nodes.values():
        assert box.left >= -TOL
        assert box.top >= -TOL
        assert box.right <= layout.width + TOL
        assert box.bottom <= layout.height + TOL
    for spec, route in zip(edges, layout.edges, strict=True):
        assert len(route.points) % 3 == 1
        assert len(route.points) >= 4
        assert all(
            -TOL <= x <= layout.width + TOL and -TOL <= y <= layout.height + TOL
            for x, y in route.points
        )
        assert on_border(shape[spec.source], layout.nodes[spec.source], route.points[0])
        assert on_border(shape[spec.target], layout.nodes[spec.target], route.points[-1])
        assert (route.label is not None) == spec.has_label
        assert route.self_loop == (spec.source == spec.target)
        assert not route.reversed


# --------------------------------------------------------------------------- tree


@given(forests(), st.sampled_from(["TB", "LR", "BT", "RL"]))
def test_tree_invariants(forest: tuple[list[NodeSpec], list[EdgeSpec]], direction: str) -> None:
    nodes, edges = forest
    layout = tree(nodes, edges, direction=direction, node_sep=9, rank_sep=15)  # type: ignore[arg-type]
    check_common(nodes, edges, layout)
    assert layout == tree(nodes, edges, direction=direction, node_sep=9, rank_sep=15)  # type: ignore[arg-type]
    along = (lambda b: b.y) if direction in ("TB", "BT") else (lambda b: b.x)
    across = (lambda b: b.x) if direction in ("TB", "BT") else (lambda b: b.y)
    sign = -1 if direction in ("BT", "RL") else 1
    children: dict[str, list[str]] = {}
    for edge in edges:
        children.setdefault(edge.source, []).append(edge.target)
        # a child is one level beyond its parent
        assert sign * (along(layout.nodes[edge.target]) - along(layout.nodes[edge.source])) > TOL
    for parent, kids in children.items():
        spots = [across(layout.nodes[k]) for k in kids]
        assert spots == sorted(spots)  # children keep their order
        assert across(layout.nodes[parent]) == pytest.approx(
            (spots[0] + spots[-1]) / 2
        )  # centered parent


@given(forests())
def test_tree_of_a_mirrored_forest_is_the_mirror_image(
    forest: tuple[list[NodeSpec], list[EdgeSpec]],
) -> None:
    nodes, edges = forest
    plain = tree(nodes, edges)
    mirrored = tree(nodes[::-1], edges[::-1])
    assert mirrored.width == pytest.approx(plain.width)
    for v in nodes:
        assert mirrored.nodes[v.id].x == pytest.approx(plain.width - plain.nodes[v.id].x)
        assert mirrored.nodes[v.id].y == pytest.approx(plain.nodes[v.id].y)


def test_tree_levels_and_equal_subtrees() -> None:
    nodes = [NodeSpec(name, 30, 20) for name in ("r", "a", "b", "a1", "a2", "b1", "b2", "c")]
    edges = [
        EdgeSpec(s, t)
        for s, t in [
            ("r", "a"),
            ("r", "b"),
            ("a", "a1"),
            ("a", "a2"),
            ("b", "b1"),
            ("b", "b2"),
            ("r", "c"),
        ]
    ]
    layout = tree(nodes, edges, node_sep=10, rank_sep=30, margin=0)
    box = layout.nodes
    assert box["r"].y < box["a"].y == box["b"].y == box["c"].y < box["a1"].y == box["b2"].y
    # the same subtree is drawn the same way wherever it hangs
    assert box["a2"].x - box["a"].x == box["b2"].x - box["b"].x == pytest.approx(20.0)
    assert box["a1"].x - box["a"].x == box["b1"].x - box["b"].x == pytest.approx(-20.0)
    assert box["a2"].right + 10 == pytest.approx(box["b1"].left)  # subtrees touch at node_sep
    assert box["r"].x == pytest.approx((box["a"].x + box["c"].x) / 2)
    # edges are straight lines from border to border
    for route in layout.edges:
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = route.points
        assert (x1 - x0) * (y3 - y0) == pytest.approx((y1 - y0) * (x3 - x0))
        assert (x2 - x0) * (y3 - y0) == pytest.approx((y2 - y0) * (x3 - x0))


def test_tree_spreads_a_small_subtree_between_large_ones() -> None:
    names = [
        "r",
        "left",
        "mid",
        "right",
        *(f"l{i}" for i in range(4)),
        *(f"r{i}" for i in range(4)),
    ]
    nodes = [NodeSpec(name, 20, 20) for name in names]
    edges = [EdgeSpec("r", "left"), EdgeSpec("r", "mid"), EdgeSpec("r", "right")]
    edges += [EdgeSpec("left", f"l{i}") for i in range(4)] + [
        EdgeSpec("right", f"r{i}") for i in range(4)
    ]
    layout = tree(nodes, edges)
    xs = [layout.nodes[name].x for name in ("left", "mid", "right")]
    assert xs[1] - xs[0] == pytest.approx(xs[2] - xs[1])
    assert layout.nodes["r"].x == pytest.approx(xs[1])


def test_tree_edge_cases_and_errors() -> None:
    assert tree([], [], margin=4) == Layout(nodes={}, edges=(), width=8.0, height=8.0)
    single = tree([NodeSpec("a", 10, 6)], [], margin=1)
    assert (single.nodes["a"].x, single.nodes["a"].y, single.width, single.height) == (
        6.0,
        4.0,
        12.0,
        8.0,
    )
    nodes = [NodeSpec(name, 10, 10) for name in "abc"]
    with pytest.raises(LayoutError, match="two parents"):
        tree(nodes, [EdgeSpec("a", "c"), EdgeSpec("b", "c")])
    with pytest.raises(LayoutError, match="cycle"):
        tree(nodes, [EdgeSpec("a", "b"), EdgeSpec("b", "a")])
    with pytest.raises(LayoutError, match="self-loop"):
        tree(nodes, [EdgeSpec("a", "a")])
    with pytest.raises(LayoutError, match="direction"):
        tree(nodes, [], direction="DOWN")  # type: ignore[arg-type]


# --------------------------------------------------------------------------- circular, force


@st.composite
def networks(draw: st.DrawFn) -> tuple[list[NodeSpec], list[EdgeSpec]]:
    n = draw(st.integers(0, 10))
    sizes = st.sampled_from([10.0, 24.0, 60.0])
    nodes = [
        NodeSpec(f"n{i}", draw(sizes), draw(sizes), draw(st.sampled_from(["rect", "ellipse"])))
        for i in range(n)
    ]
    edges = []
    if n:
        ends = st.integers(0, n - 1)
        for _ in range(draw(st.integers(0, 14))):
            labelled = draw(st.booleans())
            edges.append(
                EdgeSpec(f"n{draw(ends)}", f"n{draw(ends)}", weight=draw(st.sampled_from([0.0, 1.0, 9.0])),
                         label_width=10.0 * labelled, label_height=6.0 * labelled)
            )  # fmt: skip
    return nodes, edges


@given(networks())
def test_circular_invariants(network: tuple[list[NodeSpec], list[EdgeSpec]]) -> None:
    nodes, edges = network
    layout = circular(nodes, edges)
    check_common(nodes, edges, layout)
    assert layout == circular(nodes, edges)
    if len(nodes) > 2:
        centers = [(b.x, b.y) for b in layout.nodes.values()]
        cx = sum(x for x, _ in centers) / len(centers)
        cy = sum(y for _, y in centers) / len(centers)
        radii = [math.hypot(x - cx, y - cy) for x, y in centers]
        assert max(radii) - min(radii) < 1e-6
        angles = [
            math.atan2(x - cx, cy - y) % (2 * math.pi) for x, y in centers
        ]  # clockwise from the top
        assert angles[0] == pytest.approx(0.0, abs=1e-9) or angles[0] == pytest.approx(2 * math.pi)
        assert angles[1:] == sorted(angles[1:])


@given(networks(), st.integers(0, 3))
def test_force_invariants(network: tuple[list[NodeSpec], list[EdgeSpec]], seed: int) -> None:
    nodes, edges = network
    layout = force(nodes, edges, seed=seed, iterations=40, node_sep=8)
    check_common(nodes, edges, layout)
    assert layout == force(nodes, edges, seed=seed, iterations=40, node_sep=8)
    for a, b in itertools.combinations(layout.nodes.values(), 2):
        apart_x = abs(a.x - b.x) - (a.width + b.width) / 2
        apart_y = abs(a.y - b.y) - (a.height + b.height) / 2
        assert max(apart_x, apart_y) >= 8 - 1e-6


def test_force_pulls_connected_nodes_together() -> None:
    nodes = [NodeSpec(f"n{i}", 30, 20, "ellipse") for i in range(8)]
    edges = [EdgeSpec(f"n{i}", f"n{i + 1}") for i in (0, 1, 2)] + [
        EdgeSpec(f"n{i}", f"n{i + 1}") for i in (4, 5, 6)
    ]
    layout = force(nodes, edges)
    boxes = layout.nodes

    def dist(a: int, b: int) -> float:
        return math.dist((boxes[f"n{a}"].x, boxes[f"n{a}"].y), (boxes[f"n{b}"].x, boxes[f"n{b}"].y))

    linked = [dist(i, i + 1) for i in (0, 1, 2, 4, 5, 6)]
    unlinked = [dist(a, b) for a in range(4) for b in range(4, 8)]
    assert sum(linked) / len(linked) < sum(unlinked) / len(unlinked)
    assert force(nodes, edges, seed=1) != force(nodes, edges, seed=2)
    with pytest.raises(LayoutError, match="iterations"):
        force(nodes, edges, iterations=-1)
    with pytest.raises(TypeError, match="seed"):
        force(nodes, edges, seed="x")  # type: ignore[arg-type]


@pytest.mark.parametrize("engine", [circular, force])
def test_pairs_loops_and_parallel_edges_are_separated(engine) -> None:  # type: ignore[no-untyped-def]
    nodes = [NodeSpec(name, 40, 24, "ellipse") for name in "abc"]
    edges = [
        EdgeSpec("a", "b"),
        EdgeSpec("b", "a"),
        EdgeSpec("b", "c"),
        EdgeSpec("b", "c", key="2"),
        EdgeSpec("c", "c"),
    ]
    layout = engine(nodes, edges)
    check_common(nodes, edges, layout)
    forth, back, one, two, loop = layout.edges
    for p, q in ((forth, back), (one, two)):
        assert math.dist(p.sample(2)[1], q.sample(2)[1]) >= 12
    assert forth.points[0] != back.points[-1]
    assert loop.self_loop
    assert len(loop.points) == 7
    # the loop points away from the rest of the drawing
    c = layout.nodes["c"]
    cx = sum(b.x for b in layout.nodes.values()) / 3
    cy = sum(b.y for b in layout.nodes.values()) / 3
    apex = loop.points[3]
    assert (apex[0] - c.x) * (c.x - cx) + (apex[1] - c.y) * (c.y - cy) > 0


def test_empty_and_single() -> None:
    for engine in (circular, force):
        assert engine([], [], margin=2) == Layout(nodes={}, edges=(), width=4.0, height=4.0)
        layout = engine([NodeSpec("a", 10, 6)], [], margin=2)
        assert (layout.width, layout.height) == (14.0, 10.0)
        assert (layout.nodes["a"].x, layout.nodes["a"].y) == (7.0, 5.0)
