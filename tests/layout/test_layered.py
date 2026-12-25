"""The layered layout: geometric invariants on random digraphs and quality on known ones."""

from __future__ import annotations

import itertools
import json
import math
import pickle

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from intarsia.layout import EdgeSpec, Layout, LayoutError, NodeSpec, layered

TOL = 1e-6
DIRECTIONS = ("TB", "LR", "BT", "RL")


# --------------------------------------------------------------------------- strategies


@st.composite
def digraphs(
    draw: st.DrawFn, max_nodes: int = 9, max_edges: int = 16
) -> tuple[list[NodeSpec], list[EdgeSpec]]:
    """Random digraphs: cycles, self-loops, multi-edges, isolated nodes, pins, labels."""
    n = draw(st.integers(0, max_nodes))
    sizes = st.sampled_from([0.0, 8.0, 20.0, 37.5, 90.0])
    pins = st.sampled_from([None, None, None, None, "min", "max", "same:g", "same:h"])
    nodes = [
        NodeSpec(
            f"n{i}",
            draw(sizes),
            draw(sizes),
            draw(st.sampled_from(["rect", "ellipse"])),
            draw(pins),
        )
        for i in range(n)
    ]
    edges: list[EdgeSpec] = []
    if n:
        ends = st.integers(0, n - 1)
        with_labels = draw(st.booleans())
        for k in range(draw(st.integers(0, max_edges))):
            labelled = with_labels and draw(st.booleans())
            edges.append(
                EdgeSpec(
                    f"n{draw(ends)}",
                    f"n{draw(ends)}",
                    key=f"e{k}",
                    weight=draw(st.sampled_from([0.0, 1.0, 1.0, 2.5, 40.0])),
                    min_len=draw(st.sampled_from([1, 1, 1, 0, 2])),
                    label_width=draw(st.sampled_from([12.0, 30.0])) if labelled else 0.0,
                    label_height=draw(st.sampled_from([8.0, 14.0])) if labelled else 0.0,
                )
            )
    return nodes, edges


# --------------------------------------------------------------------------- checks


def on_border(shape: str, box, point) -> bool:  # type: ignore[no-untyped-def]
    a, b = box.width / 2, box.height / 2
    dx, dy = point[0] - box.x, point[1] - box.y
    if shape == "ellipse" and a > 0 and b > 0:
        return abs(math.hypot(dx / a, dy / b) - 1.0) < 1e-6
    inside = abs(dx) <= a + TOL and abs(dy) <= b + TOL
    return inside and (abs(abs(dx) - a) < TOL or abs(abs(dy) - b) < TOL)


def rects_overlap(a, b) -> bool:  # type: ignore[no-untyped-def]
    """Open intersection of two ``(left, top, right, bottom)`` rectangles."""
    return min(a[2], b[2]) - max(a[0], b[0]) > TOL and min(a[3], b[3]) - max(a[1], b[1]) > TOL


def box_of(node) -> tuple[float, float, float, float]:  # type: ignore[no-untyped-def]
    return (node.left, node.top, node.right, node.bottom)


def label_box(route, spec: EdgeSpec) -> tuple[float, float, float, float]:  # type: ignore[no-untyped-def]
    x, y = route.label
    return (
        x - spec.label_width / 2,
        y - spec.label_height / 2,
        x + spec.label_width / 2,
        y + spec.label_height / 2,
    )


def check_invariants(
    nodes: list[NodeSpec], edges: list[EdgeSpec], layout: Layout, direction: str = "TB"
) -> None:
    spec_of = {v.id: v for v in nodes}
    assert list(layout.nodes) == [v.id for v in nodes]
    assert len(layout.edges) == len(edges)
    assert math.isfinite(layout.width)
    assert math.isfinite(layout.height)

    # sizes are kept, boxes are inside the drawing and do not overlap
    for v in nodes:
        box = layout.nodes[v.id]
        assert (box.width, box.height) == (v.width, v.height)
        assert box.left >= -TOL
        assert box.top >= -TOL
        assert box.right <= layout.width + TOL
        assert box.bottom <= layout.height + TOL
    for a, b in itertools.combinations(nodes, 2):
        assert not rects_overlap(box_of(layout.nodes[a.id]), box_of(layout.nodes[b.id])), (
            a.id,
            b.id,
        )

    labels = []
    for spec, route in zip(edges, layout.edges, strict=True):
        assert (route.source, route.target, route.key) == (spec.source, spec.target, spec.key)
        assert route.self_loop == (spec.source == spec.target)
        # a control polygon of 3n + 1 finite points inside the drawing
        assert len(route.points) >= 4
        assert len(route.points) % 3 == 1
        for x, y in route.points:
            assert math.isfinite(x)
            assert math.isfinite(y)
            assert -TOL <= x <= layout.width + TOL
            assert -TOL <= y <= layout.height + TOL
        # from the border of the source to the border of the target
        src, dst = layout.nodes[spec.source], layout.nodes[spec.target]
        assert on_border(spec_of[spec.source].shape, src, route.points[0]), (
            spec,
            route.points[0],
            src,
        )
        assert on_border(spec_of[spec.target].shape, dst, route.points[-1]), (
            spec,
            route.points[-1],
            dst,
        )
        # direction of the flow
        if not route.self_loop:
            if direction in ("TB", "BT"):
                along = dst.y - src.y
            else:
                along = dst.x - src.x
            if direction in ("BT", "RL"):
                along = -along
            same_pin = (
                spec_of[spec.source].rank is not None
                and spec_of[spec.source].rank == spec_of[spec.target].rank
            )
            if route.reversed:
                assert along < -TOL
            elif spec.min_len >= 1 and not same_pin:
                assert along > TOL
            else:
                assert along > -TOL
        else:
            assert not route.reversed
        # labels: present exactly when asked for, inside the drawing, off the nodes
        assert (route.label is not None) == spec.has_label
        if route.label is not None:
            box = label_box(route, spec)
            assert box[0] >= -TOL
            assert box[1] >= -TOL
            assert box[2] <= layout.width + TOL
            assert box[3] <= layout.height + TOL
            for v in nodes:
                assert not rects_overlap(box, box_of(layout.nodes[v.id])), (spec, v.id)
            labels.append(box)
    for a, b in itertools.combinations(labels, 2):
        assert not rects_overlap(a, b)

    # rank pins
    axis = (lambda box: box.y) if direction in ("TB", "BT") else (lambda box: box.x)
    groups: dict[str, set[float]] = {}
    for v in nodes:
        if v.rank is not None:
            groups.setdefault(v.rank, set()).add(round(axis(layout.nodes[v.id]), 6))
    for pin, values in groups.items():
        if pin.startswith("same:"):
            assert len(values) == 1, pin


# --------------------------------------------------------------------------- properties


@given(digraphs(), st.sampled_from(DIRECTIONS))
def test_invariants_on_random_digraphs(
    graph: tuple[list[NodeSpec], list[EdgeSpec]], direction: str
) -> None:
    nodes, edges = graph
    layout = layered(nodes, edges, direction=direction)  # type: ignore[arg-type]
    check_invariants(nodes, edges, layout, direction)


@given(digraphs(max_nodes=14, max_edges=40))
@settings(max_examples=40)
def test_invariants_on_denser_digraphs(graph: tuple[list[NodeSpec], list[EdgeSpec]]) -> None:
    nodes, edges = graph
    check_invariants(
        nodes, edges, layered(nodes, edges, node_sep=7, rank_sep=9, edge_sep=3, margin=0)
    )


@given(digraphs())
def test_deterministic_and_plain(graph: tuple[list[NodeSpec], list[EdgeSpec]]) -> None:
    nodes, edges = graph
    first = layered(nodes, edges)
    assert first == layered(list(nodes), tuple(edges))
    assert pickle.loads(pickle.dumps(first)) == first
    restored = json.loads(json.dumps(first.to_dict()))
    assert restored["width"] == first.width
    assert [tuple(map(tuple, e["points"])) for e in restored["edges"]] == [
        e.points for e in first.edges
    ]


def _swapped(nodes: list[NodeSpec], edges: list[EdgeSpec]) -> tuple[list[NodeSpec], list[EdgeSpec]]:
    return (
        [NodeSpec(v.id, v.height, v.width, v.shape, v.rank) for v in nodes],
        [
            EdgeSpec(e.source, e.target, e.key, e.weight, e.min_len, e.label_height, e.label_width)
            for e in edges
        ],
    )


@given(digraphs())
def test_directions_are_consistent(graph: tuple[list[NodeSpec], list[EdgeSpec]]) -> None:
    nodes, edges = graph
    tb = layered(nodes, edges, direction="TB")
    bt = layered(nodes, edges, direction="BT")
    lr = layered(nodes, edges, direction="LR")
    rl = layered(nodes, edges, direction="RL")
    turned = layered(*_swapped(nodes, edges), direction="TB")  # LR is its transpose
    assert (bt.width, bt.height) == (tb.width, tb.height)
    assert (rl.width, rl.height) == (lr.width, lr.height)
    assert (lr.width, lr.height) == pytest.approx((turned.height, turned.width))

    def close(p, q) -> bool:  # type: ignore[no-untyped-def]
        return abs(p[0] - q[0]) < TOL and abs(p[1] - q[1]) < TOL

    for v in nodes:
        a, b, c, d, t = (x.nodes[v.id] for x in (tb, bt, lr, rl, turned))
        assert close((b.x, b.y), (a.x, tb.height - a.y))
        assert close((c.x, c.y), (t.y, t.x))
        assert close((d.x, d.y), (lr.width - c.x, c.y))
    for a, b, c, d, t in zip(tb.edges, bt.edges, lr.edges, rl.edges, turned.edges, strict=True):
        assert a.reversed == b.reversed
        assert c.reversed == d.reversed == t.reversed
        assert len(a.points) == len(b.points)
        assert len(c.points) == len(d.points) == len(t.points)
        assert all(
            close(q, (p[0], tb.height - p[1])) for p, q in zip(a.points, b.points, strict=True)
        )
        assert all(close(q, (p[1], p[0])) for p, q in zip(t.points, c.points, strict=True))
        assert all(
            close(q, (lr.width - p[0], p[1])) for p, q in zip(c.points, d.points, strict=True)
        )
        if a.label is not None:
            assert b.label is not None
            assert c.label is not None
            assert d.label is not None
            assert t.label is not None
            assert close(b.label, (a.label[0], tb.height - a.label[1]))
            assert close(c.label, (t.label[1], t.label[0]))
            assert close(d.label, (lr.width - c.label[0], c.label[1]))


@given(digraphs())
def test_long_edges_stay_clear_of_nodes(graph: tuple[list[NodeSpec], list[EdgeSpec]]) -> None:
    """A route never passes through the box of a node it does not belong to."""
    nodes, edges = graph
    layout = layered(nodes, edges)
    for spec, route in zip(edges, layout.edges, strict=True):
        if route.self_loop or layout.nodes[spec.source].y == layout.nodes[spec.target].y:
            continue  # loops stay in reserved room; same-rank arcs are best effort
        for v in nodes:
            if v.id in (spec.source, spec.target):
                continue
            box = layout.nodes[v.id]
            for x, y in route.sample(12):
                assert not (
                    box.left + 1e-3 < x < box.right - 1e-3
                    and box.top + 1e-3 < y < box.bottom - 1e-3
                ), (spec, v.id)


# --------------------------------------------------------------------------- small cases


def test_empty_graph() -> None:
    layout = layered([], [], margin=5)
    assert layout == Layout(nodes={}, edges=(), width=10.0, height=10.0)


def test_single_node() -> None:
    layout = layered([NodeSpec("a", 40, 20)], [], margin=3)
    assert layout.nodes == {"a": layered([NodeSpec("a", 40, 20)], [], margin=3).nodes["a"]}
    box = layout.nodes["a"]
    assert (box.x, box.y, layout.width, layout.height) == (23.0, 13.0, 46.0, 26.0)


def test_single_node_with_self_loop_and_label() -> None:
    nodes = [NodeSpec("a", 40, 20)]
    edges = [EdgeSpec("a", "a", label_width=20, label_height=10)]
    layout = layered(nodes, edges)
    check_invariants(nodes, edges, layout)
    route = layout.edges[0]
    assert route.self_loop
    assert len(route.points) == 7
    box = layout.nodes["a"]
    # the loop is on one side (the right) and its label lies beyond it
    assert all(x >= box.right - TOL for x, _ in route.points)
    assert route.label is not None
    assert route.label[0] - 10 >= max(x for x, _ in route.sample()) - TOL


def chain(n: int, **kwargs: float) -> tuple[list[NodeSpec], list[EdgeSpec]]:
    nodes = [NodeSpec(f"n{i}", 50 + 13 * (i % 3), 20 + 7 * (i % 2)) for i in range(n)]
    return nodes, [EdgeSpec(f"n{i}", f"n{i + 1}", **kwargs) for i in range(n - 1)]  # type: ignore[arg-type]


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("labels", [False, True])
def test_chain_is_perfectly_straight(direction: str, labels: bool) -> None:
    kwargs = {"label_width": 30.0, "label_height": 12.0} if labels else {}
    nodes, edges = chain(7, **kwargs)
    layout = layered(nodes, edges, direction=direction)  # type: ignore[arg-type]
    check_invariants(nodes, edges, layout, direction)
    across = 0 if direction in ("TB", "BT") else 1
    centers = {round((box.x, box.y)[across], 9) for box in layout.nodes.values()}
    assert len(centers) == 1
    for route in layout.edges:
        assert {round(p[across], 9) for p in route.points} == centers
        if labels:
            assert route.label is not None
            assert round(route.label[across], 9) in centers


def test_diamond_is_symmetric() -> None:
    nodes = [NodeSpec(name, 60, 30) for name in "abcd"]
    edges = [EdgeSpec("a", "b"), EdgeSpec("a", "c"), EdgeSpec("b", "d"), EdgeSpec("c", "d")]
    layout = layered(nodes, edges)
    a, b, c, d = (layout.nodes[name] for name in "abcd")
    assert a.x == d.x == pytest.approx((b.x + c.x) / 2)
    assert b.y == c.y
    assert a.y < b.y < d.y
    assert a.x == pytest.approx(layout.width / 2)
    # the routes mirror each other
    axis = a.x
    left, right = layout.edges[0], layout.edges[1]
    assert [(round(2 * axis - x, 9), round(y, 9)) for x, y in left.points] == [
        (round(x, 9), round(y, 9)) for x, y in right.points
    ]


def test_wide_fan_is_symmetric() -> None:
    nodes = [NodeSpec("root", 80, 30)] + [NodeSpec(f"c{i}", 40, 30) for i in range(5)]
    edges = [EdgeSpec("root", f"c{i}") for i in range(5)]
    layout = layered(nodes, edges)
    xs = [layout.nodes[f"c{i}"].x for i in range(5)]
    assert xs == sorted(xs)
    assert layout.nodes["root"].x == pytest.approx(xs[2])
    assert [xs[i + 1] - xs[i] for i in range(4)] == pytest.approx([70.0] * 4)
    # the edges leave the parent at distinct points of its border
    starts = [route.points[0][0] for route in layout.edges]
    assert starts == sorted(starts)
    assert len({round(x, 6) for x in starts}) == 5


def test_rank_pins_are_honored() -> None:
    nodes = [
        NodeSpec("end", 20, 20, "ellipse", "max"),
        NodeSpec("a", 50, 30),
        NodeSpec("b", 50, 30),
        NodeSpec("c", 50, 30, rank="same:x"),
        NodeSpec("d", 50, 30, rank="same:x"),
        NodeSpec("start", 20, 20, "ellipse", "min"),
        NodeSpec("lonely", 50, 30),
    ]
    edges = [
        EdgeSpec("start", "a"), EdgeSpec("a", "b"), EdgeSpec("b", "c"), EdgeSpec("a", "d"),
        EdgeSpec("d", "end"), EdgeSpec("c", "a"), EdgeSpec("b", "start"), EdgeSpec("end", "c"),
        EdgeSpec("lonely", "a"),
    ]  # fmt: skip
    layout = layered(nodes, edges)
    check_invariants(nodes, edges, layout)
    ys = {name: box.y for name, box in layout.nodes.items()}
    assert ys["start"] == min(ys.values())
    assert ys["end"] == max(ys.values())
    assert ys["c"] == ys["d"]
    assert all(ys["start"] < y for name, y in ys.items() if name not in ("start", "lonely"))
    assert all(y < ys["end"] for name, y in ys.items() if name != "end")
    flags = {(e.source, e.target): e.reversed for e in layout.edges}
    assert flags[("b", "start")]
    assert flags[("end", "c")]
    assert not flags[("start", "a")]
    assert not flags[("d", "end")]


def test_heavy_flow_points_forward_and_light_edge_is_reversed() -> None:
    nodes = [NodeSpec(name, 50, 30) for name in "abcd"]
    edges = [
        EdgeSpec("a", "b", weight=100), EdgeSpec("b", "c", weight=90), EdgeSpec("c", "d", weight=80),
        EdgeSpec("d", "b", weight=3), EdgeSpec("c", "a", weight=2),
    ]  # fmt: skip
    layout = layered(nodes, edges)
    assert [e.reversed for e in layout.edges] == [False, False, False, True, True]
    ys = [layout.nodes[name].y for name in "abcd"]
    assert ys == sorted(ys)
    xs = {layout.nodes[name].x for name in "abcd"}
    assert len(xs) == 1  # the heavy path is one straight line
    for route in layout.edges[:3]:
        assert {round(x, 9) for x, _ in route.points} == {round(next(iter(xs)), 9)}
    # reversed edges still run from their source to their target
    back = layout.edges[3]
    assert back.points[0][1] > back.points[-1][1]


def min_distance(a, b) -> float:  # type: ignore[no-untyped-def]
    return min(math.dist(p, q) for p in a for q in b)


@pytest.mark.parametrize("direction", DIRECTIONS)
@pytest.mark.parametrize("labels", [False, True])
def test_a_pair_of_opposite_edges_is_separated(direction: str, labels: bool) -> None:
    kwargs = {"label_width": 28.0, "label_height": 12.0} if labels else {}
    nodes = [NodeSpec("a", 80, 36), NodeSpec("b", 80, 36)]
    edges = [EdgeSpec("a", "b", weight=5, **kwargs), EdgeSpec("b", "a", weight=2, **kwargs)]  # type: ignore[arg-type]
    layout = layered(nodes, edges, direction=direction)  # type: ignore[arg-type]
    check_invariants(nodes, edges, layout, direction)
    forth, back = layout.edges
    assert not forth.reversed
    assert back.reversed
    assert forth.points[0] != back.points[-1]
    assert forth.points[-1] != back.points[0]
    assert min_distance(forth.sample(), back.sample()) >= 8.0
    # they bulge apart: the gap is widest in the middle
    middle = (
        math.dist(forth.sample(2)[1], back.sample(2)[1])
        if not labels
        else math.dist(forth.label, back.label)
    )  # type: ignore[arg-type]
    assert middle >= 12.0
    if not labels:
        # the two curves are mirror images of each other
        across = 0 if direction in ("TB", "BT") else 1
        center = layout.nodes["a"].x if across == 0 else layout.nodes["a"].y
        assert sorted(round(p[across] - center, 6) for p in forth.points) == sorted(
            round(center - p[across], 6) for p in back.points
        )


def test_parallel_edges_are_separated() -> None:
    nodes = [NodeSpec("a", 80, 36), NodeSpec("b", 80, 36)]
    edges = [EdgeSpec("a", "b", key=str(i)) for i in range(3)]
    layout = layered(nodes, edges)
    check_invariants(nodes, edges, layout)
    samples = [route.sample() for route in layout.edges]
    for a, b in itertools.combinations(samples, 2):
        assert min_distance(a, b) >= 6.0
    assert [r.key for r in layout.edges] == ["0", "1", "2"]


def test_self_loops_are_tidy() -> None:
    nodes = [NodeSpec("a", 80, 36), NodeSpec("b", 30, 30, "ellipse"), NodeSpec("c", 80, 36)]
    edges = [
        EdgeSpec("a", "b"), EdgeSpec("a", "c"),
        EdgeSpec("a", "a", label_width=24, label_height=12),
        EdgeSpec("a", "a", key="second", label_width=24, label_height=12),
        EdgeSpec("b", "b"),
    ]  # fmt: skip
    layout = layered(nodes, edges)
    check_invariants(nodes, edges, layout)
    for route in layout.edges[2:]:
        box = layout.nodes[route.source]
        assert all(x >= box.x for x, _ in route.points)  # one side of the node
        assert max(abs(y - box.y) for _, y in route.sample()) <= max(box.height / 2, 14) + TOL
    first, second = layout.edges[2], layout.edges[3]
    assert max(x for x, _ in second.sample()) > max(x for x, _ in first.sample()) + 4  # nested


def test_same_rank_edges() -> None:
    nodes = [
        NodeSpec("a", 50, 30, rank="same:r"),
        NodeSpec("b", 50, 30, rank="same:r"),
        NodeSpec("c", 50, 30),
    ]
    edges = [
        EdgeSpec("a", "b", label_width=20, label_height=10),
        EdgeSpec("b", "a", label_width=20, label_height=10),
        EdgeSpec("c", "a"),
    ]
    layout = layered(nodes, edges)
    check_invariants(nodes, edges, layout)
    assert layout.nodes["a"].y == layout.nodes["b"].y
    for route in layout.edges[:2]:
        assert not route.reversed
        assert (
            max(y for _, y in route.sample()) <= layout.nodes["a"].top + TOL
        )  # an arc over the rank


def test_disconnected_components_are_packed() -> None:
    nodes, edges = chain(4)
    nodes += [NodeSpec(f"x{i}", 40, 20) for i in range(12)]
    edges += [EdgeSpec("x0", "x1")]
    layout = layered(nodes, edges)
    check_invariants(nodes, edges, layout)
    # compact: the isolated nodes fill rows next to the chain instead of one long line
    assert layout.width < 12 * 40
    assert layout.height < layered(*chain(4)).height + 1
    assert layout.nodes["n0"].top == pytest.approx(12.0)


def test_labels_sit_on_their_edges() -> None:
    nodes = [NodeSpec(name, 70, 30) for name in "abcde"]
    edges = [
        EdgeSpec(s, t, label_width=26, label_height=12)
        for s, t in ["ab", "ac", "ad", "be", "ce", "de", "ae", "ea"]
    ]
    layout = layered(nodes, edges)
    check_invariants(nodes, edges, layout)
    for route in layout.edges:
        assert route.label is not None
        assert min(math.dist(route.label, p) for p in route.sample(400)) < 0.5


def test_min_len_stretches_an_edge() -> None:
    nodes = [NodeSpec(name, 40, 20) for name in "abc"]
    short = layered(nodes, [EdgeSpec("a", "b"), EdgeSpec("b", "c")])
    long = layered(nodes, [EdgeSpec("a", "b", min_len=3), EdgeSpec("b", "c")])
    assert short.nodes["b"].top - short.nodes["a"].bottom == pytest.approx(50)
    assert long.nodes["b"].top - long.nodes["a"].bottom == pytest.approx(3 * 50)
    assert long.nodes["c"].top - long.nodes["b"].bottom == pytest.approx(50)


def test_spacing_options() -> None:
    nodes = [NodeSpec(name, 40, 20) for name in "abc"]
    edges = [EdgeSpec("a", "b"), EdgeSpec("a", "c")]
    layout = layered(nodes, edges, node_sep=17, rank_sep=33, margin=5)
    assert layout.nodes["c"].left - layout.nodes["b"].right == pytest.approx(17)
    assert layout.nodes["b"].top - layout.nodes["a"].bottom == pytest.approx(33)
    assert layout.nodes["b"].left == pytest.approx(5)
    assert layout.nodes["a"].top == pytest.approx(5)
    assert layout.width == pytest.approx(40 + 17 + 40 + 10)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: layered([NodeSpec("a", 1, 1), NodeSpec("a", 1, 1)], []), "duplicate node id 'a'"),
        (lambda: layered([NodeSpec("a", 1, 1)], [EdgeSpec("a", "b")]), "unknown node 'b'"),
        (lambda: layered([], [], direction="UP"), "direction must be"),  # type: ignore[arg-type]
        (lambda: layered([], [], node_sep=-1), "node_sep must be"),
        (lambda: layered([], [], margin=float("nan")), "margin must be"),
        (lambda: layered(["a"], []), "NodeSpec"),  # type: ignore[list-item]
        (lambda: NodeSpec("a", -1, 1), "width must be"),
        (lambda: NodeSpec("a", 1, float("inf")), "height must be"),
        (lambda: NodeSpec("a", 1, 1, shape="star"), "shape must be"),  # type: ignore[arg-type]
        (lambda: NodeSpec("a", 1, 1, rank="top"), "rank must be"),
        (lambda: NodeSpec("a", 1, 1, rank="same:"), "rank must be"),
        (lambda: EdgeSpec("a", "b", weight=-1), "weight must be"),
        (lambda: EdgeSpec("a", "b", min_len=-1), "min_len must be"),
        (lambda: EdgeSpec("a", "b", min_len=1.5), "min_len must be"),  # type: ignore[arg-type]
        (lambda: EdgeSpec("a", "b", label_width=-2), "label_width must be"),
    ],
)
def test_errors(call, message: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(LayoutError, match=message):
        call()
    with pytest.raises(ValueError, match=message):
        call()
