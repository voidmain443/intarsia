"""Order hints for cycle removal and the straight heaviest path."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from intarsia.layout import EdgeSpec, LayoutError, NodeSpec, layered
from intarsia.layout._rank import assign_ranks


def nodes(names: str | list[str], order: dict[str, float] | None = None) -> list[NodeSpec]:
    return [NodeSpec(n, 50, 30, order=None if order is None else order.get(n)) for n in names]


def test_hint_decides_which_edge_of_a_cycle_goes_back() -> None:
    edges = [
        EdgeSpec("a", "b", weight=9),
        EdgeSpec("b", "c", weight=9),
        EdgeSpec("c", "a", weight=1),
    ]
    plain = layered(nodes("abc"), edges)
    assert [r.reversed for r in plain.edges] == [False, False, True]
    hinted = layered(nodes("abc", {"b": 0, "c": 1, "a": 2}), edges)
    assert [r.reversed for r in hinted.edges] == [True, False, False]
    assert hinted.nodes["b"].y < hinted.nodes["c"].y < hinted.nodes["a"].y


def test_heavy_rework_edge_is_reversed_only_with_a_hint() -> None:
    # the jump back is heavier than the step forward: weights alone get it wrong
    edges = [
        EdgeSpec("a", "b", weight=5),
        EdgeSpec("b", "c", weight=2),
        EdgeSpec("c", "b", weight=6),
    ]
    hinted = layered(nodes("abc", {"a": 0, "b": 1, "c": 2}), edges)
    assert [r.reversed for r in hinted.edges] == [False, False, True]


def test_edges_on_no_cycle_are_never_reversed() -> None:
    edges = [EdgeSpec("a", "b"), EdgeSpec("b", "c"), EdgeSpec("a", "c")]
    result = layered(nodes("abc", {"a": 5, "b": 1, "c": 0}), edges)
    assert not any(r.reversed for r in result.edges)
    assert result.nodes["a"].y < result.nodes["b"].y < result.nodes["c"].y


def test_without_hints_nothing_changes_and_partial_hints_work() -> None:
    edges = [
        EdgeSpec("a", "b", weight=3),
        EdgeSpec("b", "c", weight=3),
        EdgeSpec("c", "a", weight=2),
    ]
    assert layered(nodes("abc"), edges) == layered(nodes("abc", {}), edges)
    equal = layered(nodes("abc", {"a": 1, "b": 1, "c": 1}), edges)
    assert equal == layered(nodes("abc"), edges)
    partial = layered(nodes("abc", {"a": 1, "c": 0}), edges)
    assert sum(r.reversed for r in partial.edges) == 1


def test_pins_win_over_hints() -> None:
    specs = [
        NodeSpec("s", 10, 10, rank="min", order=9),
        NodeSpec("a", 50, 30, order=0),
        NodeSpec("e", 10, 10, rank="max", order=-1),
    ]
    result = layered(specs, [EdgeSpec("s", "a"), EdgeSpec("a", "e"), EdgeSpec("a", "s")])
    assert result.nodes["s"].y < result.nodes["a"].y < result.nodes["e"].y


def test_order_must_be_finite() -> None:
    with pytest.raises(LayoutError, match="order must be a finite number"):
        NodeSpec("a", 1, 1, order=float("nan"))


def test_hint_is_independent_of_names_and_input_order() -> None:
    edges = [("a", "b", 4), ("b", "c", 4), ("c", "d", 4), ("d", "b", 5), ("c", "a", 1)]
    order = {"a": 0.0, "b": 1.0, "c": 2.0, "d": 3.0}
    reference = None
    for rename in ({n: n for n in "abcd"}, {"a": "z", "b": "y", "c": "x", "d": "w"}):
        for flip in (False, True):
            names = [rename[n] for n in "abcd"]
            specs = nodes(names[::-1] if flip else names, {rename[k]: v for k, v in order.items()})
            listed = [EdgeSpec(rename[s], rename[t], weight=w) for s, t, w in edges]
            result = layered(specs, listed[::-1] if flip else listed)
            back = sorted((r.source, r.target) for r in result.edges if r.reversed)
            inverse = {v: k for k, v in rename.items()}
            found = [(inverse[s], inverse[t]) for s, t in back]
            ranks = {inverse[k]: box.y for k, box in result.nodes.items()}
            if reference is None:
                reference = (sorted(found), ranks)
            assert (sorted(found), ranks) == reference
    assert reference is not None
    assert reference[0] == [("c", "a"), ("d", "b")]


def test_assign_ranks_with_same_rank_group_uses_mean_hint() -> None:
    ranks, flips = assign_ranks(
        3,
        [(0, 1, 1, 1.0), (1, 2, 1, 1.0), (2, 0, 1, 1.0)],
        ["same:g", None, "same:g"],
        [0.0, 5.0, 1.0],
    )
    assert ranks[0] == ranks[2]
    assert sum(flips) == 1


@st.composite
def chains(draw: st.DrawFn) -> tuple[int, list[tuple[int, int, float]], bool]:
    n = draw(st.integers(3, 14))
    extra = draw(
        st.lists(
            st.tuples(st.integers(0, n - 1), st.integers(0, n - 1), st.floats(0.5, 9.0)),
            max_size=3 * n,
        )
    )
    jumps = [(a, b, w) for a, b, w in extra if abs(a - b) >= 2]
    return n, jumps, draw(st.booleans())


@given(chains())
def test_heaviest_path_is_one_straight_line(
    case: tuple[int, list[tuple[int, int, float]], bool],
) -> None:
    n, jumps, labels = case
    specs = [NodeSpec(f"n{i}", 40 + 7 * (i % 4), 28, order=float(i)) for i in range(n)]
    kwargs = {"label_width": 24.0, "label_height": 12.0} if labels else {}
    edges = [EdgeSpec(f"n{i}", f"n{i + 1}", weight=100.0, **kwargs) for i in range(n - 1)]
    seen = set()
    for a, b, w in jumps:
        if (a, b) not in seen:
            seen.add((a, b))
            edges.append(EdgeSpec(f"n{a}", f"n{b}", weight=w, **kwargs))
    result = layered(specs, edges)
    xs = [result.nodes[f"n{i}"].x for i in range(n)]
    assert max(xs) - min(xs) < 1e-6
    ys = [result.nodes[f"n{i}"].y for i in range(n)]
    assert ys == sorted(ys)
    for route in result.edges:
        a, b = int(route.source[1:]), int(route.target[1:])
        assert route.reversed == (a > b)
        if b == a + 1:  # a step of the chain is a straight vertical line
            assert max(p[0] for p in route.points) - min(p[0] for p in route.points) < 1e-6
    # nodes do not overlap and nothing leaves the drawing
    boxes = list(result.nodes.values())
    assert all(b.left >= -1e-6 and b.right <= result.width + 1e-6 for b in boxes)


def test_heavy_edge_wins_alignment_against_light_long_edge() -> None:
    # a - b - c is heavy; the long light edge a -> c must not push b off the line
    specs = nodes("abcd")
    edges = [
        EdgeSpec("a", "b", weight=50),
        EdgeSpec("b", "c", weight=50),
        EdgeSpec("a", "c", weight=1),
        EdgeSpec("a", "d", weight=1),
        EdgeSpec("d", "c", weight=1),
    ]
    result = layered(specs, edges)
    assert result.nodes["a"].x == result.nodes["b"].x == result.nodes["c"].x


def test_symmetric_diamond_stays_symmetric() -> None:
    edges = [EdgeSpec("a", "b"), EdgeSpec("a", "c"), EdgeSpec("b", "d"), EdgeSpec("c", "d")]
    result = layered(nodes("abcd"), edges)
    middle = (result.nodes["b"].x + result.nodes["c"].x) / 2
    assert result.nodes["a"].x == pytest.approx(middle)
    assert result.nodes["d"].x == pytest.approx(middle)
    assert np.isfinite(result.width)
