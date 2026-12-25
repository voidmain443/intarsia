"""Crossing minimization against brute force, and coordinate assignment."""

from __future__ import annotations

import itertools
import math
import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from intarsia.layout._order import count_crossings, order_layers
from intarsia.layout._position import assign_coordinates

Adjacency = list[list[tuple[int, float]]]


def layered_graph(
    rng: random.Random, sizes: list[int], density: float, weights: tuple[float, ...] = (1.0,)
) -> tuple[list[list[int]], Adjacency, Adjacency]:
    layers: list[list[int]] = []
    n = 0
    for size in sizes:
        layers.append(list(range(n, n + size)))
        n += size
    up: Adjacency = [[] for _ in range(n)]
    down: Adjacency = [[] for _ in range(n)]
    for upper, lower in itertools.pairwise(layers):
        for u in upper:
            for v in lower:
                if rng.random() < density:
                    w = rng.choice(weights)
                    down[u].append((v, w))
                    up[v].append((u, w))
    return layers, up, down


def brute_force(layers: list[list[int]], down: Adjacency) -> float:
    return min(
        count_crossings(order, down)
        for order in itertools.product(*(itertools.permutations(layer) for layer in layers))
    )


def naive_crossings(layers: list[list[int]], down: Adjacency) -> float:
    pos = {v: i for layer in layers for i, v in enumerate(layer)}
    total = 0.0
    for layer in layers:
        segments = [(pos[u], pos[v], w) for u in layer for v, w in down[u]]
        for (a, b, w1), (c, d, w2) in itertools.combinations(segments, 2):
            if (a - c) * (b - d) < 0:
                total += w1 * w2
    return total


def test_crossing_count_matches_the_definition() -> None:
    rng = random.Random(5)
    for sizes in ([3, 4], [6, 7, 5], [30, 40], [1500, 1400]):
        layers, _, down = layered_graph(
            rng, sizes, 0.3 if sizes[0] < 100 else 0.002, (1.0, 2.0, 0.5)
        )
        for layer in layers:
            rng.shuffle(layer)
        assert count_crossings(layers, down) == pytest.approx(naive_crossings(layers, down))


def test_crossings_are_optimal_on_small_graphs() -> None:
    """Slack: at most one crossing above the brute-force optimum, and that only rarely."""
    rng = random.Random(0)
    misses = 0
    for _ in range(60):
        sizes = [rng.randint(2, 4) for _ in range(rng.randint(2, 4))]
        while math.prod(math.factorial(size) for size in sizes) > 1500:
            sizes.pop()
        layers, up, down = layered_graph(rng, sizes, rng.choice([0.3, 0.45, 0.6]))
        order = order_layers(layers, up, down)
        assert [sorted(layer) for layer in order] == layers
        excess = count_crossings(order, down) - brute_force(layers, down)
        assert 0 <= excess <= 1
        misses += excess > 0
    assert misses <= 1


def test_planar_graphs_are_drawn_without_crossings() -> None:
    # a tree and a ladder, fed in scrambled order
    rng = random.Random(1)
    layers = [[0], [1, 2, 3], [4, 5, 6, 7, 8, 9]]
    pairs = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (2, 6), (3, 7), (3, 8), (3, 9)]
    up: Adjacency = [[] for _ in range(10)]
    down: Adjacency = [[] for _ in range(10)]
    for u, v in pairs:
        down[u].append((v, 1.0))
        up[v].append((u, 1.0))
    for _ in range(10):
        scrambled = [rng.sample(layer, len(layer)) for layer in layers]
        assert count_crossings(order_layers(scrambled, up, down), down) == 0


def test_heavy_edges_are_the_last_to_be_crossed() -> None:
    # K(2,2) needs one crossing; with one light edge, the crossing involves that edge
    up: Adjacency = [[], [], [(0, 9.0), (1, 9.0)], [(0, 1.0), (1, 9.0)]]
    down: Adjacency = [[(2, 9.0), (3, 1.0)], [(2, 9.0), (3, 9.0)], [], []]
    order = order_layers([[0, 1], [2, 3]], up, down)
    assert count_crossings(order, down) == 9.0  # 1 * 9, not 9 * 9


@st.composite
def proper_layerings(
    draw: st.DrawFn,
) -> tuple[list[list[int]], Adjacency, Adjacency, list[float], list[float], list[bool]]:
    seed = draw(st.integers(0, 10_000))
    rng = random.Random(seed)
    sizes = [rng.randint(1, 5) for _ in range(rng.randint(1, 5))]
    layers, up, down = layered_graph(rng, sizes, 0.4, (1.0, 3.0))
    n = sum(sizes)
    left = [rng.choice([0.0, 5.0, 20.0]) for _ in range(n)]
    right = [rng.choice([0.0, 5.0, 35.0]) for _ in range(n)]
    dummy = [left[v] == 0.0 and len(up[v]) <= 1 and len(down[v]) <= 1 for v in range(n)]
    return order_layers(layers, up, down), up, down, left, right, dummy


@given(proper_layerings())
def test_coordinates_keep_order_and_separation(
    case: tuple[list[list[int]], Adjacency, Adjacency, list[float], list[float], list[bool]],
) -> None:
    layers, up, down, left, right, dummy = case
    xs = assign_coordinates(layers, up, down, left, right, dummy, node_sep=10, edge_sep=4)
    assert min(xs[v] - left[v] for v in range(len(xs))) == pytest.approx(0.0)
    for layer in layers:
        for a, b in itertools.pairwise(layer):
            gap = ((4 if dummy[a] else 10) + (4 if dummy[b] else 10)) / 2
            assert xs[b] - left[b] - (xs[a] + right[a]) >= gap - 1e-9


def test_coordinates_of_a_long_edge_are_one_vertical_line() -> None:
    # 0 -> 1 -> 2 -> 3 with a long edge 0 -> d4 -> d5 -> 3 next to it
    layers = [[0], [1, 4], [2, 5], [3]]
    pairs = [(0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 3)]
    up: Adjacency = [[] for _ in range(6)]
    down: Adjacency = [[] for _ in range(6)]
    for u, v in pairs:
        down[u].append((v, 1.0))
        up[v].append((u, 1.0))
    half = [20.0, 20.0, 20.0, 20.0, 0.0, 0.0]
    xs = assign_coordinates(
        layers, up, down, half, half, [False] * 4 + [True] * 2, node_sep=10, edge_sep=6
    )
    assert xs[4] == xs[5]
    assert xs[1] == xs[2]
    assert xs[0] == xs[3] == pytest.approx((xs[1] + xs[4]) / 2)


def test_the_heaviest_edge_runs_straight() -> None:
    # a parent with three children; the child on the heavy edge sits right below it
    for heavy in range(3):
        weights = [9.0 if i == heavy else 1.0 for i in range(3)]
        up: Adjacency = [[], *([(0, w)] for w in weights)]
        down: Adjacency = [[(i + 1, w) for i, w in enumerate(weights)], [], [], []]
        xs = assign_coordinates(
            [[0], [1, 2, 3]], up, down, [10.0] * 4, [10.0] * 4, [False] * 4, node_sep=10, edge_sep=5
        )
        assert xs[0] == xs[heavy + 1]


def test_empty_input() -> None:
    assert order_layers([], [], []) == []
    assert assign_coordinates([], [], [], [], [], [], node_sep=1, edge_sep=1) == []
    assert count_crossings([], []) == 0
