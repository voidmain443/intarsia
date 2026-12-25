"""Cycle breaking and network simplex ranking, against an LP oracle."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from intarsia.layout._rank import assign_ranks, break_cycles, network_simplex


@st.composite
def dags(draw: st.DrawFn, max_nodes: int = 9) -> tuple[int, list[tuple[int, int, int, float]]]:
    n = draw(st.integers(1, max_nodes))
    edges = []
    for u in range(n):
        for v in range(u + 1, n):
            if draw(st.integers(0, 2)) == 0:
                edges.append(
                    (u, v, draw(st.integers(0, 3)), float(draw(st.sampled_from([0, 1, 1, 2, 7]))))
                )
    return n, edges


def cost(ranks: list[int], edges: list[tuple[int, int, int, float]]) -> float:
    return sum(w * (ranks[v] - ranks[u]) for u, v, _, w in edges)


@given(dags())
def test_network_simplex_is_feasible_and_optimal(
    dag: tuple[int, list[tuple[int, int, int, float]]],
) -> None:
    linprog = pytest.importorskip("scipy.optimize").linprog
    n, edges = dag
    ranks = network_simplex(n, edges)
    assert all(ranks[v] - ranks[u] >= length for u, v, length, _ in edges)
    assert min(ranks) == 0
    if not edges:
        assert ranks == [0] * n
        return
    # the constraint matrix is totally unimodular: the LP optimum is the integer optimum
    objective = np.zeros(n)
    rows = np.zeros((len(edges), n))
    bounds = np.zeros(len(edges))
    for k, (u, v, length, w) in enumerate(edges):
        objective[v] += w
        objective[u] -= w
        rows[k, u], rows[k, v] = 1.0, -1.0
        bounds[k] = -length
    result = linprog(objective, A_ub=rows, b_ub=bounds, bounds=[(0, 10 * n)] * n)
    assert result.status == 0
    assert cost(ranks, edges) == pytest.approx(result.fun, abs=1e-6)


def test_network_simplex_shortens_heavy_edges() -> None:
    # 0 -> 1 -> 2 -> 3 and a heavy 0 -> 4 -> 3: node 4 may sit on rank 1 or 2 at equal cost
    edges = [(0, 1, 1, 1.0), (1, 2, 1, 1.0), (2, 3, 1, 1.0), (0, 4, 1, 5.0), (4, 3, 1, 1.0)]
    assert network_simplex(5, edges) == [0, 1, 2, 3, 1]
    edges[3], edges[4] = (0, 4, 1, 1.0), (4, 3, 1, 5.0)
    assert network_simplex(5, edges) == [0, 1, 2, 3, 2]


def test_network_simplex_handles_components_and_rejects_cycles() -> None:
    assert network_simplex(0, []) == []
    assert network_simplex(4, [(0, 1, 2, 1.0), (2, 3, 1, 1.0)]) == [0, 2, 0, 1]
    with pytest.raises(ValueError, match="acyclic"):
        network_simplex(2, [(0, 1, 1, 1.0), (1, 0, 1, 1.0)])


@st.composite
def weighted_digraphs(draw: st.DrawFn) -> tuple[int, list[tuple[int, int, float]]]:
    n = draw(st.integers(1, 9))
    pairs = st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)).filter(lambda p: p[0] != p[1])
    edges = [
        (u, v, float(draw(st.sampled_from([0, 1, 1, 3, 20]))))
        for u, v in draw(st.lists(pairs, max_size=24))
    ]
    return n, edges


def is_acyclic(n: int, edges: list[tuple[int, int]]) -> bool:
    indeg = [0] * n
    for _, v in edges:
        indeg[v] += 1
    queue = [v for v in range(n) if indeg[v] == 0]
    for u in queue:
        for a, b in edges:
            if a == u:
                indeg[b] -= 1
                if indeg[b] == 0:
                    queue.append(b)
    return len(queue) == n


@given(weighted_digraphs())
def test_break_cycles_gives_a_minimal_acyclic_orientation(
    graph: tuple[int, list[tuple[int, int, float]]],
) -> None:
    n, edges = graph
    flips = break_cycles(n, edges)
    oriented = [(v, u) if flip else (u, v) for (u, v, _), flip in zip(edges, flips, strict=True)]
    assert is_acyclic(n, oriented)
    if is_acyclic(n, [(u, v) for u, v, _ in edges]):
        assert not any(flips)
    # minimal: no reversed edge can be turned back alone
    for k, flip in enumerate(flips):
        if flip:
            trial = list(oriented)
            trial[k] = (edges[k][0], edges[k][1])
            assert not is_acyclic(n, trial)


def test_break_cycles_reverses_the_light_edge_and_follows_the_flow() -> None:
    assert break_cycles(3, [(0, 1, 5.0), (1, 2, 5.0), (2, 0, 1.0)]) == [False, False, True]
    assert break_cycles(3, [(0, 1, 1.0), (1, 2, 5.0), (2, 0, 5.0)]) == [True, False, False]
    # a ring of equal weights entered from outside: the edge closing the ring is reversed
    ring = [(4, 0, 1.0), (0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)]
    assert break_cycles(5, ring) == [False, False, False, False, True]


@given(weighted_digraphs(), st.data())
def test_assign_ranks_honors_lengths_and_pins(
    graph: tuple[int, list[tuple[int, int, float]]], data: st.DataObject
) -> None:
    n, raw = graph
    pins = [
        data.draw(st.sampled_from([None, None, None, "min", "max", "same:a"])) for _ in range(n)
    ]
    edges = [(u, v, data.draw(st.integers(0, 2)), w) for u, v, w in raw]
    ranks, flips = assign_ranks(n, edges, pins)
    assert min(ranks) == 0
    for (u, v, length, _), flip in zip(edges, flips, strict=True):
        if pins[u] is not None and pins[u] == pins[v]:
            assert ranks[u] == ranks[v]
            assert not flip
        elif flip:
            assert ranks[u] - ranks[v] >= length
        else:
            assert ranks[v] - ranks[u] >= length
    for pin in ("min", "max", "same:a"):
        assert len({ranks[v] for v in range(n) if pins[v] == pin}) <= 1
    if "min" in pins:
        assert ranks[pins.index("min")] == 0
    if "max" in pins:
        assert ranks[pins.index("max")] == max(ranks)
