"""Benchmark of the layout engines.

Run with::

    uv run python benchmarks/bench_layout.py              # 50, 200 and 500 nodes
    uv run python benchmarks/bench_layout.py 100 1000     # other sizes

The graphs imitate process maps: a start and an end marker, a backbone from start to end,
three times as many edges as nodes (mostly between activities that are close in the
backbone, a third of them pointing backward), a few self-loops, and a label on every
edge. Target: 200 nodes and 600 edges in about a second or two on a laptop, with NumPy
only. The script also checks that two runs give exactly the same result.
"""

from __future__ import annotations

import cProfile
import itertools
import pstats
import random
import sys
import time

import numpy as np

import intarsia as ia
from intarsia.layout import EdgeSpec, Layout, NodeSpec, circular, force, layered, tree


def process_map(
    n: int, *, edges_per_node: float = 3.0, labels: bool = True, seed: int = 0
) -> tuple[list[NodeSpec], list[EdgeSpec]]:
    """A synthetic process map with ``n`` activities and about ``edges_per_node * n`` edges."""
    rng = random.Random(seed)
    names = [f"Activity {i}" for i in range(n)]
    nodes = [NodeSpec("start", 26, 26, "ellipse", "min")]
    nodes += [NodeSpec(name, 70 + 8 * rng.randint(0, 6), 36) for name in names]
    nodes += [NodeSpec("end", 26, 26, "ellipse", "max")]
    pairs: dict[tuple[str, str], int] = {("start", names[0]): 1000, (names[-1], "end"): 1000}
    for a, b in itertools.pairwise(names):
        pairs[(a, b)] = rng.randint(100, 900)
    spread = max(2.0, n / 12)
    while len(pairs) < edges_per_node * n:
        i = rng.randrange(n)
        j = i if rng.random() < 0.04 else min(n - 1, max(0, i + round(rng.gauss(1.0, spread))))
        pairs.setdefault((names[i], names[j]), rng.randint(1, 120))
    edges = [
        EdgeSpec(
            a,
            b,
            weight=w,
            label_width=(8 + 7 * len(str(w))) if labels else 0,
            label_height=14 if labels else 0,
        )
        for (a, b), w in pairs.items()
    ]
    return nodes, edges


def random_tree(n: int, seed: int = 0) -> tuple[list[NodeSpec], list[EdgeSpec]]:
    rng = random.Random(seed)
    nodes = [NodeSpec(f"n{i}", 30 + 10 * rng.randint(0, 6), 30) for i in range(n)]
    return nodes, [EdgeSpec(f"n{rng.randrange(max(0, i - 12), i)}", f"n{i}") for i in range(1, n)]


def timed(label: str, func, repeat: int = 3) -> Layout:  # type: ignore[no-untyped-def]
    best = float("inf")
    result = None
    for _ in range(repeat):
        start = time.perf_counter()
        current = func()
        best = min(best, time.perf_counter() - start)
        if result is not None and current != result:
            raise SystemExit(f"{label}: two runs gave different layouts")
        result = current
    assert result is not None
    print(f"  {label:<52s} {best * 1000:9.1f} ms   {result.width:7.0f} x {result.height:<7.0f}")
    return result


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    sizes = [int(a) for a in args] or [50, 200, 500]
    print(f"intarsia {ia.__version__} · numpy {np.__version__} · python {sys.version.split()[0]}")
    print("best of 3 runs; every run is checked to give the same layout\n")
    for n in sizes:
        nodes, edges = process_map(n)
        print(f"process map: {len(nodes)} nodes, {len(edges)} edges")
        timed(
            "layered, labels on every edge", lambda nodes=nodes, edges=edges: layered(nodes, edges)
        )
        timed(
            "layered, labels, left to right",
            lambda nodes=nodes, edges=edges: layered(nodes, edges, direction="LR"),
        )
        plain = process_map(n, labels=False)
        timed("layered, no labels", lambda plain=plain: layered(*plain))
        sparse = process_map(n, edges_per_node=1.5)
        timed("layered, labels, 1.5 edges per node", lambda sparse=sparse: layered(*sparse))
        forest = random_tree(n)
        timed("tree", lambda forest=forest: tree(*forest))
        timed("circular", lambda nodes=nodes, edges=edges: circular(nodes, edges))
        if n <= 200:
            timed("force (200 iterations)", lambda nodes=nodes, edges=edges: force(nodes, edges))
        print()
    if "--profile" in sys.argv:
        nodes, edges = process_map(sizes[-1])
        profiler = cProfile.Profile()
        profiler.runcall(layered, nodes, edges)
        pstats.Stats(profiler).sort_stats("cumulative").print_stats(18)


if __name__ == "__main__":
    main()
